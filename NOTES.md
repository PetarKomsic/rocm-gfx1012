# Notes: ROCm on the RX 5500 XT (gfx1012)

Only what was really done and measured, on one RX 5500 XT 8 GB (22 CUs), in December 2026.

## Pieces that could go upstream

| patch | effect | how to check |
|---|---|---|
| `llama/01-dot-instructions` (rekk30) | pp512 188 -> 670 t/s, generation 51.6 -> 55.5 | `tests/ops.sh` |
| `llama/02-navi14-device-id` | none, the next ones need it | `tests/ops.sh` |
| `llama/03-matvec-late-writes` | generation 55.5 -> 62.6 t/s | `tests/ops.sh` |
| `llama/04-mmq-config` | pp512 670 -> 714 t/s | `tests/ops.sh` |
| `llama/05-mmq-registers` | pp512 714 -> 1149 t/s | `tests/mmq.sh`, `tests/ops.sh` |
| `llama/06-attention-registers` | pp512 1149 -> 1277 t/s | `tests/fa.sh`, `OP=FLASH_ATTN_EXT tests/ops.sh` |
| `llama/07-attention-few-queries` | 7B with 4096 tokens in the context: generation 28.5 -> 39.3 t/s | `tests/fa.sh`, `tests/depth.sh` |
| `llama/08-reuse-quantized-src1` | generation 62.5 -> 63.7 t/s | `tests/mmq.sh` |
| `llama/09-concat-transpose` (PrismML) | Ornith 9B (Qwen3.5 architecture): pp512 610 -> 638 t/s | `OP=CONCAT tests/ops.sh` |
| `llama-prism-navi14` for the fork of PrismML | Ternary Bonsai 27B: pp512 64 -> 210, generation 9.2 -> 24.5 t/s | `tests/tools/ptq1_0-shapes.cpp`, `test-backend-ops -p ptq1_0` |
| `gfx1010-tuned-rocblas-i8.diff` with fekoester's script: navi21 Tensile logic for gfx1012 | fp16 training up to 20 times faster | `tests/accuracy.py`, `tests/rocblas_i8.py` |
| `miopen-gfx1012.diff` (PelaGB17) | RNN, GRU and LSTM work | `tests/accuracy.py rnn conv fuzz_conv` |

Each llama.cpp patch starts with what it does, why, and which other patches it needs. Applied in order, each step builds, passes the official tests and was measured with Qwen3-4B Q4_K_M (`logs/llama-stages.txt`).
A good first step is patch 01: PR 29427 waits for gfx1011 support and a `test-backend-ops` log.

State on 24 Dec 2026: llama.cpp 29427, rocm-libraries 17927, 17928 and 18065 and rocm-systems 11299 are open; rocm-libraries 17934 is merged.

What a reviewer should know first:
- Everything was tested on one card. The llama.cpp patches were measured on Navi 14 only.
- Base commits: llama.cpp `1579b02545`, rocm-libraries `8faffed0`, gfx1010-tuned-rocblas `49834e93`.
- llama.cpp asks contributors to disclose AI use and to understand each line they submit. That applies to this code too.

## Accuracy with the stock package

`tests/gpu.sh 600 .venv/bin/python tests/accuracy.py` (records: `logs/accuracy-stock.txt`, `logs/accuracy-stock-fuzz.txt`)
- **No silently wrong result.** 415 checks within the limits: matmul in fp32/fp16/bf16 and all 4 transpositions, convolutions, attention, normalization, other operations, gradients, a short training. Also 4800 random matmul shapes bit by bit and 120 random convolutions.
- Training for 200 steps: fp32 follows CPU fp64 to 3 decimals; fp16 and bf16 are within the limits.
- These fail with a clear error, not silently:
  - RNN/GRU/LSTM through MIOpen: `miopenStatusUnknownError` (see rocm-libraries PR 17927). Workaround: `torch.backends.cudnn.enabled = False`, then they are correct.
  - `bmm` with K=1 goes to Triton: "unsupported target: 'gfx1012'". Workaround: `TORCH_DISABLE_NATIVE_JIT=1` (set by `run.sh` and `tests/gpu.sh`).

## The runtime works without PR 11299 on a kernel with SVM

- The stock runtime computes 22 x 2 x 20 = 880 waves, the kernel driver 22 x 32 = 704, so the runtime asks for one page too many (strace: mmap 7700480 B, the kernel expects 7696384 B). Still `CREATE_QUEUE = 0`.
- Reason: with `CONFIG_HSA_AMD_SVM` the runtime passes this memory as an SVM range, and the kernel then only requires the range to be *at least* that large (`kfd_queue_buffer_svm_get`). Without SVM it is a BO and must have *exactly* that size.
- Proof: `HSA_USE_SVM=0 tests/gpu.sh 60 out/minimal` fails, strace shows `CREATE_QUEUE = -1 EINVAL`. This is the fault from TheRock#7472.
- So do not set `HSA_USE_SVM=0`. The patch is needed only on kernels without SVM.

## PyTorch: rocBLAS kernels

The navi21 Tensile logic was moved to gfx1012 with the script from gfx1010-tuned-rocblas, extended for int8. It is loaded with `ROCBLAS_TENSILE_LIBPATH`. fp16 uses `v_dot2c_f32_f16`, int8 uses `v_dot4c_i32_i8`.
All accuracy checks pass again, with 4800 random shapes and 600 int8 shapes bit by bit.

| median | stock | new kernels |
|---|---|---|
| fp32 2048x2048, TFLOPS NN / TN | 2.88 / 3.61 | 3.78 / 4.35 |
| fp16 2048x2048, TFLOPS NN / TN | 2.76 / 0.07 | 8.07 / 8.52 |
| int8 2048x2048, TOPS NN / NT | 2.04 / 1.47 | 8.16 / 14.85 |
| training 4.3M, tokens/s fp32 / fp16 | 58576 / 4723 | 81384 / 96253 |
| training 12.3M, tokens/s fp32 / fp16 | 24572 / 2664 | 31097 / 41625 |
| conv 7x7 s2, weight gradient, fp16 | 16.5 ms | 2.3 ms |

Still weak: bf16 TN (there is no navi21 logic for it), fp16 NN/NT/TT with K=16384 (1.1 to 3.2 TFLOPS), the weight gradient of a 320-channel fp16 convolution (4.6 ms).

## PyTorch: MIOpen

RNN, GRU and LSTM work and are correct (`logs/accuracy-miopen-rnn.txt`). Convolutions, gradients and training: 309 checks, none wrong (`logs/accuracy-miopen-conv.txt`).
The library must be loaded with `LD_PRELOAD`, otherwise PyTorch takes its own.
Speed against AMD's library with the same rocBLAS: 7x7 stride 2 weight gradient in fp32 11.8 -> 4.0 ms, 1x1 in fp16 0.26 -> 0.14 ms, the rest is the same.
bf16 stays slow (input gradient of 3x3 with 320 channels: 96 ms, in fp16 1.1 ms).

## Real models in PyTorch

`tests/models.py chronos|sam2|lora`, records in `logs/model-*.txt`. One run per model, all pass. It needs `transformers`, `peft` and `chronos-forecasting`, and the models in the Hugging Face cache; `install.sh` does not add these.

| model | accuracy | GPU | CPU | VRAM |
|---|---|---|---|---|
| Chronos-2 (forecasting), 32 series | 1e-6 from the CPU | 131 ms | 847 ms | 0.5 GB |
| SAM 2.1 small (segmentation), image 1024 | same mask as the CPU | 228 ms | 1498 ms | 0.9 GB |
| Qwen3-0.6B, LoRA training in fp16, 4x256 | same next token as the CPU; loss 2.88 -> 0.03 | 1069 tokens/s | not measured | 5.1 GB |

## llama.cpp

Tokens per second, median of 5 runs, ROCm and Vulkan in one session from the same commit: see the table in README.md (`logs/llama-before.txt`, `logs/llama-final.txt`).
Generation with 4096 tokens already in the context (`logs/llama-depth.txt`), ROCm against Vulkan: 4B 51.3 and 48.1, 7B 39.1 and 36.0 t/s. Before patch 07 the 7B model was at 28.0 t/s here.

What gave the speed:
1. dot2/dot4 instructions.
2. `mul_mat_vec_q_walk` (generation): persistent thread groups keep the results and write them at the end. Even 148 writes per 218 MB matrix lower the memory read speed from 221 to 202 GB/s, and a write in each row lowers it to 177.
3. `mmq-navi14.cu` (prompt, Q4_K, Q5_K, Q6_K and Q8_0): each thread keeps its own row of weights in registers, the input comes through the scalar path, LDS is not used.
4. `fattn-navi14.cu` (attention for prompts): the same idea, K through DPP8, V through the scalar path. 1.6 to 4 times faster.
5. Attention for generation: fewer blocks, and one empty head when the head ratio is not a power of two. 28/4 heads (7B) with 4096 tokens: 434 -> 59 us, 40/8: 851 -> 111 us.
6. Q, K and V have the same input, so it is quantized once.

Checks of the final version, with a clean kernel log: `FLASH_ATTN_EXT` 4466/4466, `MUL_MAT` and `MUL_MAT_ID` 3944/3944, `tests/mmq.sh` 252 shapes against an exact computation (largest error 9.3e-8), `tests/fa.sh` 94 checks (largest 2.3e-5, limit 1e-4).
Perplexity old -> new: 4B 9.971 -> 9.965, 7B 6.397 -> 6.391. Endurance (`tests/tools/fa-stress.cpp`): over 215,000 repetitions, each result identical bit by bit.

The Q8_0 kernel has one known slow case: 32 to 47 tokens with matrices of about 19000 rows (7B size) are up to 30 % slower than with the old kernel.

A build for `gfx10-1-generic` gives wrong results in generation, also with the original `mmvq.cu` (177 of 2845 tests). This is an older llama.cpp fault. The new kernels are used only in builds for `gfx1012` (`GGML_HIP_GFX1012`).

## Ternary Bonsai (PTQ1_0) in the fork of PrismML

A block has 128 weights in 28 bytes: 5 trits per byte and one fp16 scale. Raw records: `logs/llama-prism.txt`.

- Generation: the trits are never unpacked. With S = 256*(byte ^ 0x80) as a 16 bit number, 3*S[n] - S[n+1] is 65536*(trit - 1), so the dot product needs one packed multiplication and one `v_dot2_i32_i16` per 2 weights. The input is quantized to 16 bits, which is more accurate than the usual 8.
- Generation: each thread keeps the coefficients of one block of 128 columns in registers and walks over the rows, 24 waves per WGP. 132 to 352 waves in total were not faster than 264, and loading two rows ahead did not help.
- Prompt: the same idea as `mmq-navi14.cu`, with the trits unpacked to {0,1,2} in registers and the input in scalar registers.
- The fork had an older `gated_delta_net.cu` and used `ds_bpermute` for sums over a wave. Both taken from upstream: prompt 191 -> 210 t/s.
- Checks: `MUL_MAT` 273/273 and `MUL_MAT_VEC_FUSION` 137/137 for ptq1_0, `GATED_DELTA_NET` 74/74, 99 awkward shapes against an exact computation. Perplexity of the 27B model on a short text: ROCm 5.586, Vulkan 5.599.

## The CPU is not a good reference for Qwen3.5 models

Ornith 9B Q4_K_M, 2 x 512 tokens, mean KL divergence against Vulkan: ROCm in batches 0.0020, ROCm token by token 0.0021, CPU backend 0.0174.
In chats of up to 5000 tokens the top log probabilities differ by about 0.8 between ROCm and Vulkan, and by the same amount between Vulkan with one and with two parallel chats. The CPU differs by about 1.8. So compare such models with Vulkan, and judge a difference against the noise of Vulkan with itself.

## How close this is to the limits of the card

| what | now | limit of the card | used |
|---|---|---|---|
| generation 4B / 7B | 62.7 / 41.4 t/s | 88 / 50 t/s (only reading the weights at 221 GB/s) | 71 % / 82 % |
| prompt 4B, pp512 | about 4.6 TMAC/s | about 10 TMAC/s (int8 dot) | about 46 % |
| fp16 matmul in PyTorch, 2048x2048 | 8.5 TFLOPS | about 10.7 TFLOPS | about 80 % |

The limits are ideal and cannot be fully reached (unpacking the weights, gaps between kernels, attention).

## Learned about the card

- About 1.5 us are lost between two kernels (computed from a profile, the cause was not measured), so only fewer kernels help. Kernel arguments are in host memory, and the runtime ignores `HIP_FORCE_DEV_KERNARG` for gfx1012 (`rocsettings.cpp`).
- Attention with few queries: about 128 waves in total are faster than a full card. The small L2 cache is the likely reason, but this was not measured separately.
- A `volatile` read bypasses the cache and waits. For prefetching use a normal read and `asm volatile("" :: "v"(x))`.
- Scalar read latency: cache 64, GL1 131, VRAM about 490 cycles. A kernel that uses only the scalar path is limited by it.
- Waves per SIMD: 5 with up to 200 registers, 6 with up to 168. `__launch_bounds__` must have the real number of threads.
- FP16 sums lose accuracy with the number of cells: 1024 per block give an error of 2.3e-5, 4096 give 1e-4.
- Compiler: `__builtin_bit_cast` on a vector from address space 4 ignored the index (wrong results). A `continue` in the middle of the main loop doubles the registers.

## Do not repeat

- **Blocks of 20 waves (640 threads with 184 registers): the queue hangs, "Illegal opcode in command stream".** Twice; the card recovered without a reset.
- **Two accuracy tests with 4 processes each at once:** `ring sdma0 timeout`, "unsuccessful queues preemption", then a reset of the card. The desktop session died. That is why `tests/gpu.sh` has a lock.
- No gain: larger blocks, CU mode, shifted starts, FP32 sums (more accurate but slower), manual register allocation, `GGML_CUDA_GRAPH_OPT=1`.
- `K_vram=512` looked like 1145 t/s, but it was false: `load_tiles` read only 256 of 512 columns.

## Temperature

Sampled every 50 ms while training the CNN:

| | median | p95 | highest spike | time paused |
|---|---|---|---|---|
| no pauses | 79 C | 82 C | 94 C | 0 |
| pause at 78, continue at 68 (2 s average) | 76 C | 78 C | 91 C | 2 % |

Spikes last about a third of a second, when the card draws the full 120 W. Pauses do not prevent them; the power limit is there for that.
Prompt processing with Q8_0 is the hottest load so far, with spikes up to 93 C in kernel tests.
The guard can be checked without load on the card: `python3 tests/gpu_guard_test.py`.

## Working on the kernels

`tests/tools/variant.sh` builds a trial library in seconds and `tests/ab.sh` compares it with the existing one. After a change run `tests/ops.sh` (also with `OP=FLASH_ATTN_EXT`), `tests/mmq.sh` and `tests/fa.sh`.
The rest of `tests/tools/` are small probes for measuring the card.

Ideas that were not tried: larger loads for Q5_K in generation (it is 6 % behind Vulkan, Q4_K and Q6_K have them in patch 03), bf16 in PyTorch (the largest gap), fewer kernels per token (an estimated 1 to 3 %), a test of several hours.
