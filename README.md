# ROCm on the RX 5500 XT (gfx1012)

> [!WARNING]
> **This project was made with AI.** The code, scripts, tests, measurements and text were written by Claude (Anthropic) in Claude Code,
> directed by the owner of this repository. No GPU driver expert has reviewed it, and it was tested on a single card. Use at your own risk.

PyTorch and llama.cpp over ROCm on the AMD Radeon RX 5500 XT 8 GB (Navi 14), a card with little official support.
It contains compute kernels, build recipes and tests, not a driver: the kernel driver and the ROCm runtime are used unchanged.
Not affiliated with AMD.

## Results

llama.cpp, tokens per second, median of 5 runs, same commit for ROCm and Vulkan:

| model | test | stock ROCm | this repo | Vulkan |
|---|---|---|---|---|
| Qwen3-4B Q4_K_M | prompt, 512 tokens | 187 | **1280** | 752 |
| | prompt, 2048 tokens | 130 | **1189** | 655 |
| | generation | 51.6 | **62.7** | 62.1 |
| Qwen2.5-7B Q4_K_M | prompt, 512 tokens | 139 | **743** | 452 |
| | prompt, 2048 tokens | 123 | **724** | 427 |
| | generation | 34.1 | **41.4** | 38.4 |

PyTorch:

| test | stock | this repo |
|---|---|---|
| GPT training (4.3M parameters), fp16, tokens/s | 4723 | **96253** |
| matrix multiply 2048x2048, fp16 (A transposed), TFLOPS | 0.07 | **8.52** |
| RNN, GRU, LSTM | error | **works** |

A small CNN ([examples/cnn.py](examples/cnn.py)) reaches 89.3 % on CIFAR-10 in 8 epochs, at about 3200 images/s in fp16 and 1.1 GB of VRAM.
The same network runs at about 350 images/s on a Ryzen 5 5600X in fp32.

Results were compared with the CPU and with the official llama.cpp tests. [NOTES.md](NOTES.md) has the details, the failed attempts and what was learned about the card. [logs/](logs) has the raw records.

## Install and run

```sh
git clone https://github.com/PetarKomsic/rocm-gfx1012 && cd rocm-gfx1012
./install.sh                         # checks your system, downloads and builds everything, no sudo; about 25 min and 18 GB
./run.sh python examples/cnn.py      # PyTorch, the device is called "cuda"

./install.sh model                   # language model, 2.5 GB
./run.sh chat [model.gguf]           # chat in the terminal
./run.sh server [model.gguf]         # chat in the browser, http://localhost:8080
```

If something is missing, the script prints the package command for Arch and Debian. If a step fails, run it again: finished steps are skipped.
Everything stays in this folder, so deleting the folder removes it all. There are no prebuilt libraries on purpose.
Tested on an Arch based distribution, kernel 7.3.9, Python 3.14. Other distributions are untested.

## Protecting the card

- `./run.sh` watches the hotspot without sudo ([gpu_guard.py](gpu_guard.py)): at an average of 85 C it pauses the program until the chip is down to 72 C, then continues. At 100 C it stops the program (the critical limit of the card is 105 C).
- Only a lower power limit can reduce short spikes (measured up to 94 C). The default is 120 W, the allowed range is 60 to 120. Changing the limit with this script has not been tested yet:
  ```sh
  ./power-limit.sh                    # only show the state
  sudo ./power-limit.sh 90            # until reboot
  sudo ./power-limit.sh 90 permanent  # also after reboots
  sudo ./power-limit.sh reset         # factory limit
  ```
- `./run.sh` lets only one program use the card at a time. Eight test processes at once hung the card and killed the desktop.

## Limits

- `bf16` is up to 90 times slower than `fp16` in some operations. Use `fp16` with a `GradScaler`.
- Fast prompt processing in llama.cpp covers Q4_K and Q6_K weights only (for example `Q4_K_M`).
- Runs of several hours are untested.
- Do not set `HSA_OVERRIDE_GFX_VERSION`; the scripts unset it.
- Build llama.cpp for `gfx1012` only. `gfx10-1-generic` gives wrong results on this card, also without these patches.

## Taking this further

You are welcome to take any part, rewrite it and submit it upstream under your own name; the MIT license allows it.
[NOTES.md](NOTES.md#pieces-that-could-go-upstream) lists the independent pieces, what each one gives and how to test it.
Reports from other Navi 14 cards (RX 5500, 5500M, 5300, Pro 5500M, W5500) are very useful, also when something fails.

## What is where

- `install.sh`, `run.sh`, `power-limit.sh`, `gpu_guard.py`: installation, running, power limit and heat protection
- `examples/`: a CNN as a starting point for your own network
- `patches/`: changes to other projects
- `tests/`: accuracy and speed tests; everything on the card goes through `tests/gpu.sh`
- `logs/`: raw records (some labels were translated to English afterwards, the numbers are unchanged)

## Authors

- [PetarKomsic](https://github.com/PetarKomsic): idea, goals, rules and hardware
- Claude (Anthropic), co-author: code, tests, measurements and documentation

## Work by others

| file in `patches/` | origin |
|---|---|
| `llama-gfx1012.diff` | dot product instructions from [llama.cpp PR 29427](https://github.com/ggml-org/llama.cpp/pull/29427) (rekk30), the rest was written here |
| `llama-pr29427.diff` | the same PR, unchanged |
| `gfx1010-tuned-rocblas-i8.diff` | addition to [gfx1010-tuned-rocblas](https://github.com/fekoester/gfx1010-tuned-rocblas) (fekoester) |
| `miopen-gfx1012.diff`, `rocm-libraries-pr*.diff` | rocm-libraries PRs [17927](https://github.com/ROCm/rocm-libraries/pull/17927), [17928](https://github.com/ROCm/rocm-libraries/pull/17928) and [17934](https://github.com/ROCm/rocm-libraries/pull/17934) (PelaGB17) |
| `rocm-systems-pr11299.diff` | [rocm-systems PR 11299](https://github.com/ROCm/rocm-systems/pull/11299) (mahbd); not needed here in the end, see NOTES.md |

## License

The work written here is under the [MIT license](LICENSE). Patches keep the licenses of their projects, see [licenses/](licenses).
