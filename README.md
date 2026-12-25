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
| Qwen3-4B Q5_K_M * | prompt, 512 tokens | 176 | **1253** | 550 |
| | generation | 47.7 | 52.4 | **55.9** |
| Qwen3-4B Q8_0 * | prompt, 512 tokens | 231 | **1360** | 653 |
| | generation | 36.5 | **40.7** | 39.6 |
| Ternary Bonsai 27B PTQ1_0 ** | prompt, 512 tokens | 25 | **210** | 48 |
| | generation | 9.2 | **24.5** | 20.8 |

\* average of 2 to 3 runs, see [logs/llama-stages.txt](logs/llama-stages.txt).
\*\* a 27B model with ternary weights (6 GB), in the llama.cpp fork of PrismML, see [logs/llama-prism.txt](logs/llama-prism.txt).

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

./install.sh bonsai                  # Ternary Bonsai models: builds the llama.cpp fork of PrismML, downloads the 9B model (2 GB)
./run.sh chat models/Ternary-Bonsai-2-9B-PTQ1_0.gguf
```

`run.sh` uses the fork for every model with `PTQ1_0` in its file name. The 27B model fills most of the 8 GB, so close other programs that use the card.
After `git pull`, delete `build/install/llama.ok` and run `./install.sh` again to get new llama.cpp patches.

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
- Fast prompt processing in llama.cpp covers Q4_K, Q5_K, Q6_K and Q8_0 weights (for example `Q4_K_M`). Other types also run, but slower.
- Generation with `Q5_K_M` is a little slower than with Vulkan.
- Runs of several hours are untested.
- Do not set `HSA_OVERRIDE_GFX_VERSION`; the scripts unset it.
- Build llama.cpp for `gfx1012` only. `gfx10-1-generic` gives wrong results on this card, also without these patches.

## Taking this further

You are welcome to take any part, rewrite it and submit it upstream under your own name; the MIT license allows it.
The llama.cpp work is split into [nine small patches](patches/llama), each one tested and measured. [NOTES.md](NOTES.md#pieces-that-could-go-upstream) lists them and how to test them.

Reports from other Navi 14 cards (RX 5500, 5500M, 5300, Pro 5500M, W5500) are very useful, also when something fails.
Run `./report.sh` after the install: it tests the card for a few minutes and writes `report.txt` for a GitHub issue. It sends nothing and leaves out user name, computer name and paths.

## What is where

- `install.sh`, `run.sh`, `report.sh`, `power-limit.sh`, `gpu_guard.py`: installation, running, test report, power limit and heat protection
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
| `llama/01-dot-instructions.patch` | [llama.cpp PR 29427](https://github.com/ggml-org/llama.cpp/pull/29427) (rekk30), with gfx1011 added |
| `llama/09-concat-transpose.patch` | kernel from the [llama.cpp fork of PrismML](https://github.com/PrismML-Eng/llama.cpp) |
| the other patches in `llama/` | written here |
| `llama-prism-navi14.patch` | the ternary kernels are written here; it also contains `llama/01`, `02`, `04` and two parts of upstream llama.cpp, listed in the patch |
| `gfx1010-tuned-rocblas-i8.diff` | addition to [gfx1010-tuned-rocblas](https://github.com/fekoester/gfx1010-tuned-rocblas) (fekoester) |
| `miopen-gfx1012.diff` | rocm-libraries PRs [17927](https://github.com/ROCm/rocm-libraries/pull/17927), [17928](https://github.com/ROCm/rocm-libraries/pull/17928) and [17934](https://github.com/ROCm/rocm-libraries/pull/17934) (PelaGB17) |

## License

The work written here is under the [MIT license](LICENSE). Patches keep the licenses of their projects, see [licenses/](licenses).
