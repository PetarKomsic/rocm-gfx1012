"""Speed on the card: GEMM per type and transposition, and convolutions. Each number is the median of 15 samples.

    python tests/bench.py gemm|conv  [> logs/bench-NAME.txt]
"""
import statistics
import sys
import time

import torch
import torch.nn.functional as F

DEV = "cuda"
DT = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}


def seconds(f, samples=15):
    """Median duration of one call of f. Each sample takes at least about 20 ms, so synchronization does not distort it."""
    def run(n):
        torch.cuda.synchronize()
        t = time.perf_counter()
        for _ in range(n):
            f()
        torch.cuda.synchronize()
        return (time.perf_counter() - t) / n

    run(3)  # compile the kernels and wake the card
    n = max(1, round(0.02 / run(3)))
    return statistics.median(run(n) for _ in range(samples))


def gemm():
    # same shapes as fekoester/gfx1010-tuned-rocblas bench/mmcheck.py, for comparison with the RX 5700
    shapes = [("square 2048", 2048, 2048, 2048), ("x @ W^T", 16384, 1536, 384), ("grad weights", 1536, 384, 16384),
              ("grad output", 4096, 384, 16384), ("output", 16384, 4096, 384), ("small 256", 256, 256, 256)]
    print(f"{'TFLOPS':5s} {'shape':14s} {'M x N x K':>18s}     NN     NT     TN     TT")
    for name, dt in DT.items():
        for label, m, n, k in shapes:
            row = []
            for ta in (0, 1):
                for tb in (0, 1):
                    a = torch.randn(k, m, device=DEV, dtype=dt).t() if ta else torch.randn(m, k, device=DEV, dtype=dt)
                    b = torch.randn(n, k, device=DEV, dtype=dt).t() if tb else torch.randn(k, n, device=DEV, dtype=dt)
                    row.append(2 * m * n * k / seconds(lambda: a @ b) / 1e12)
            print(f"{name:6s} {label:14s} {f'{m}x{n}x{k}':>18s} " + " ".join(f"{v:6.2f}" for v in row), flush=True)


def conv():
    print(f"{'ms':6s} {'convolution':34s} forward    grad x   grad w")
    for name, dt in DT.items():
        for b, ci, co, k, s, g, hw in [(8, 64, 64, 3, 1, 1, 56), (8, 256, 256, 3, 1, 1, 14), (2, 320, 320, 3, 1, 1, 64),
                                       (8, 256, 64, 1, 1, 1, 56), (8, 3, 64, 7, 2, 1, 224), (8, 128, 128, 3, 2, 1, 56),
                                       (8, 96, 96, 7, 1, 96, 56)]:
            x = torch.randn(b, ci, hw, hw, device=DEV, dtype=dt)
            w = torch.randn(co, ci // g, k, k, device=DEV, dtype=dt)
            op = lambda x, w: F.conv2d(x, w, stride=s, padding=k // 2, groups=g)
            y = torch.randn_like(op(x, w))
            gx = lambda: torch.nn.grad.conv2d_input(x.shape, w, y, stride=s, padding=k // 2, groups=g)
            gw = lambda: torch.nn.grad.conv2d_weight(x, w.shape, y, stride=s, padding=k // 2, groups=g)
            t = [seconds(f) * 1e3 for f in (lambda: op(x, w), gx, gw)]
            print(f"{name:6s} {f'b{b} {ci}->{co} k{k} s{s} g{g} {hw}x{hw}':34s} " + " ".join(f"{v:8.2f}" for v in t), flush=True)


if __name__ == "__main__":
    {"gemm": gemm, "conv": conv}[sys.argv[1]]()
