"""int8 x int8 -> int32 matrix multiplication directly through rocBLAS (PyTorch does not offer it). Bit-exact check and speed.

    python tests/rocblas_i8.py
"""
import ctypes
import glob
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _rocm_sdk_libraries
from accuracy import logint
from bench import seconds

lib = ctypes.CDLL(glob.glob(os.path.dirname(_rocm_sdk_libraries.__file__) + "/lib/librocblas.so.*")[0])
I32, NO, YES = ctypes.c_int32, 111, 112
handle = ctypes.c_void_p()
torch.zeros(1, device="cuda")
assert lib.rocblas_create_handle(ctypes.byref(handle)) == 0


def gemm(a, b, c, ta, tb, m, n, k):
    """C = op(A) op(B), column-major, as rocBLAS expects. i8_r = 160, i32_r = 162."""
    p = lambda t: ctypes.c_void_p(t.data_ptr())
    rc = lib.rocblas_gemm_ex(handle, YES if ta else NO, YES if tb else NO, m, n, k, ctypes.byref(I32(1)),
                             p(a), 160, k if ta else m, p(b), 160, n if tb else k, ctypes.byref(I32(0)),
                             p(c), 162, m, p(c), 162, m, 162, 0, 0, 0)
    assert rc == 0, f"rocblas_gemm_ex returned {rc}"


def case(m, n, k, ta, tb):
    """Tensors of (columns, rows) in torch are column-major matrices of (rows x columns) in BLAS."""
    r = lambda *s: torch.randint(-128, 128, s, dtype=torch.int8, device="cuda")
    a, b = r(*((m, k) if ta else (k, m))), r(*((k, n) if tb else (n, k)))
    return a, b, torch.empty(n, m, dtype=torch.int32, device="cuda")


bad = 0
for ta in (0, 1):
    for tb in (0, 1):
        wrong = []
        for _ in range(150):
            m, n, k = logint(1, 1500), logint(1, 1500), logint(1, 1500)
            a, b, c = case(m, n, k, ta, tb)
            gemm(a, b, c, ta, tb, m, n, k)
            torch.cuda.synchronize()
            A, B = a.double() if ta else a.double().t(), b.double().t() if not tb else b.double()
            if not torch.equal(c.double().t(), A @ B):
                wrong.append((m, n, k))
        bad += len(wrong)
        speed = []
        for m, n, k in ((2048, 2048, 2048), (4096, 384, 1536), (256, 256, 256)):
            a, b, c = case(m, n, k, ta, tb)
            speed.append(2 * m * n * k / seconds(lambda: gemm(a, b, c, ta, tb, m, n, k)) / 1e12)
        print(f"i8 {'NT'[ta]}{'NT'[tb]}  wrong shapes {len(wrong)}/150 {wrong[:3]}  TOPS 2048³ {speed[0]:.2f}, 4096x384x1536 {speed[1]:.2f}, 256³ {speed[2]:.2f}", flush=True)
sys.exit(bool(bad))
