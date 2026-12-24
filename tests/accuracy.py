"""Does the card compute correctly? Each group compares the GPU with a CPU reference (fp64) in its own process,
because a card failure takes the whole process down.

    python tests/accuracy.py            # all groups
    python tests/accuracy.py matmul rnn # only some

OK     the error is within the limit for that data type
WRONG  silently wrong result (the worst outcome)
ERROR  the operation reported an error
"""
import itertools
import os
import subprocess
import sys

GROUPS = {}
BAD = []


def group(f):
    GROUPS[f.__name__] = f
    return f


def report(name, err, tol):
    ok = err <= tol  # NaN fails here, because a comparison with NaN is false
    if not ok:
        BAD.append(name)
    print(f"{'OK   ' if ok else 'WRONG'} {name:58s} err={err:.1e} limit={tol:.0e}", flush=True)


def attempt(name, f):
    try:
        f()
    except Exception as e:
        BAD.append(name)
        print(f"ERROR {name:58s} {type(e).__name__}: {str(e).splitlines()[0][:160]}", flush=True)


def num(err):
    """The error as a number. NaN becomes huge, because max() and comparisons would silently skip it."""
    return torch.nan_to_num(torch.as_tensor(err, dtype=torch.float64), nan=1e300, posinf=1e300).item()


def rel(got, ref):
    """Largest error relative to the largest value of the reference."""
    ref = ref.detach().double().cpu()
    got = got.detach().double().cpu()
    return num((got - ref).abs().max() / ref.abs().max().clamp_min(1e-30))


if __name__ == "__main__" and (len(sys.argv) < 3 or sys.argv[1] != "--child"):
    names = sys.argv[1:] or "matmul exact blas conv attention norm rnn ops grads train fuzz_matmul fuzz_conv".split()
    failed = []
    for n in names:
        print(f"\n===== {n}", flush=True)
        try:
            rc = subprocess.run([sys.executable, __file__, "--child", n], timeout=1200).returncode
        except subprocess.TimeoutExpired:
            rc = "timeout"
        if rc:
            failed.append(f"{n} ({rc})")
    print("\nFAILED GROUPS:", ", ".join(failed) if failed else "none")
    sys.exit(bool(failed))

import torch
import torch.nn as nn
import torch.nn.functional as F

DEV = "cuda"
F32, F16, BF16 = torch.float32, torch.float16, torch.bfloat16
NAME = {F32: "fp32", F16: "fp16", BF16: "bf16"}
EPS = {d: torch.finfo(d).eps for d in NAME}
torch.manual_seed(0)
assert max(num(e) for e in (1e-8, float("nan"), 2e-8)) > 1  # NaN must not get lost


def pair(m, k, n, ta, tb, make):
    """A (m x k) and B (k x n); the T variants are really transposed in memory, so BLAS gets the T flag."""
    a = make(k, m).t() if ta else make(m, k)
    b = make(n, k).t() if tb else make(k, n)
    return a, b


SHAPES = [(1, 1, 1), (3, 5, 7), (17, 33, 65), (64, 64, 64), (127, 129, 131), (256, 256, 256), (512, 384, 640),
          (1000, 1000, 1000), (1024, 4096, 256), (4096, 64, 512), (384, 8192, 1536), (2048, 2048, 2048), (1, 777, 512),
          (777, 512, 1), (4096, 1, 4096)]


@group
def matmul():
    """Error relative to |A||B|, the natural measure for matrix multiplication.

    fp32 may reach 8 eps: the GPU adds in sequence, so even a correct result is 2 to 3 eps off (also measured on the CPU in fp32).
    Half of the smallest number of the type is subtracted, because results below the normal range of fp16 (6e-5) must be rounded.
    """
    for dt in NAME:
        for ta, tb in itertools.product((False, True), repeat=2):
            worst, where = 0.0, None
            tag = f"{NAME[dt]} {'NT'[ta]}{'NT'[tb]}"

            def f():
                nonlocal worst, where
                for m, k, n in SHAPES:
                    a, b = pair(m, k, n, ta, tb, lambda *s: (torch.rand(*s) * 2 - 1).to(dt))
                    got = (a.to(DEV) @ b.to(DEV)).double().cpu()
                    A, B = a.double(), b.double()
                    tiny = torch.finfo(dt).smallest_normal * EPS[dt] / 2
                    e = num((((got - A @ B).abs() - tiny).clamp_min(0) / (A.abs() @ B.abs()).clamp_min(1e-30)).max())
                    if e > worst:
                        worst, where = e, (m, k, n)
                report(f"matmul {tag}, worst {where}", worst, (8 if dt == F32 else 2) * EPS[dt])

            attempt(f"matmul {tag}", f)


@group
def exact():
    """Small integers: the result must be bit-exact, with no tolerance."""
    for dt, lim, kmax in ((F32, 8, 8192), (F16, 2, 512), (BF16, 1, 128)):
        for ta, tb in itertools.product((False, True), repeat=2):
            def f():
                diff = 0
                for m, k, n in SHAPES:
                    k = min(k, kmax)
                    a, b = pair(m, k, n, ta, tb, lambda *s: torch.randint(-lim, lim + 1, s).to(dt))
                    got = (a.to(DEV) @ b.to(DEV)).double().cpu()
                    diff += (got != a.double() @ b.double()).sum().item()
                report(f"exact {NAME[dt]} {'NT'[ta]}{'NT'[tb]}, number of wrong elements", diff, 0)

            attempt(f"exact {NAME[dt]} {'NT'[ta]}{'NT'[tb]}", f)


@group
def blas():
    """alpha/beta, batches, vectors and the batched outer product (a path that torch 2.15 sends to Triton)."""
    for dt in NAME:
        t = lambda *s: (torch.rand(*s) * 2 - 1).to(dt)
        cases = {
            "addmm beta=0.5 alpha=2": (lambda c, a, b: torch.addmm(c, a, b, beta=0.5, alpha=2), (t(300, 200), t(300, 500), t(500, 200))),
            "bmm 8x65x129x33": (torch.bmm, (t(8, 65, 129), t(8, 129, 33))),
            "bmm 512x64x32x64": (torch.bmm, (t(512, 64, 32), t(512, 32, 64))),
            "bmm outer product K=1": (torch.bmm, (t(64, 128, 1), t(64, 1, 256))),
            "baddbmm": (lambda c, a, b: torch.baddbmm(c, a, b, beta=-1, alpha=0.5), (t(8, 64, 32), t(8, 64, 100), t(8, 100, 32))),
            "mv": (torch.mv, (t(1000, 777), t(777))),
            "mv T": (lambda a, x: torch.mv(a.t(), x), (t(1000, 777), t(1000))),
            "dot": (torch.dot, (t(100000), t(100000))),
            "ger": (torch.outer, (t(1000), t(777))),
        }
        for n, (op, args) in cases.items():
            attempt(f"{NAME[dt]} {n}", lambda: report(
                f"{NAME[dt]} {n}", rel(op(*(x.to(DEV) for x in args)), op(*(x.double() for x in args))), 8 * EPS[dt]))


def grads_of(op, args, dt):
    """Output and gradients of `op` for the inputs `args`, on the GPU in type dt and on the CPU in fp64."""
    out = []
    for dev, d in ((DEV, dt), ("cpu", torch.float64)):
        xs = [x.to(dt).to(dev, d).requires_grad_() for x in args]
        y = op(*xs)
        torch.manual_seed(1)
        w = (torch.rand(y.shape) * 2 - 1).to(dt).to(dev, d)
        out.append([y, *torch.autograd.grad(y, xs, w)])
    return out


def check_grads(name, op, args, dt, tol, labels):
    def f():
        got, ref = grads_of(op, args, dt)
        for lab, g, r in zip(["output", *labels], got, ref):
            report(f"{NAME[dt]} {name}: {lab}", rel(g, r), tol)
    attempt(f"{NAME[dt]} {name}", f)


@group
def conv():
    cases = []
    for k, s, p, d, g in [(1, 1, 0, 1, 1), (3, 1, 1, 1, 1), (3, 2, 1, 1, 1), (5, 1, 2, 1, 1), (7, 2, 3, 1, 1),
                          (3, 1, 2, 2, 1), (3, 1, 1, 1, 32), (7, 1, 3, 1, 32), (3, 1, 1, 1, 4)]:
        cases.append((f"conv2d k{k} s{s} dil{d} grp{g}", 32, 64 if g < 32 else 32, k, g,
                      lambda x, w, b, s=s, p=p, d=d, g=g: F.conv2d(x, w, b, stride=s, padding=p, dilation=d, groups=g)))
    for dt in NAME:
        for n, ci, co, k, g, op in cases:
            args = (torch.randn(4, ci, 56, 56), torch.randn(co, ci // g, k, k) / k, torch.randn(co))
            check_grads(n, op, args, dt, 200 * EPS[dt] if dt == F32 else 12 * EPS[dt], ("grad x", "grad w", "grad b"))
        check_grads("conv2d 3->64 k7 s2 (ResNet input)", lambda x, w, b: F.conv2d(x, w, b, stride=2, padding=3),
                    (torch.randn(4, 3, 224, 224), torch.randn(64, 3, 7, 7) / 7, torch.randn(64)), dt,
                    200 * EPS[dt] if dt == F32 else 12 * EPS[dt], ("grad x", "grad w", "grad b"))
        check_grads("conv_transpose2d k4 s2", lambda x, w, b: F.conv_transpose2d(x, w, b, stride=2, padding=1),
                    (torch.randn(4, 32, 28, 28), torch.randn(32, 16, 4, 4) / 4, torch.randn(16)), dt,
                    200 * EPS[dt] if dt == F32 else 12 * EPS[dt], ("grad x", "grad w", "grad b"))
        check_grads("conv1d k5", lambda x, w, b: F.conv1d(x, w, b, padding=2),
                    (torch.randn(4, 32, 500), torch.randn(64, 32, 5) / 5, torch.randn(64)), dt,
                    200 * EPS[dt] if dt == F32 else 12 * EPS[dt], ("grad x", "grad w", "grad b"))


@group
def attention():
    for dt in NAME:
        tol = 100 * EPS[dt] if dt == F32 else 10 * EPS[dt]
        qkv = [torch.randn(4, 8, 128, 64) for _ in range(3)]
        mask = torch.rand(128, 128) > 0.3
        mask.fill_diagonal_(True)
        for n, kw in {"no mask": {}, "causal": {"is_causal": True}}.items():
            check_grads(f"SDPA {n}", lambda q, k, v, kw=kw: F.scaled_dot_product_attention(q, k, v, **kw), qkv, dt, tol,
                        ("grad q", "grad k", "grad v"))
        check_grads("SDPA bool mask", lambda q, k, v: F.scaled_dot_product_attention(q, k, v, attn_mask=mask.to(q.device)),
                    qkv, dt, tol, ("grad q", "grad k", "grad v"))


@group
def norm():
    for dt in NAME:
        tol = 200 * EPS[dt] if dt == F32 else 12 * EPS[dt]
        x2, x4 = torch.randn(64, 100, 256), torch.randn(8, 32, 28, 28)
        w, b, c, e = torch.rand(256) + 0.5, torch.randn(256), torch.rand(32) + 0.5, torch.randn(32)
        check_grads("LayerNorm", lambda x, w, b: F.layer_norm(x, (256,), w, b), (x2, w, b), dt, tol, ("grad x", "grad w", "grad b"))
        check_grads("RMSNorm", lambda x, w: F.rms_norm(x, (256,), w), (x2, w), dt, tol, ("grad x", "grad w"))
        check_grads("GroupNorm", lambda x, w, b: F.group_norm(x, 8, w, b), (x4, c, e), dt, tol, ("grad x", "grad w", "grad b"))
        check_grads("BatchNorm", lambda x, w, b: F.batch_norm(x, None, None, w, b, training=True), (x4, c, e), dt, tol,
                    ("grad x", "grad w", "grad b"))


@group
def rnn():
    for cls, bi, miopen in itertools.product((nn.RNN, nn.GRU, nn.LSTM), (False, True), (True, False)):
        name = f"{cls.__name__}{' bidirectional' if bi else ''}{'' if miopen else ' without MIOpen'}"
        torch.backends.cudnn.enabled = miopen

        def f():
            net = cls(32, 64, num_layers=2, bidirectional=bi, batch_first=True)
            x = torch.randn(8, 50, 32)
            res = []
            for dev, d in ((DEV, F32), ("cpu", torch.float64)):
                m = cls(32, 64, num_layers=2, bidirectional=bi, batch_first=True).to(dev, d)
                m.load_state_dict(net.state_dict())
                xi = x.to(dev, d).requires_grad_()
                y, _ = m(xi)
                y.square().sum().backward()
                res.append([y, xi.grad, *(p.grad for p in m.parameters())])
            report(f"fp32 {name}: output", rel(res[0][0], res[1][0]), 1e-4)
            report(f"fp32 {name}: grad input", rel(res[0][1], res[1][1]), 1e-4)
            report(f"fp32 {name}: grad weights", max(rel(a, b) for a, b in zip(res[0][2:], res[1][2:])), 1e-4)

        attempt(f"fp32 {name}", f)


@group
def ops():
    """Other operations that models use all the time."""
    x, y = torch.randn(257, 1023), torch.randn(257, 1023)
    unary = {"softmax": lambda t: t.softmax(-1), "log_softmax": lambda t: t.log_softmax(-1), "gelu": F.gelu,
             "gelu tanh": lambda t: F.gelu(t, approximate="tanh"), "silu": F.silu, "tanh": torch.tanh, "sigmoid": torch.sigmoid,
             "exp": torch.exp, "sin": torch.sin, "sum": lambda t: t.sum(0), "mean": lambda t: t.mean(1), "var": lambda t: t.var(1),
             "max": lambda t: t.amax(1), "norm": lambda t: t.norm(dim=1), "logsumexp": lambda t: t.logsumexp(1),
             "interpolate": lambda t: F.interpolate(t[None, None], scale_factor=2, mode="bilinear"),
             "avg_pool2d": lambda t: F.avg_pool2d(t[None, None], 3), "max_pool2d": lambda t: F.max_pool2d(t[None, None], 3)}
    for dt in NAME:
        for n, f in unary.items():
            attempt(f"{NAME[dt]} {n}", lambda: report(f"{NAME[dt]} {n}", rel(f(x.to(DEV, dt)), f(x.to(dt).double())),
                                                      64 * EPS[dt] if dt == F32 else 8 * EPS[dt]))
        attempt(f"{NAME[dt]} mul/add/div", lambda: report(
            f"{NAME[dt]} mul/add/div", rel(x.to(DEV, dt) * y.to(DEV, dt) + x.to(DEV, dt) / (y.to(DEV, dt).abs() + 1),
                                           x.to(dt).double() * y.to(dt).double() + x.to(dt).double() / (y.to(dt).double().abs() + 1)),
            8 * EPS[dt]))
    i = torch.randint(0, 257, (5000,))
    same = {"sort": lambda t, i: t.sort(1).values, "argsort": lambda t, i: t.argsort(dim=1, stable=True), "topk": lambda t, i: t.topk(20, 1).values,
            "index_select": lambda t, i: t[i], "index_add": lambda t, i: torch.zeros_like(t).long().index_add_(0, i, torch.ones(5000, 1023, dtype=torch.long, device=t.device)),
            "cumsum int": lambda t, i: i.cumsum(0), "nonzero": lambda t, i: (t > 1).nonzero(), "unique": lambda t, i: i.unique(),
            "where": lambda t, i: torch.where(t > 0, t, -t), "embedding": lambda t, i: F.embedding(i, t), "tril": lambda t, i: t.tril(),
            "scatter": lambda t, i: torch.zeros_like(t).scatter_(1, t.argsort(dim=1, stable=True), t), "bitwise": lambda t, i: (i * 7919) ^ (i >> 3)}
    for n, f in same.items():
        attempt(n, lambda: report(f"{n} (must be equal)", (f(x.to(DEV), i.to(DEV)).cpu() != f(x, i)).sum().item(), 0))
    a = torch.randn(200, 200)
    spd = a @ a.t() + 200 * torch.eye(200)
    lin = {"inverse": lambda t: torch.linalg.inv(t), "cholesky": torch.linalg.cholesky, "solve": lambda t: torch.linalg.solve(t, t[:, :5] + 1),
           "svdvals": torch.linalg.svdvals, "eigvalsh": torch.linalg.eigvalsh, "fft": lambda t: torch.view_as_real(torch.fft.fft2(t))}
    for n, f in lin.items():
        attempt(f"linalg {n}", lambda: report(f"linalg {n}", rel(f(spd.to(DEV)), f(spd.double())), 1e-4))


def logint(lo, hi):
    """Random integer, uniform in order of magnitude, to hit both small and large shapes."""
    return round(lo * (hi / lo) ** torch.rand(()).item())


@group
def fuzz_matmul(n=400):
    """Random shapes with small integers: the result must be bit-exact. Each type x transposition gets n shapes."""
    for dt, lim, kmax in ((F32, 8, 8192), (F16, 2, 512), (BF16, 1, 128)):
        for ta, tb in itertools.product((False, True), repeat=2):
            def f():
                bad = []
                for _ in range(n):
                    m, k, nn_ = logint(1, 2500), logint(1, min(kmax, 2500)), logint(1, 2500)
                    make = lambda *s: torch.randint(-lim, lim + 1, s, device=DEV).to(dt)
                    a, b = pair(m, k, nn_, ta, tb, make)
                    # reference: fp64 on the GPU uses other (fallback) kernels, and 'exact' checks those against the CPU
                    if not torch.equal((a @ b).double(), a.double() @ b.double()):
                        bad.append((m, k, nn_))
                report(f"fuzz {NAME[dt]} {'NT'[ta]}{'NT'[tb]}, wrong shapes of {n} {bad[:3]}", len(bad), 0)

            attempt(f"fuzz {NAME[dt]} {'NT'[ta]}{'NT'[tb]}", f)


@group
def fuzz_conv(n=60):
    """Random convolutions, forward and both gradients. Error relative to the largest sum of |x|*|w|."""
    import random
    rnd = random.Random(0)
    for dt in (F32, F16):
        for _ in range(n):
            kh, kw = rnd.choice([(1, 1), (3, 3), (3, 3), (5, 5), (7, 7), (1, 3), (4, 4)])
            g = rnd.choice([1, 1, 1, 2, 8])
            ci, co = g * rnd.choice([1, 3, 8, 16, 32, 64, 128]), g * rnd.choice([1, 8, 16, 32, 64, 128])
            s, d, b = rnd.choice([1, 1, 2]), rnd.choice([1, 1, 1, 2]), rnd.choice([1, 2, 4, 8])
            h, w = rnd.randint(16, 96), rnd.randint(16, 96)
            p = rnd.choice([0, d * (kh // 2)])
            name = f"{NAME[dt]} b{b} {ci}->{co} k{kh}x{kw} s{s} d{d} p{p} g{g} {h}x{w}"

            def f():
                op = lambda x, W: F.conv2d(x, W, stride=s, padding=p, dilation=d, groups=g)
                args = (torch.randn(b, ci, h, w), torch.randn(co, ci // g, kh, kw) / kh)
                got, ref = grads_of(op, args, dt)
                mag = grads_of(op, tuple(x.abs() for x in args), F32)[1]  # scale: the same with all values positive (the gradient has |w| <= 1)
                e = max(num((a.double().cpu() - r).abs().max() / m.abs().max()) for a, r, m in zip(got, ref, mag))
                report(f"fuzz {name}", e, 100 * EPS[dt] if dt == F32 else 4 * EPS[dt])

            attempt(f"fuzz {name}", f)


class Tiny(nn.Module):
    """Small model with convolution, normalization, attention and an MLP."""

    def __init__(self):
        super().__init__()
        # no bias before BatchNorm: its gradient is exactly 0, so a relative error makes no sense
        self.c1, self.c2 = nn.Conv2d(3, 32, 3, padding=1, bias=False), nn.Conv2d(32, 64, 3, stride=2, padding=1)
        self.bn, self.ln = nn.BatchNorm2d(32), nn.LayerNorm(64)
        self.qkv, self.fc, self.head = nn.Linear(64, 192), nn.Linear(64, 256), nn.Linear(256, 10)

    def forward(self, x):
        x = self.c2(F.relu(self.bn(self.c1(x)))).flatten(2).transpose(1, 2)
        q, k, v = (t.unflatten(-1, (4, 16)).transpose(1, 2) for t in self.qkv(self.ln(x)).chunk(3, -1))
        x = x + F.scaled_dot_product_attention(q, k, v).transpose(1, 2).flatten(2)
        return self.head(F.gelu(self.fc(x)).mean(1))


@group
def grads():
    base = Tiny()
    x, y = torch.randn(16, 3, 32, 32), torch.randint(0, 10, (16,))
    ref = Tiny().double()
    ref.load_state_dict(base.state_dict())
    F.cross_entropy(ref(x.double()), y).backward()
    for amp, tol in ((None, 1e-3), (F16, 5e-2), (BF16, 2e-1)):
        def f():
            m = Tiny().to(DEV)
            m.load_state_dict(base.state_dict())
            with torch.autocast("cuda", dtype=amp or F16, enabled=amp is not None):
                out = m(x.to(DEV))
            (F.cross_entropy(out.float(), y.to(DEV)) * 1024).backward()
            for (n, p), q in zip(m.named_parameters(), ref.parameters()):
                report(f"{'fp32' if amp is None else 'autocast ' + NAME[amp]} grad {n}", rel(p.grad / 1024, q.grad), tol)
        attempt(f"grads {amp}", f)


@group
def train():
    """200 training steps: the loss on the GPU must follow the CPU."""
    base = Tiny()
    x = torch.randn(256, 3, 16, 16)
    y = (x[:, 0].mean((1, 2)) * 60 + 5).long().clamp(0, 9)
    curves = {}
    for tag, dev, dt, amp in (("cpu fp64", "cpu", torch.float64, None), ("fp32", DEV, F32, None), ("fp16", DEV, F32, F16), ("bf16", DEV, F32, BF16)):
        def f():
            m = Tiny().to(dev, dt)
            m.load_state_dict(base.state_dict())
            opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
            scaler = torch.amp.GradScaler("cuda", enabled=amp == F16)
            loss_curve = []
            for s in range(200):
                b = slice(s % 4 * 64, s % 4 * 64 + 64)
                with torch.autocast("cuda", dtype=amp or F16, enabled=amp is not None):
                    out = m(x[b].to(dev, dt))
                loss = F.cross_entropy(out if dev == "cpu" else out.float(), y[b].to(dev))
                opt.zero_grad()
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                loss_curve.append(loss.item())
            curves[tag] = loss_curve
            print(f"      {tag:9s} loss: " + " ".join(f"{loss_curve[i]:.3f}" for i in (0, 10, 25, 50, 100, 150, 199)))
        attempt(f"train {tag}", f)
    ref = curves["cpu fp64"]
    for tag, tol in (("fp32", 0.02), ("fp16", 0.1), ("bf16", 0.15)):
        if tag in curves:
            report(f"train {tag}: largest loss difference, first 50 steps", max(num(abs(a - b)) for a, b in zip(curves[tag][:50], ref)), tol)
            report(f"train {tag}: final loss minus CPU", sum(curves[tag][-20:]) / 20 - sum(ref[-20:]) / 20, tol)


if __name__ == "__main__":
    GROUPS[sys.argv[2]]()
    if BAD:
        print(f"failed: {len(BAD)}")
    sys.exit(bool(BAD))
