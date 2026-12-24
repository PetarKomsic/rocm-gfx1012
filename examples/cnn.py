"""Small CNN on CIFAR-10: a starting point for your own network.

./run.sh python examples/cnn.py [epochs]
The first run downloads CIFAR-10 (170 MB) to .cache/cifar.
"""
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

EPOCHS = int(sys.argv[1]) if len(sys.argv) > 1 else 8
BATCH = 256
CACHE = Path(__file__).resolve().parents[1] / ".cache"
dev = torch.device("cuda")  # PyTorch calls ROCm "cuda"
torch.manual_seed(0)


def load(train):
    d = torchvision.datasets.CIFAR10(CACHE / "cifar", train=train, download=True)
    x = torch.from_numpy(d.data).permute(0, 3, 1, 2).float().div(255)
    x = (x - 0.45) / 0.25
    return x.to(dev), torch.tensor(d.targets, device=dev)  # the whole set fits into VRAM


def block(cin, cout):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(),
        nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(),
        nn.MaxPool2d(2))


net = nn.Sequential(block(3, 64), block(64, 128), block(128, 256),
                      nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.2), nn.Linear(256, 10)).to(dev)


def accuracy(x, y):
    net.eval()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        ok = sum((net(a).argmax(1) == b).sum().item() for a, b in zip(x.split(1000), y.split(1000)))
    return ok / len(y)


x, y = load(True)
xt, yt = load(False)
steps = len(x) // BATCH
opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=0.05)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-2, total_steps=EPOCHS * steps)
scaler = torch.amp.GradScaler("cuda")  # needed with fp16; bf16 is slow on this card

for e in range(EPOCHS):
    net.train()
    t, total = time.time(), 0.0
    for idx in torch.randperm(len(x), device=dev)[:steps * BATCH].split(BATCH):
        a = x[idx]
        flip = torch.rand(len(a), 1, 1, 1, device=dev) < 0.5  # each image on its own, left-right
        a = torch.where(flip, a.flip(3), a)
        with torch.autocast("cuda", dtype=torch.float16):
            out = net(a)
        loss = F.cross_entropy(out.float(), y[idx])
        opt.zero_grad()
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        sched.step()
        total += loss.detach()
    total = total.item() / steps
    s = time.time() - t
    print(f"epoch {e + 1}/{EPOCHS}  loss {total:.3f}  test {accuracy(xt, yt):.1%}  {steps * BATCH / s:.0f} images/s", flush=True)
    torch.save(net.state_dict(), CACHE / "cnn.pt")  # after each epoch, so an interruption does not lose everything

print(f"peak VRAM: {torch.cuda.max_memory_allocated() / 1e9:.2f} GB, weights in .cache/cnn.pt")
