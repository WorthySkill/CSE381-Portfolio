"""CIFAR-10: a plain MLP against a small CNN, both trained from scratch."""
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn

CLASSES = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def load(split):
    cache = Path(f"data/cifar_{split}.npz")
    if cache.exists():
        d = np.load(cache)
        return d["x"], d["y"]
    root = Path("data/cifar") / split
    if not root.exists():
        raise SystemExit("Run python fetch_data.py first")
    X, y = [], []
    for c, n in enumerate(CLASSES):
        for p in sorted((root / n).iterdir()):
            X.append(cv2.imread(str(p))[:, :, ::-1]); y.append(c)
    X, y = np.stack(X), np.array(y)
    np.savez(cache, x=X, y=y)
    return X, y


def mlp():
    return nn.Sequential(nn.Flatten(), nn.Linear(3072, 512), nn.ReLU(), nn.Dropout(0.2), nn.Linear(512, 256), nn.ReLU(), nn.Linear(256, 10))


def cnn():
    def block(a, b):
        return [nn.Conv2d(a, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU()]
    return nn.Sequential(*block(3, 32), *block(32, 32), nn.MaxPool2d(2), *block(32, 64), *block(64, 64), nn.MaxPool2d(2), *block(64, 128), *block(128, 128), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.2), nn.Linear(128, 10))


def tensor(X):
    return (torch.from_numpy(X).permute(0, 3, 1, 2).float() / 255 - 0.47) / 0.25


def fit(model, X, y, epochs, lr=3e-3, seed=0):
    torch.manual_seed(seed)
    model = model.to(DEVICE)
    X, y = torch.from_numpy(X), torch.from_numpy(y).long()
    n = len(X) // 128
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.02)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=epochs * n)
    for e in range(epochs):
        model.train()
        tot = 0
        for idx in torch.randperm(len(X))[: n * 128].split(128):
            x = (X[idx].permute(0, 3, 1, 2).float() / 255 - 0.47) / 0.25
            if torch.rand(1) < 0.5:
                x = x.flip(3)
            dx, dy = (int(v) for v in torch.randint(-3, 4, (2,)))
            x = torch.roll(x, (dy, dx), (2, 3))
            loss = nn.functional.cross_entropy(model(x.to(DEVICE)), y[idx].to(DEVICE))
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            tot += loss.item()
        print(f"  epoch {e + 1}/{epochs}  loss {tot / n:.3f}", flush=True)
    return model.eval()


@torch.inference_mode()
def prob(model, X):
    return torch.cat([model(tensor(X[i:i + 500]).to(DEVICE)).softmax(1).cpu() for i in range(0, len(X), 500)]).numpy()
