"""Usage:
  python fetch_data.py
  python main.py cifar        MLP versus CNN from scratch (about 10 minutes on a laptop CPU)
  python main.py flowers      MobileNetV2 transfer learning on 17 flower species
  python main.py demo
Web demo: python app.py
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch

import cifar
import net
from utils import caption, pad_to, read, row, save_gif, save_results


def update(key, value):
    p = Path("results.json")
    d = json.loads(p.read_text()) if p.exists() else {}
    d[key] = value
    save_results(d)


def flowers():
    root = Path("data/flowers")
    if not root.exists():
        raise SystemExit("Run python fetch_data.py first")
    names = sorted(p.name for p in root.iterdir() if p.is_dir() and not p.name.startswith("."))
    out = {s: ([], []) for s in ("train", "test")}
    rng = np.random.default_rng(0)
    for c, n in enumerate(names):
        fs = sorted((root / n).glob("*.jpg"))
        for k, i in enumerate(rng.permutation(len(fs))):
            s = "test" if k < len(fs) // 4 else "train"
            im = read(fs[i])[:, :, ::-1]
            h, w = im.shape[:2]
            a = min(h, w)
            out[s][0].append(cv2.resize(im[(h - a) // 2:(h + a) // 2, (w - a) // 2:(w + a) // 2], (224, 224), interpolation=cv2.INTER_AREA))
            out[s][1].append(c)
    return names, out


def train_cifar():
    Xa, ya = cifar.load("train")
    Xb, yb = cifar.load("test")
    res, models = {"train": len(ya), "test": len(yb)}, {}
    for name, make, ep, lr in (("mlp", cifar.mlp, 8, 1e-3), ("cnn", cifar.cnn, 8, 4e-3)):
        print(name, flush=True)
        m = cifar.fit(make(), Xa, ya, ep, lr)
        res[name + "_accuracy_pct"] = round(100 * float((cifar.prob(m, Xb).argmax(1) == yb).mean()), 1)
        res[name + "_parameters"] = sum(p.numel() for p in m.parameters())
        models[name] = m
    torch.save({k: v.half() if v.is_floating_point() else v for k, v in models["cnn"].state_dict().items()}, "cifar_cnn.pt")
    np.save("cifar_confusion.npy", net.confusion(yb, cifar.prob(models["cnn"], Xb).argmax(1), 10))
    update("cifar10", res)


def train_flowers():
    names, d = flowers()
    (Xa, ya), (Xb, yb) = d["train"], d["test"]
    m = net.backbone()
    F = np.r_[net.embed(m, Xa, 224, 32), net.embed(m, [np.ascontiguousarray(x[:, ::-1]) for x in Xa], 224, 32)]
    h = net.Head(n_out=len(names)).fit(F, np.r_[ya, ya])
    h.save("flowers.npz", names)
    p = h.prob(net.embed(m, Xb, 224, 32))
    yb = np.array(yb)
    top3 = (np.argsort(-p, 1)[:, :3] == yb[:, None]).any(1)
    update("flowers17", {"train": len(ya), "test": len(yb), "transfer_accuracy_pct": round(100 * float((p.argmax(1) == yb).mean()), 1), "top3_accuracy_pct": round(100 * float(top3.mean()), 1), "trained_parameters": 1281 * len(names)})


def demo():
    names, d = flowers()
    X, y = d["test"]
    h, _ = net.Head.load("flowers.npz")
    m = net.backbone()
    fr = []
    for c in (16, 2, 5, 9, 13, 15):
        i = y.index(c % len(names)) + 4
        k = int(h.prob(net.embed(m, [X[i]], 224))[0].argmax())
        heat, p = net.occlusion_map(m, h, X[i], k, 224, 56, 28)
        fr.append(row([caption(cv2.resize(X[i][:, :, ::-1], (420, 420)), f"Photo: {names[y[i]]}"), caption(cv2.resize(net.heat_overlay(X[i], heat), (420, 420)), f"MobileNetV2: {names[k]} {100 * p:.0f}%   (bright = evidence)")], 454))
    fr.append(caption(pad_to(net.draw_confusion(np.load("cifar_confusion.npy"), cifar.CLASSES, 56), 848, 420), "CIFAR-10 CNN from scratch, 10,000 test photos"))
    save_gif(fr, ms=1500, width=840)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["cifar", "flowers", "demo"])
    {"cifar": train_cifar, "flowers": train_flowers, "demo": demo}[ap.parse_args().cmd]()
