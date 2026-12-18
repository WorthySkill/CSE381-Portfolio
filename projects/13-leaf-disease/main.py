"""Usage:
  python fetch_data.py              once, downloads the photos
  python main.py train              kNN baseline and transfer learning, writes head.npz and results.json
  python main.py predict leaf.jpg
  python main.py demo
Web demo: python app.py
"""
import argparse
from pathlib import Path

import cv2
import numpy as np

import classical
import net
from utils import caption, pad_to, read, row, save_gif, save_results


def load(split):
    root = Path("data") / split
    if not root.exists():
        raise SystemExit("Run python fetch_data.py first")
    classes = sorted(p.name for p in root.iterdir())
    X, y = [], []
    for c, name in enumerate(classes):
        for p in sorted((root / name).iterdir()):
            X.append(read(p)[:, :, ::-1].copy()); y.append(c)
    return X, np.array(y), classes


def field_like(img, rng):
    """Imitate a phone photo taken outdoors: colour cast, exposure change, slight blur and noise."""
    x = (img.astype(np.float32) / 255) ** rng.uniform(0.7, 1.5) * rng.uniform(0.8, 1.2, 3).astype(np.float32)
    x = cv2.GaussianBlur(x, (0, 0), rng.uniform(0.3, 1.2)) + rng.normal(0, 0.02, x.shape)
    return np.uint8(255 * np.clip(x, 0, 1))


def train():
    Xa, ya, classes = load("train")
    Xb, yb, _ = load("test")
    knn = classical.knn(np.stack(list(map(classical.describe, Xa))), ya, np.stack(list(map(classical.describe, Xb))))
    m = net.backbone()
    Fa = np.r_[net.embed(m, Xa, log=True), net.embed(m, [x[:, ::-1].copy() for x in Xa])]  # plus mirrored copies
    h = net.Head(n_out=len(classes)).fit(Fa, np.r_[ya, ya])
    p = h.prob(net.embed(m, Xb)).argmax(1)
    h.save("head.npz", classes)
    cm = net.confusion(yb, p, len(classes))
    np.save("confusion.npy", cm)
    f1 = net.prf(cm)[2]
    rng = np.random.default_rng(0)
    Xf = [field_like(x, rng) for x in Xb]
    kf = 100 * (classical.knn(np.stack(list(map(classical.describe, Xa))), ya, np.stack(list(map(classical.describe, Xf)))) == yb).mean()
    pf = 100 * (h.prob(net.embed(m, Xf)).argmax(1) == yb).mean()
    a, b = 100 * (knn == yb).mean(), 100 * (p == yb).mean()
    save_results({"classes": len(classes), "train_photos": len(ya), "test_photos": len(yb), "knn_baseline_accuracy_pct": round(a, 1), "transfer_learning_accuracy_pct": round(b, 1),
                  "gain_points": round(b - a, 1), "simulated_field_photos": {"knn_accuracy_pct": round(kf, 1), "transfer_learning_accuracy_pct": round(pf, 1)}, "macro_f1": round(float(f1.mean()), 3), "hardest_class": {classes[int(f1.argmin())]: round(float(f1.min()), 3)}})


def demo():
    h, classes = net.Head.load("head.npz")
    m = net.backbone()
    X, y, _ = load("test")
    fr = []
    for c in range(len(classes)):
        img = X[int(np.where(y == c)[0][3])]
        k = int(h.prob(net.embed(m, [img]))[0].argmax())
        heat, p = net.occlusion_map(m, h, img, k)
        ok = "right" if k == c else f"wrong, truth: {classes[c]}"
        fr.append(row([caption(cv2.resize(img[:, :, ::-1], (420, 420)), f"Leaf photo: {classes[c]}"), caption(cv2.resize(net.heat_overlay(img, heat), (420, 420)), f"{classes[k]} {100 * p:.0f}% ({ok})")], 454))
    fr.append(caption(pad_to(net.draw_confusion(np.load("confusion.npy"), classes, 42), 848, 420), "Confusion matrix on held-out photos"))
    save_gif(fr, ms=1300, width=840)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["train", "predict", "demo"])
    ap.add_argument("photo", nargs="?")
    a = ap.parse_args()
    if a.cmd == "predict":
        h, classes = net.Head.load("head.npz")
        p = h.prob(net.embed(net.backbone(), [read(a.photo)[:, :, ::-1].copy()]))[0]
        for i in np.argsort(-p)[:3]:
            print(f"{classes[i]:28s} {100 * p[i]:.1f} %")
    else:
        train() if a.cmd == "train" else demo()
