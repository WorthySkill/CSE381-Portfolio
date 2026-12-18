"""Usage:
  python fetch_data.py
  python main.py train           normal versus abnormal, patient-grouped split
  python main.py predict x.png
  python main.py demo

Student project. Not a medical device and not for diagnosis.
"""
import argparse
import csv

import cv2
import numpy as np

import net
from utils import caption, pad_to, read, row, save_gif, save_results

CLASSES = ["normal", "abnormal"]


def prep(g):
    """Crop the rim (hospital text, borders) and even out contrast."""
    g = cv2.resize(g, (320, 320), interpolation=cv2.INTER_AREA)[16:304, 16:304]
    return np.dstack([cv2.createCLAHE(2.0, (8, 8)).apply(g)] * 3)


def load(split):
    rows = [r for r in csv.DictReader(open("split.csv", encoding="utf-8")) if r["split"] == split]
    X = []
    for r in rows:
        g = cv2.imread("data/" + r["file"], 0)
        if g is None:
            raise SystemExit("Run python fetch_data.py first")
        X.append(prep(g))
    sub = np.array([r["label"] for r in rows])
    return X, (sub != "normal").astype(int), sub


def auc(y, s):
    p, n = s[y == 1], s[y == 0]
    return float((p[:, None] > n).mean())


def boot(y, s, f, n=1000):
    """95 % bootstrap interval: a small test set deserves honest error bars."""
    rng, v = np.random.default_rng(0), []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        v.append(f(y[i], s[i]))
    return [round(float(q), 3) for q in np.percentile(v, [2.5, 97.5])]


def train():
    Xa, ya, _ = load("train")
    Xb, yb, sub = load("test")
    m = net.backbone()
    F = np.r_[net.embed(m, Xa, 224, 32, True), net.embed(m, [np.ascontiguousarray(x[:, ::-1]) for x in Xa], 224, 32)]
    h = net.Head().fit(F, np.r_[ya, ya], epochs=40)
    h.save("head.npz", CLASSES)
    s = h.prob(net.embed(m, Xb, 224, 32))[:, 1]
    p = (s > 0.5).astype(int)
    cm = net.confusion(yb, p, 2)
    np.save("confusion.npy", cm)
    pr, rc, _ = net.prf(cm)
    # Shortcut probe: can the corner pixels alone, with no lungs, tell the classes apart?
    corner = lambda X: np.stack([np.r_[x[:40, :40, 0].ravel()[::7], x[:40, -40:, 0].ravel()[::7], x[-40:, :40, 0].ravel()[::7], x[-40:, -40:, 0].ravel()[::7]] for x in X]).astype(np.float32) / 255
    A, B = corner(Xa), corner(Xb)
    sh = net.Head(A.shape[1]).fit(A, ya, epochs=60).prob(B)[:, 1]
    save_results({"train": len(ya), "test": len(yb), "split": "by patient", "accuracy_pct": round(100 * float((p == yb).mean()), 1),
                  "always_abnormal_accuracy_pct": round(100 * float(max(yb.mean(), 1 - yb.mean())), 1), "auc": round(auc(yb, s), 3), "auc_95_ci": boot(yb, s, auc),
                  "abnormal_precision": round(float(pr[1]), 3), "abnormal_recall": round(float(rc[1]), 3), "specificity": round(float(rc[0]), 3),
                  "recall_by_finding": {k: round(float(p[sub == k].mean()), 3) for k in ("pneumonia", "covid")},
                  "auc_by_finding": {k: round(auc(yb[(sub == k) | (sub == "normal")], s[(sub == k) | (sub == "normal")]), 3) for k in ("pneumonia", "covid")},
                  "shortcut_probe_auc_image_corners_only": {k: round(auc(yb[(sub == k) | (sub == "normal")], sh[(sub == k) | (sub == "normal")]), 3) for k in ("pneumonia", "covid")}})


def demo():
    h, _ = net.Head.load("head.npz")
    m = net.backbone()
    X, y, sub = load("test")
    fr = []
    for k in ("normal", "pneumonia", "covid"):
        for i in np.where(sub == k)[0][[2, 9]]:
            p = h.prob(net.embed(m, [X[i]], 224))[0]
            c = int(p.argmax())
            heat, v = net.occlusion_map(m, h, X[i], c, 224, 56, 28)
            fr.append(row([caption(cv2.resize(X[i], (420, 420)), f"X-ray, label: {k}"), caption(cv2.resize(net.heat_overlay(X[i], heat), (420, 420)), f"Model: {CLASSES[c]} {100 * v:.0f}%   (bright = evidence)")], 454))
    fr.append(caption(pad_to(net.draw_confusion(np.load("confusion.npy"), CLASSES, 120), 848, 420), "Confusion matrix, unseen patients"))
    save_gif(fr, ms=1400, width=840)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["train", "predict", "demo"])
    ap.add_argument("image", nargs="?")
    a = ap.parse_args()
    if a.cmd == "predict":
        h, c = net.Head.load("head.npz")
        p = h.prob(net.embed(net.backbone(), [prep(cv2.cvtColor(read(a.image), cv2.COLOR_BGR2GRAY))], 224))[0]
        print({k: round(float(v), 3) for k, v in zip(c, p)}, "(not for diagnosis)")
    else:
        train() if a.cmd == "train" else demo()
