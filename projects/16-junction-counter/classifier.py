"""Vehicle type classifier trained on crops from VisDrone (camera looking down, like a junction camera)."""
from pathlib import Path

import cv2
import numpy as np

import net

CLASSES = ["car", "bus", "truck", "motorcycle"]
MAP = {4: 0, 5: 0, 9: 1, 6: 2, 10: 3}  # VisDrone ids; vans count as cars
SIZE = 96


def crops(split, per_class, seed=0):
    root = Path("data") / f"VisDrone2019-DET-{split}"
    if not root.exists():
        raise SystemExit("Run python fetch_data.py first")
    boxes = [[] for _ in CLASSES]
    for p in sorted((root / "annotations").glob("*.txt")):
        for line in p.read_text().splitlines():
            x, y, w, h, score, c, trunc, occ = map(int, line.strip().strip(",").split(",")[:8])
            if score and c in MAP and trunc == 0 and occ == 0 and min(w, h) >= 16 and max(w, h) >= 28:
                boxes[MAP[c]].append((p.stem, x, y, w, h))
    rng, byimg = np.random.default_rng(seed), {}
    for c, b in enumerate(boxes):
        for i in rng.permutation(len(b))[:per_class]:
            byimg.setdefault(b[i][0], []).append((c, *b[i][1:]))
    X, Y = [], []
    for stem, items in byimg.items():
        im = cv2.imread(str(root / "images" / (stem + ".jpg")))[:, :, ::-1]
        for c, x, y, w, h in items:
            X.append(square(im, x, y, w, h)); Y.append(c)
    return X, np.array(Y)


def square(img, x, y, w, h, pad=0.12):
    """Square crop around a box, so shapes are not stretched."""
    s = max(w, h) * (1 + 2 * pad) / 2
    cx, cy = x + w / 2, y + h / 2
    a, b, c, d = int(cy - s), int(cy + s), int(cx - s), int(cx + s)
    H, W = img.shape[:2]
    t = cv2.copyMakeBorder(img[max(0, a):min(H, b), max(0, c):min(W, d)], max(0, -a), max(0, b - H), max(0, -c), max(0, d - W), cv2.BORDER_REPLICATE)
    return cv2.resize(t, (SIZE, SIZE), interpolation=cv2.INTER_AREA if t.shape[0] > SIZE else cv2.INTER_LINEAR)


def train():
    m = net.backbone()
    Xa, ya = crops("test-dev", 1500)
    Xb, yb = crops("val", 400, 1)
    print(len(Xa), "training crops", np.bincount(ya), "|", len(Xb), "test crops", np.bincount(yb), flush=True)
    turn = [np.ascontiguousarray(x[:, ::-1]) for x in Xa]
    F = np.r_[net.embed(m, Xa, SIZE), net.embed(m, turn, SIZE)]
    h = net.Head(n_out=len(CLASSES)).fit(F, np.r_[ya, ya])
    h.save("head.npz", CLASSES)
    cm = net.confusion(yb, h.prob(net.embed(m, Xb, SIZE)).argmax(1), len(CLASSES))
    np.save("confusion.npy", cm)
    return cm
