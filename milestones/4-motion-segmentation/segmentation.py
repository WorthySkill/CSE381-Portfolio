"""Six ways to cut an object out, scored with IoU and Dice. Each gets the same hint: a loose box."""
import json
from pathlib import Path

import cv2
import numpy as np


def samples(split="val"):
    """Photo, object mask and box for every balloon large enough to judge."""
    root = Path("data/balloon") / split
    if not root.exists():
        raise SystemExit("Run python fetch_data.py first")
    for a in json.loads((root / "via_region_data.json").read_text()).values():
        img = cv2.imread(str(root / a["filename"]))
        reg = a["regions"]
        polys = [np.stack([r["shape_attributes"]["all_points_x"], r["shape_attributes"]["all_points_y"]], 1) for r in (reg.values() if isinstance(reg, dict) else reg)]
        s = 640 / max(img.shape[:2])
        img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        for p in polys:
            m = np.zeros(img.shape[:2], np.uint8)
            cv2.fillPoly(m, [np.int32(p * s)], 1)
            x, y, w, h = cv2.boundingRect(np.int32(p * s))
            if min(w, h) < 40:
                continue
            k = int(0.15 * max(w, h))  # loose box: 15 % margin
            X0, Y0, X1, Y1 = max(0, x - k), max(0, y - k), min(img.shape[1], x + w + k), min(img.shape[0], y + h + k)
            yield img[Y0:Y1, X0:X1], m[Y0:Y1, X0:X1]


def centre_blob(m):
    """Keep the component nearest the box centre, holes filled."""
    m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, st, cen = cv2.connectedComponentsWithStats(m)
    if n < 2:
        return m
    h, w = m.shape
    val = [st[i, 4] * np.exp(-3 * np.hypot((cen[i][0] - w / 2) / w, (cen[i][1] - h / 2) / h)) for i in range(1, n)]
    out = (lab == 1 + int(np.argmax(val))).astype(np.uint8)
    cs = cv2.findContours(out, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
    cv2.drawContours(out, cs, -1, 1, -1)
    return out


def middle(m):
    """Choose the polarity whose foreground covers the middle of the box."""
    h, w = m.shape
    c = m[h // 3: 2 * h // 3, w // 3: 2 * w // 3].mean()
    return m if c >= 0.5 else 1 - m


def otsu(img):
    g = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    return centre_blob(middle(cv2.threshold(g, 0, 1, cv2.THRESH_OTSU)[1]))


def colour_distance(img):
    """Otsu on the Lab distance to the colour in the middle of the box."""
    lab = cv2.cvtColor(cv2.GaussianBlur(img, (5, 5), 0), cv2.COLOR_BGR2LAB).astype(np.float32)
    h, w = lab.shape[:2]
    ref = np.median(lab[int(0.4 * h):int(0.6 * h) + 1, int(0.4 * w):int(0.6 * w) + 1].reshape(-1, 3), 0)
    d = np.linalg.norm((lab - ref) * (0.5, 1, 1), axis=2)
    return centre_blob(1 - cv2.threshold(np.clip(d, 0, 255).astype(np.uint8), 0, 1, cv2.THRESH_OTSU)[1])


def kmeans(img, k=4):
    lab = cv2.cvtColor(cv2.GaussianBlur(img, (5, 5), 0), cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32)
    cv2.setRNGSeed(0)
    _, l, _ = cv2.kmeans(lab, k, None, (3, 30, 0.5), 3, cv2.KMEANS_PP_CENTERS)
    l = l.reshape(img.shape[:2])
    h, w = l.shape
    inner = np.zeros((h, w), bool); inner[h // 4: 3 * h // 4, w // 4: 3 * w // 4] = True
    rim = np.ones((h, w), bool); rim[h // 12: -h // 12, w // 12: -w // 12] = False
    m = sum(((l == i) & True).astype(np.uint8) for i in range(k) if (l[inner] == i).mean() > (l[rim] == i).mean())
    return centre_blob(np.uint8(m)) if not np.isscalar(m) else np.ones((h, w), np.uint8)


def watershed(img):
    h, w = img.shape[:2]
    mk = np.zeros((h, w), np.int32)
    mk[:2] = mk[-2:] = 1; mk[:, :2] = mk[:, -2:] = 1
    cv2.ellipse(mk, (w // 2, h // 2), (max(2, w // 6), max(2, h // 6)), 0, 0, 360, 2, -1)
    cv2.watershed(cv2.GaussianBlur(img, (7, 7), 0), mk)
    return (mk == 2).astype(np.uint8)


def grabcut(img):
    m = np.zeros(img.shape[:2], np.uint8)
    h, w = m.shape
    k = max(2, int(0.08 * min(h, w)))
    cv2.setRNGSeed(0)
    cv2.grabCut(img, m, (k, k, w - 2 * k, h - 2 * k), np.zeros((1, 65)), np.zeros((1, 65)), 5, cv2.GC_INIT_WITH_RECT)
    return centre_blob(((m == 1) | (m == 3)).astype(np.uint8))


def ellipse(img):
    """Do-nothing baseline: the ellipse that fits the box. Any method must beat this."""
    h, w = img.shape[:2]
    m = np.zeros((h, w), np.uint8)
    cv2.ellipse(m, (w // 2, h // 2), (int(w / 2 / 1.3), int(h / 2 / 1.3)), 0, 0, 360, 1, -1)
    return m


METHODS = {"ellipse baseline": ellipse, "Otsu": otsu, "colour distance": colour_distance, "k-means": kmeans, "watershed": watershed, "GrabCut": grabcut}


def iou_dice(a, b):
    i, s = float((a & b).sum()), float(a.sum() + b.sum())
    return i / max(s - i, 1), 2 * i / max(s, 1)
