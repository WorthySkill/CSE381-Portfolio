"""Usage:
  python fetch_data.py
  python main.py eval
  python main.py demo
"""
import argparse
import time

import cv2
import numpy as np

import flow
import segmentation as S
from utils import caption, fit, row, save_gif, save_results


def video(path="data/vtest.avi"):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise SystemExit("Run python fetch_data.py first")
    while True:
        ok, f = cap.read()
        if not ok:
            return
        yield f


def points(g, n=250):
    return cv2.goodFeaturesToTrack(g, n, 0.01, 8).reshape(-1, 2)


def synthetic_flow():
    """Known motion: warp a real frame and compare the tracked points with the truth."""
    a = cv2.cvtColor(next(video()), cv2.COLOR_BGR2GRAY)
    M = cv2.getRotationMatrix2D((384, 288), 1.5, 1.01) + np.array([[0, 0, 6.3], [0, 0, -4.2]])
    b = cv2.warpAffine(a, M, a.shape[::-1], borderMode=cv2.BORDER_REFLECT)
    p = points(a)
    t = np.c_[p, np.ones(len(p))] @ M.T
    ok = (t > 30).all(1) & (t[:, 0] < a.shape[1] - 30) & (t[:, 1] < a.shape[0] - 30) & (p > 30).all(1)
    out = {}
    for name, tr in (("from_scratch", flow.lucas_kanade), ("opencv", flow.opencv_lk)):
        q, g = tr(a, b, p[ok])
        e = np.linalg.norm(q - t[ok], axis=1)[g]
        out[name] = {"median_error_px": round(float(np.median(e)), 3), "within_1px_pct": round(100 * float((e < 1).mean()), 1)}
    return out


class Walkers:
    """MOG2 blobs: people moving in front of a fixed camera."""
    def __init__(self):
        self.bg = cv2.createBackgroundSubtractorMOG2(400, 30, True)

    def step(self, f):
        m = np.uint8(self.bg.apply(cv2.GaussianBlur(f, (5, 5), 0)) == 255) * 255
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 17)))
        box = [cv2.boundingRect(c) for c in cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0] if cv2.contourArea(c) > 350]
        return m, box


def evaluate():
    tab = {k: [] for k in S.METHODS}
    sec = dict.fromkeys(S.METHODS, 0.0)
    for img, gt in S.samples():
        for k, f in S.METHODS.items():
            t = time.perf_counter()
            m = f(img)
            sec[k] += time.perf_counter() - t
            tab[k].append(S.iou_dice(m.astype(bool), gt.astype(bool)))
    n = len(tab["Otsu"])
    w, c = Walkers(), []
    for i, f in enumerate(video()):
        b = w.step(f)[1]
        if i > 100:
            c.append(len(b))
    save_results({"optical_flow_known_motion": synthetic_flow(), "objects_segmented": n,
                  "segmentation": {k: {"mean_iou": round(float(np.mean([a for a, _ in v])), 3), "mean_dice": round(float(np.mean([b for _, b in v])), 3), "ms_per_object": round(1000 * sec[k] / n, 1)} for k, v in tab.items()},
                  "background_subtraction": {"frames": len(c), "mean_moving_blobs": round(float(np.mean(c)), 1)}})


def demo():
    fr, w, trail, old = [], Walkers(), None, None
    for i, f in enumerate(video()):
        g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
        m, box = w.step(f)
        if i % 40 == 0 or old is None:
            p, trail = points(g, 200), np.zeros_like(f)
        else:
            q, ok = flow.forward_backward(flow.lucas_kanade, old, g, p)
            for a, b in zip(p[ok], q[ok]):
                if np.linalg.norm(a - b) > 0.7:
                    cv2.line(trail, tuple(map(int, a)), tuple(map(int, b)), (60, 230, 255), 2, cv2.LINE_AA)
            p = q[ok]
        old = g
        if i >= 120 and i % 5 == 0:
            a, b = cv2.add(f, trail), f.copy()
            for x, y, ww, h in box:
                cv2.rectangle(b, (x, y), (x + ww, y + h), (80, 210, 80), 2)
            fr.append(row([caption(a, "Lucas-Kanade tracks, from scratch"), caption(b, f"MOG2 background subtraction: {len(box)} moving")], 360))
        if i > 230:
            break
    for k, (img, gt) in enumerate(S.samples()):
        if k not in (1, 6, 11, 15):
            continue
        t = []
        for n, fn in S.METHODS.items():
            m = fn(img)
            v = img.copy()
            v[m == 0] = v[m == 0] // 4
            t.append(caption(cv2.resize(v, (150, 180)), f"{n} {S.iou_dice(m.astype(bool), gt.astype(bool))[0]:.2f}", 24))
        fr += [np.vstack([np.hstack(t), np.full((150, 900, 3), 245, np.uint8)])[:354]] * 5
    save_gif(fr, ms=280, width=900)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["eval", "demo"])
    evaluate() if ap.parse_args().cmd == "eval" else demo()
