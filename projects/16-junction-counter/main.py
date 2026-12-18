"""Usage:
  python main.py count sample.avi --line 0.45,0 0.45,1    count any fixed-camera clip
  python fetch_data.py ; python main.py train             retrain the vehicle classifier
  python main.py eval                                     counting on the sample clip
  python main.py demo
"""
import argparse
import json
from collections import Counter as Tally

import cv2
import numpy as np

import net
from classifier import CLASSES, SIZE, square, train
from counter import Counter, Detector
from utils import caption, fit, row, save_gif, save_results

LINE = ((0.45, 0.0), (0.45, 1.0))
# Rough ground scale for the sample clip, NOT a survey: fitted so that a typical car comes out 4.3 m long
# at both ends of the view. Replace with points measured on your own junction.
SAMPLE_GROUND = {"pixels": [[0, 22], [310, 64], [310, 100], [0, 152]], "metres": [[0, 0], [23.3, 0], [23.3, 7], [0, 7]]}


def ground(g=SAMPLE_GROUND):
    return cv2.getPerspectiveTransform(np.float32(g["pixels"]), np.float32(g["metres"]))


def run(path, line=LINE, H=None, every_frame=None):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise SystemExit(f"Cannot open {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    det, cnt, tally, events, t = Detector(), None, Tally(), [], 0
    m, (head, _) = net.backbone(), net.Head.load("head.npz")
    ok, f = cap.read()
    for _ in range(25):  # let the background model settle on the first frame
        det.step(f, 0.1)
    while ok:
        cnt = cnt or Counter(line, f.shape, fps, H)
        boxes, mask = det.step(f, 0.002)
        for tr in cnt.step(boxes):
            # Classify the three largest views of the vehicle and average.
            views = sorted((c for c in tr.views), key=lambda v: -v[0])[:3] if hasattr(tr, "views") else []
            b = tr.box
            ims = [v[1] for v in views] + [square(f[:, :, ::-1], *b)]
            tr.kind = CLASSES[int(head.prob(net.embed(m, ims, SIZE)).mean(0).argmax())]
            tally[tr.kind] += 1
            events.append({"time_s": round(t / fps, 2), "type": tr.kind, "speed_kmh": None if tr.speed is None else round(float(tr.speed))})
        for tr in cnt.tracks:
            if tr.miss == 0 and not tr.counted:
                tr.__dict__.setdefault("views", []).append((tr.box[2] * tr.box[3], square(f[:, :, ::-1], *tr.box)))
        if every_frame:
            every_frame(t, f, mask, cnt, tally)
        t += 1
        ok, f = cap.read()
    return tally, events


def view(f, cnt, tally, s=2):
    v = fit(f, width=f.shape[1] * s)
    cv2.line(v, tuple(int(c * s) for c in cnt.a), tuple(int(c * s) for c in cnt.b), (40, 60, 240), 2, cv2.LINE_AA)
    for tr in cnt.tracks:
        if tr.miss == 0:
            x, y, w, h = (int(c * s) for c in tr.box)
            cv2.rectangle(v, (x, y), (x + w, y + h), (80, 210, 80), 2)
            if tr.counted:
                t = tr.kind + (f" ~{tr.speed:.0f} km/h" if tr.speed else "")
                cv2.putText(v, t, (x + 4, max(16, y + 18)), 0, 0.55, (0, 0, 0), 4, cv2.LINE_AA)
                cv2.putText(v, t, (x + 4, max(16, y + 18)), 0, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return v


def evaluate():
    cm = np.load("confusion.npy")
    pr, rc, f1 = net.prf(cm)
    tally, ev = run("sample.avi", H=ground())
    truth = json.load(open("sample_truth.json"))
    save_results({"classifier_test_crops": int(cm.sum()), "classifier_accuracy_pct": round(100 * np.trace(cm) / cm.sum(), 1), "f1_by_type": {c: round(float(v), 3) for c, v in zip(CLASSES, f1)},
                  "sample_clip_counted": sum(tally.values()), "sample_clip_true_count": sum(truth.values()), "sample_clip_types": dict(tally), "sample_clip_true_types": truth, "events": ev})


def demo():
    fr = []

    def grab(t, f, mask, cnt, tally):
        if cnt.tracks and t % 4 == 0:
            txt = ", ".join(f"{k} {v}" for k, v in tally.items()) or "0"
            fr.append(row([caption(fit(mask, height=300), "MOG2 foreground"), caption(fit(view(f, cnt, tally), height=300), f"Count: {txt}")], 334))
    run("sample.avi", H=ground(), every_frame=grab)
    save_gif(fr[:70], ms=130, width=860)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["count", "train", "eval", "demo"])
    ap.add_argument("video", nargs="?", default="sample.avi")
    ap.add_argument("--line", nargs=2, default=["0.45,0", "0.45,1"], help="counting line, two points as fractions of the frame")
    a = ap.parse_args()
    if a.cmd == "count":
        tally, ev = run(a.video, [tuple(map(float, p.split(","))) for p in a.line], ground() if a.video == "sample.avi" else None)
        for e in ev:
            print(e)
        print(dict(tally))
    else:
        {"train": train, "eval": evaluate, "demo": demo}[a.cmd]()
