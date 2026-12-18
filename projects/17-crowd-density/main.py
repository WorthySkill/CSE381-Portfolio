"""Usage:
  python main.py image photo.jpg        heat map and zones for one photo
  python main.py video clip.mp4         count over time, with an alarm on fast growth
  python fetch_data.py ; python main.py train
  python main.py demo
"""
import argparse

import cv2
import numpy as np

import density as D
from utils import caption, fit, read, row, save_gif, save_results

# People per zone (the frame is cut into 6 x 4 zones). These are placeholders: real limits need the
# zone's floor area in square metres and the site's own safety plan.
ZONES, CAUTION, CROWDED = (6, 4), 8, 16


def zones(d):
    return cv2.resize(d, ZONES, interpolation=cv2.INTER_AREA) * (d.size / (ZONES[0] * ZONES[1]))


def overlay(img, d, people=None):
    v = fit(img, width=960)
    h, w = v.shape[:2]
    heat = cv2.resize(d, (w, h), interpolation=cv2.INTER_CUBIC)
    heat = np.clip(cv2.GaussianBlur(heat, (0, 0), 9) / 0.12, 0, 1)
    a = (0.65 * np.sqrt(heat))[..., None]
    v = np.uint8(v * (1 - a) + cv2.applyColorMap(np.uint8(255 * heat), cv2.COLORMAP_TURBO) * a)
    z = zones(d)
    for j in range(ZONES[1]):
        for i in range(ZONES[0]):
            x0, y0, x1, y1 = i * w // ZONES[0], j * h // ZONES[1], (i + 1) * w // ZONES[0], (j + 1) * h // ZONES[1]
            c, t = ((50, 50, 230), "overcrowded") if z[j, i] >= CROWDED else ((0, 170, 255), "caution") if z[j, i] >= CAUTION else (None, "")
            if c:
                cv2.rectangle(v, (x0 + 3, y0 + 3), (x1 - 3, y1 - 3), c, 3)
                cv2.putText(v, t, (x0 + 10, y0 + 24), 0, 0.6, (0, 0, 0), 4, cv2.LINE_AA)
                cv2.putText(v, t, (x0 + 10, y0 + 24), 0, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    return v


class RateAlarm:
    """Flags how fast the count grows: people per minute, from a straight-line fit over a window."""
    def __init__(self, fps, window_s=10, limit_per_min=40):
        self.n, self.fps, self.limit, self.c = int(window_s * fps), fps, limit_per_min, []

    def step(self, count):
        self.c.append(count)
        y = np.array(self.c[-self.n:])
        if len(y) < self.n:
            return 0.0, False
        rate = np.polyfit(np.arange(len(y)) / self.fps / 60, y, 1)[0]
        return float(rate), rate > self.limit


def evaluate(line):
    est, T, P, B, zt, zp = D.Estimator(), [], [], [], [], []
    for p in D.items("val"):
        im = cv2.imread(str(p))
        d, t = est(im), D.target(p, im.shape)
        T.append(t.sum()); P.append(d.sum()); B.append(max(0, np.polyval(line, D.edge_map(D.prepare(im)).mean())))
        zt.append(zones(t).ravel()); zp.append(zones(d).ravel())
    T, P, B = map(np.array, (T, P, B))
    zt, zp = np.concatenate(zt), np.concatenate(zp)
    lim = lambda z: (z >= CROWDED)
    tp = (lim(zt) & lim(zp)).sum()
    save_results({"test_images": len(T), "mean_people_per_image": round(float(T.mean()), 1), "density_cnn_mae": round(float(np.abs(T - P).mean()), 2), "edge_baseline_mae": round(float(np.abs(T - B).mean()), 2),
                  "always_mean_mae": round(float(np.abs(T - T.mean()).mean()), 2), "density_cnn_correlation": round(float(np.corrcoef(T, P)[0, 1]), 3), "edge_baseline_correlation": round(float(np.corrcoef(T, B)[0, 1]), 3),
                  "crowded_zone_precision": round(float(tp / max(1, lim(zp).sum())), 3), "crowded_zone_recall": round(float(tp / max(1, lim(zt).sum())), 3)})


def demo():
    est, fr, best = D.Estimator(), [], []
    for p in D.items("val"):
        n = sum(l.split(",")[5] in "12" and l.split(",")[4] == "1" for l in (p.parent.parent / "annotations" / (p.stem + ".txt")).read_text().splitlines())
        best.append((n, p))
    best.sort(key=lambda t: -t[0])
    for n, p in best[4:200:33]:
        im = read(p)
        d = est(im)
        a, b = caption(cv2.resize(im, (560, 318)), f"Counted by hand: {n}"), caption(cv2.resize(overlay(im, d), (560, 318)), f"Estimated: {d.sum():.0f}")
        fr.append(np.vstack([a, b]))
    save_gif(fr, ms=1800, width=560)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["image", "video", "train", "demo"])
    ap.add_argument("path", nargs="?")
    a = ap.parse_args()
    if a.cmd == "image":
        im = read(a.path)
        d = D.Estimator()(im)
        cv2.imwrite("crowd.jpg", overlay(im, d))
        print(f"about {d.sum():.0f} people, busiest zone {zones(d).max():.0f}; wrote crowd.jpg")
    elif a.cmd == "video":
        cap, est = cv2.VideoCapture(a.path), D.Estimator()
        fps = cap.get(cv2.CAP_PROP_FPS) or 25
        step = max(1, round(fps / 2))
        alarm, k = RateAlarm(fps / step), 0
        while True:
            ok, f = cap.read()
            if not ok:
                break
            if k % step == 0:
                n = float(est(f).sum())
                rate, bad = alarm.step(n)
                print(f"{k / fps:6.1f} s  {n:6.1f} people  {rate:+7.1f} per minute{'  ALARM: filling fast' if bad else ''}")
            k += 1
    elif a.cmd == "train":
        evaluate(D.train())
    else:
        demo()
