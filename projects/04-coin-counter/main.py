"""Usage:
  python main.py count photo.jpg      count coins in your own photo (card beside the coins)
  python main.py eval                 60 rendered scenes with known answers
  python main.py demo
"""
import argparse
from collections import Counter

import cv2
import numpy as np

from coins import COINS, count, draw
from scenes import render
from utils import caption, read, row, save_gif, save_results


def evaluate(n=60):
    rep = {}
    for colour in (False, True):
        rng = np.random.default_rng(1)
        right = total = exact = det = 0
        size = []
        for _ in range(n):
            img, truth = render(rng)
            try:
                r = count(img, colour)
            except ValueError:
                total += len(truth)
                continue
            got, want = Counter(c["name"] for c in r["coins"]), Counter(truth)
            right += sum((got & want).values())
            total += len(truth)
            det += len(r["coins"]) == len(truth)
            exact += got == want
            size += [abs(c["mm"] - COINS[c["name"]]["mm"]) for c in r["coins"]]
        rep["size_and_colour" if colour else "size_only"] = {
            "coins_classified_right_pct": round(100 * right / total, 1), "scenes_total_value_exact_pct": round(100 * exact / n, 1),
            "scenes_coin_count_right_pct": round(100 * det / n, 1), "mean_diameter_error_mm": round(float(np.mean(size)), 2)}
    from skimage import data
    real = cv2.cvtColor(data.coins(), cv2.COLOR_GRAY2BGR)
    g = cv2.medianBlur(cv2.resize(cv2.cvtColor(real, cv2.COLOR_BGR2GRAY), None, fx=2, fy=2), 7)
    c = cv2.HoughCircles(g, cv2.HOUGH_GRADIENT, 1.2, 70, param1=110, param2=38, minRadius=28, maxRadius=64)
    rep["real_photo_skimage_coins"] = {"found": 0 if c is None else int(np.asarray(c).reshape(-1, 3).shape[0]), "actual": 24}
    save_results(rep)


def demo():
    rng, fr = np.random.default_rng(7), []
    for _ in range(5):
        img, _ = render(rng, 11)
        r = count(img)
        t = cv2.resize(draw(r), (img.shape[1], img.shape[0]))
        fr.append(row([caption(cv2.resize(img, None, fx=0.4, fy=0.4), "Photo with reference card"), caption(cv2.resize(t, None, fx=0.4, fy=0.4), f"{len(r['coins'])} coins = {r['total']:.2f} EGP")], 400))
    save_gif(fr, ms=1500, width=900)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["count", "eval", "demo"])
    ap.add_argument("photo", nargs="?")
    a = ap.parse_args()
    if a.cmd == "count":
        if not a.photo:
            ap.error("count needs a photo")
        r = count(read(a.photo))
        for k, v in Counter(c["name"] for c in r["coins"]).items():
            print(f"{v} x {k}")
        print(f"Total: {r['total']:.2f} EGP")
        cv2.imwrite("counted.jpg", draw(r))
    else:
        evaluate() if a.cmd == "eval" else demo()
