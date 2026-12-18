"""Usage:
  python main.py view photo.jpg --points 640,400 700,380   top view of your photo, with marked players
  python main.py click photo.jpg                           click players in a window, press q to finish
  python main.py eval
  python main.py demo
"""
import argparse

import cv2
import numpy as np

import court
from scenes import render
from utils import caption, fit, read, row, save_gif, save_results


def tactical(H, pts, scale=30, margin=1.5):
    t = court.draw_template(scale, margin)
    for i, p in enumerate(pts):
        x, y = court.to_court(H, p)
        c = (int((x + margin) * scale), int((y + margin) * scale))
        cv2.circle(t, c, 14, (50, 50, 210), -1, cv2.LINE_AA)
        cv2.putText(t, str(i + 1), (c[0] - 6, c[1] + 6), 0, 0.55, (255, 255, 255), 2, cv2.LINE_AA)
    return t


def evaluate(n=30):
    rng, err, pos, fail = np.random.default_rng(0), [], [], 0
    grid = np.stack(np.meshgrid(np.linspace(0, court.L, 8), np.linspace(0, court.W, 5)), -1).reshape(-1, 2)
    for _ in range(n):
        img, H0, feet = render(rng)
        H, *_ = court.register(img)
        if H is None:
            fail += 1
            continue
        a, b = (cv2.perspectiveTransform(grid[None].astype(float), h)[0] for h in (H0, H))
        vis = (a > 0).all(1) & (a[:, 0] < 1280) & (a[:, 1] < 720)
        e = np.linalg.norm(a - b, axis=1)[vis].mean()
        if e > 15:
            fail += 1
            continue
        err.append(e)
        pos += [np.linalg.norm(court.to_court(H, p) - np.array(m)) for m, p in feet]
    save_results({"rendered_views": n, "registered_pct": round(100 * (n - fail) / n, 1), "mean_reprojection_error_px": round(float(np.mean(err)), 2),
                  "mean_player_position_error_m": round(float(np.mean(pos)), 3)})


def demo():
    rng, fr = np.random.default_rng(11), []
    while len(fr) < 5:
        img, _, feet = render(rng)
        H, s, mask, _ = court.register(img)
        if H is None or s < 0.5:
            continue
        pts = [p for _, p in feet]
        left = np.vstack([caption(fit(img, width=560), "View from the stands"), caption(fit(court.overlay(img, H), width=560), "Template fitted to the detected lines")])
        right = np.vstack([caption(fit(court.top_view(img, H), width=560), "Warped top view"), caption(fit(tactical(H, pts), width=560), "Marked players on the tactical board")])
        fr.append(row([left, right], 700))
    save_gif(fr, ms=1800, width=960)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["view", "click", "eval", "demo"])
    ap.add_argument("photo", nargs="?")
    ap.add_argument("--points", nargs="*", default=[], help="x,y of feet or ball in the photo")
    a = ap.parse_args()
    if a.cmd in ("view", "click"):
        if not a.photo:
            ap.error("give a photo")
        img = fit(read(a.photo), width=1280)
        pts = [tuple(map(float, p.split(","))) for p in a.points]
        if a.cmd == "click":
            cv2.imshow("click players, q to finish", img)
            cv2.setMouseCallback("click players, q to finish", lambda e, x, y, *_: pts.append((x, y)) if e == cv2.EVENT_LBUTTONDOWN else None)
            while cv2.waitKey(30) != ord("q"):
                pass
        H, score, _, _ = court.register(img)
        if H is None:
            raise SystemExit("Court lines not found: keep both touchlines and two cross lines in view")
        print(f"fit score {score:.2f} (above 0.6 is usually right)")
        cv2.imwrite("top_view.jpg", court.top_view(img, H))
        cv2.imwrite("tactical.jpg", tactical(H, pts))
        cv2.imwrite("overlay.jpg", court.overlay(img, H))
    else:
        evaluate() if a.cmd == "eval" else demo()
