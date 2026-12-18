"""Usage:
  python main.py eval      check every tool against OpenCV or ground truth
  python main.py demo      rebuild demo.gif
  python main.py lane clip.mp4
"""
import argparse

import cv2
import numpy as np

import filtering
import harris
import matching
from lane import LaneDetector
from utils import caption, fit, read, row, save_gif, save_results


def graf():
    fs = cv2.FileStorage("samples/H1to3p.xml", cv2.FILE_STORAGE_READ)
    return read("samples/graf1.png"), read("samples/graf3.png"), fs.getFirstTopLevelNode().mat()


def video(path):
    cap = cv2.VideoCapture(path)
    while True:
        ok, f = cap.read()
        if not ok:
            return
        yield f


def repeatability(pa, pb, H, shape, tol=3):
    """Share of corners in view A that appear at the right place in view B."""
    q = cv2.perspectiveTransform(np.float64(pa)[None], H)[0]
    inside = (q > 12).all(1) & (q[:, 0] < shape[1] - 12) & (q[:, 1] < shape[0] - 12)
    d = np.linalg.norm(q[inside][:, None] - pb[None], axis=2).min(1)
    return float((d < tol).mean())


def evaluate():
    a, b, H = graf()
    ga, gb = (cv2.cvtColor(i, cv2.COLOR_BGR2GRAY) for i in (a, b))
    mine, cv = filtering.smooth(ga, 2.0), cv2.GaussianBlur(ga.astype(np.float64), (13, 13), 2.0, borderType=cv2.BORDER_REFLECT_101)
    rot = cv2.getRotationMatrix2D((400, 320), 20, 0.9)
    gr, Hr = cv2.warpAffine(ga, rot, (800, 640)), np.vstack([rot, [0, 0, 1]])
    pa, pr = harris.corners(ga)[0], harris.corners(gr)[0]
    ocv = lambda g: cv2.goodFeaturesToTrack(g, 300, 0.002, 6, useHarrisDetector=True, k=0.05).reshape(-1, 2)
    P, Q, r = matching.candidates(ga, gb)
    det = LaneDetector()
    n = ok = 0
    for f in video("samples/lane.mp4"):
        res = det.step(f)["raw"]
        n += 1
        ok += res["left"] is not None and res["right"] is not None
    save_results({"gaussian_max_difference_from_opencv": float(f"{np.abs(mine - cv).max():.1e}"),
                  "harris_repeatability_after_20deg_rotation_pct": {"from_scratch": round(100 * repeatability(pa, pr, Hr, ga.shape), 1), "opencv": round(100 * repeatability(ocv(ga), ocv(gr), Hr, ga.shape), 1)},
                  "ratio_test_ablation": matching.ablation(P, Q, r, H), "lane_frames": n, "both_lanes_detected_pct": round(100 * ok / n, 1)})


def demo():
    a, b, H = graf()
    ga, gb = (cv2.cvtColor(i, cv2.COLOR_BGR2GRAY) for i in (a, b))
    bl = read("samples/building.jpg")
    pts, _ = harris.corners(cv2.cvtColor(bl, cv2.COLOR_BGR2GRAY), 250)
    v = bl.copy()
    for x, y in pts:
        cv2.circle(v, (int(x), int(y)), 4, (40, 60, 240), 2, cv2.LINE_AA)
    fr = [row([caption(bl, "Input"), caption(v, "Harris corners, from scratch")], 400)] * 3
    P, Q, r = matching.candidates(ga, gb)
    good = matching.correct(P, Q, H)
    rng = np.random.default_rng(0)
    for t in (1.0, 0.9, 0.8, 0.7, 0.6):
        pair = np.hstack([a, b])
        idx = np.where(r <= t)[0]
        for i in rng.permutation(idx)[:160]:
            cv2.line(pair, tuple(map(int, P[i])), (int(Q[i, 0]) + a.shape[1], int(Q[i, 1])), (80, 200, 80) if good[i] else (50, 50, 230), 1, cv2.LINE_AA)
        fr += [caption(fit(pair, width=1000), f"SIFT, ratio test {t}: {100 * good[idx].mean():.0f}% of matches right (green)")] * 2
    det = LaneDetector()
    for k, f in enumerate(video("samples/lane.mp4")):
        s = det.step(f)
        if k % 8 == 0 and k < 160:
            fr.append(row([caption(s["edges"], "Canny inside the ROI"), caption(det.draw(f, s), "Lane detector")], 320))
    save_gif(fr, ms=450, width=900)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["eval", "demo", "lane"])
    ap.add_argument("clip", nargs="?", default="samples/lane.mp4")
    a = ap.parse_args()
    if a.cmd == "lane":
        det = LaneDetector()
        for f in video(a.clip):
            cv2.imshow("lane, q to quit", det.draw(f, det.step(f)))
            if cv2.waitKey(25) == ord("q"):
                break
    else:
        evaluate() if a.cmd == "eval" else demo()
