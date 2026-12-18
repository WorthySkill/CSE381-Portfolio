"""Usage:
  python main.py markers             write printable markers_0..2.png (print them 80 mm wide)
  python main.py calibrate boards/   chessboard photos from your phone (9x6 inner corners)
  python main.py live --source 0     webcam, or a video file: --source walk.mp4
  python main.py eval
  python main.py demo
"""
import argparse
from pathlib import Path

import cv2
import numpy as np

import scenes
from ar import DICT, Guide
from utils import caption, fit, read, row, save_gif, save_results


def evaluate():
    g = Guide(scenes.K, scenes.DIST)
    n = seen = 0
    rot, pos, rep = [], [], []
    for f, R, t in scenes.clip():
        p = g.poses(f)
        for i, (x, y) in scenes.PLACES.items():
            c = R @ [x, y, 0] + t
            uv = scenes.K @ c
            uv = uv[:2] / uv[2]
            if not (60 < uv[0] < scenes.W - 60 and 60 < uv[1] < scenes.H - 60):
                continue
            n += 1
            if i in p:
                seen += 1
                r, tv, q = p[i]
                dR = cv2.Rodrigues(r)[0].T @ R
                rot.append(np.degrees(np.arccos(np.clip((np.trace(dR) - 1) / 2, -1, 1))))
                pos.append(100 * np.linalg.norm(tv.ravel() - c) / np.linalg.norm(c))
                rep.append(np.linalg.norm(g.project(g.obj, r, tv) - q, axis=1).mean())
    real = read("real_markers.jpg")
    d = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_6X6_250)).detectMarkers(real)[1]
    save_results({"frames": 90, "markers_detected_pct": round(100 * seen / n, 1), "median_rotation_error_deg": round(float(np.median(rot)), 2),
                  "median_position_error_pct": round(float(np.median(pos)), 2), "mean_reprojection_error_px": round(float(np.mean(rep)), 3),
                  "real_photo_markers_found": f"{0 if d is None else len(d)}/6"})


def demo():
    g, fr = Guide(scenes.K, scenes.DIST), []
    for k, (f, _, _) in enumerate(scenes.clip()):
        v = g.draw(f)
        if k % 3 == 0:
            fr.append(caption(fit(cv2.medianBlur(v, 3), width=600), "Marker pose from solvePnP, info card anchored to each marker"))
    save_gif(fr[::2], ms=200, width=600)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["markers", "calibrate", "live", "eval", "demo"])
    ap.add_argument("folder", nargs="?")
    ap.add_argument("--source", default="0")
    a = ap.parse_args()
    if a.cmd == "markers":
        for i in range(3):
            cv2.imwrite(f"marker_{i}.png", cv2.copyMakeBorder(cv2.aruco.generateImageMarker(DICT, i, 800), 160, 160, 160, 160, cv2.BORDER_CONSTANT, value=255))
        print("wrote marker_0.png to marker_2.png: the black square must measure 80 mm")
    elif a.cmd == "calibrate":
        obj = np.zeros((54, 3), np.float32)
        obj[:, :2] = np.mgrid[0:9, 0:6].T.reshape(-1, 2)
        O, I = [], []
        for p in sorted(Path(a.folder).iterdir()):
            im = cv2.cvtColor(read(p), cv2.COLOR_BGR2GRAY)
            ok, c = cv2.findChessboardCorners(im, (9, 6))
            if ok:
                O.append(obj); I.append(cv2.cornerSubPix(im, c, (7, 7), (-1, -1), (3, 30, 0.01)))
        if len(O) < 5:
            raise SystemExit("Too few usable chessboard photos")
        rms, K, d, *_ = cv2.calibrateCamera(O, I, im.shape[::-1], None, None)
        np.savez("camera.npz", K=K, dist=d, size=im.shape[::-1])
        print(f"RMS {rms:.3f} px, wrote camera.npz")
    elif a.cmd == "live":
        cap = cv2.VideoCapture(int(a.source) if a.source.isdigit() else a.source)
        ok, f = cap.read()
        if not ok:
            raise SystemExit("Cannot open the camera or video")
        if Path("camera.npz").exists():
            c = np.load("camera.npz")
            s = f.shape[1] / c["size"][0]
            K = c["K"] * np.array([[s], [s], [1]])
            g = Guide(K, c["dist"])
        else:
            print("camera.npz missing: using a rough focal length, run calibrate for correct pose")
            g = Guide([[f.shape[1], 0, f.shape[1] / 2], [0, f.shape[1], f.shape[0] / 2], [0, 0, 1]], np.zeros(5))
        while ok:
            cv2.imshow("AR guide, q to quit", g.draw(f))
            if cv2.waitKey(1) == ord("q"):
                break
            ok, f = cap.read()
    else:
        evaluate() if a.cmd == "eval" else demo()
