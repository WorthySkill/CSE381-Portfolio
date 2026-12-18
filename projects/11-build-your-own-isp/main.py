"""Usage:
  python main.py eval                demosaic quality against known images, and match to the camera's own JPEG
  python main.py raw photo.dng       develop your own RAW file (needs: pip install rawpy)
  python main.py demo
Interactive version: python app.py
"""
import argparse

import cv2
import numpy as np

import isp
from utils import caption, fit, row, save_gif, save_results


def sample():
    d = np.load("samples/station_raw.npz")
    cam = cv2.imread("samples/station_camera.jpg")[:, :, ::-1]
    return d["raw"], dict(black=float(d["black"]), white=float(d["white"]), gains=d["wb"], matrix=isp.colour_matrix(d["cam2xyz"])), cam


def open_raw(path):
    import rawpy
    r = rawpy.imread(path)
    raw = r.raw_image_visible.astype(np.float32)
    p = r.raw_pattern
    y, x = np.argwhere(p == 0)[0]  # shift so that the pattern starts at red
    raw = raw[y:, x:]
    raw = raw[: raw.shape[0] // 2 * 2, : raw.shape[1] // 2 * 2]
    wb = np.array(r.camera_whitebalance[:3]) / r.camera_whitebalance[1]
    return raw, dict(black=float(np.mean(r.black_level_per_channel)), white=float(r.white_level), gains=wb, matrix=isp.colour_matrix(r.rgb_xyz_matrix[:3]))


def evaluate():
    from skimage import data
    res = {}
    for name in ("coffee", "astronaut", "chelsea"):
        # Halving the picture removes the original camera's own demosaic softness.
        im = cv2.resize(getattr(data, name)(), None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA).astype(np.float32) / 255
        im = im[: im.shape[0] // 2 * 2, : im.shape[1] // 2 * 2]
        m = isp.mosaic(im)
        c = slice(4, -4)
        res[name] = {"bilinear_psnr_db": round(isp.psnr(isp.demosaic_bilinear(m)[c, c], im[c, c]), 2), "edge_aware_psnr_db": round(isp.psnr(isp.demosaic_edge(m)[c, c], im[c, c]), 2)}
    raw, kw, cam = sample()
    best = None
    for e in (0.7, 1, 1.4, 2, 2.8):
        out = isp.run(raw, exposure=e, **kw)[-1]
        d = np.linalg.norm(cv2.cvtColor(cv2.GaussianBlur(out, (0, 0), 4).astype(np.float32) / 255, cv2.COLOR_RGB2LAB) - cv2.cvtColor(cv2.GaussianBlur(cam, (0, 0), 4).astype(np.float32) / 255, cv2.COLOR_RGB2LAB), axis=2).mean()
        if best is None or d < best[0]:
            best = (float(d), e)
    res["match_to_camera_jpeg"] = {"mean_delta_e": round(best[0], 1), "exposure": best[1]}
    save_results(res)


def demo():
    raw, kw, cam = sample()
    st = isp.run(raw, exposure=2.8, **kw)
    fr = []
    for name, im in zip(isp.STAGES, st):
        zoom = im[392:512, 620:780]
        fr.append(row([caption(fit(im[:, :, ::-1], height=420), name), caption(cv2.resize(zoom[:, :, ::-1], (560, 420), interpolation=cv2.INTER_NEAREST), "Zoom")], 454))
    fr.append(row([caption(fit(st[-1][:, :, ::-1], height=420), "This pipeline"), caption(fit(cam[:, :, ::-1], height=420), "The camera's own JPEG")], 454))
    save_gif(fr, ms=1300, width=960)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["eval", "raw", "demo"])
    ap.add_argument("path", nargs="?")
    a = ap.parse_args()
    if a.cmd == "raw":
        raw, kw = open_raw(a.path)
        cv2.imwrite("developed.jpg", isp.run(raw, exposure=1.4, **kw)[-1][:, :, ::-1])
        print("wrote developed.jpg")
    else:
        evaluate() if a.cmd == "eval" else demo()
