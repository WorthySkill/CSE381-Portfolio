"""A wall with three printed markers, filmed by a moving camera whose true pose is known."""
import cv2
import numpy as np

from ar import DICT

W, H = 1280, 720
K = np.array([[1050.0, 0, W / 2], [0, 1050.0, H / 2], [0, 0, 1]])
DIST = np.zeros(5)
PLACES = {0: (-330.0, -60.0), 1: (0.0, -90.0), 2: (330.0, -60.0)}  # marker centres on the wall, mm
MARK = 80


def wall(px=2):
    w, h = int(1400 * px), int(900 * px)
    rng = np.random.default_rng(2)
    img = np.full((h, w, 3), (196, 208, 214), np.float32)
    img += cv2.GaussianBlur(rng.normal(0, 30, (h, w)).astype(np.float32), (0, 0), 3)[..., None]
    cv2.rectangle(img, (0, int(h * 0.86)), (w, h), (70, 92, 120), -1)
    for i, (x, y) in PLACES.items():
        cx, cy = int((x + 700) * px), int((450 - y) * px)
        s = MARK * px
        cv2.rectangle(img, (cx - int(0.72 * s), cy - int(0.72 * s)), (cx + int(0.72 * s), cy + int(0.72 * s)), (250, 250, 250), -1)
        m = cv2.aruco.generateImageMarker(DICT, i, s)
        img[cy - s // 2:cy + s // 2, cx - s // 2:cx + s // 2] = m[..., None]
    return np.clip(img, 0, 255).astype(np.uint8), px


def clip(n=90, seed=0):
    """Yield frame, world-to-camera R, t for a slow walk along the wall."""
    tex, px = wall()
    rng = np.random.default_rng(seed)
    A = np.linalg.inv(np.array([[px, 0, 700 * px], [0, -px, 450 * px], [0, 0, 1.0]]))  # texture pixel -> wall mm
    for k in range(n):
        u = 2 * np.pi * k / n
        C = np.array([420 * np.sin(u), 60 + 70 * np.sin(2 * u), 880 + 170 * np.cos(u)])
        z = np.array([150 * np.sin(u), 20.0, 0]) - C
        z /= np.linalg.norm(z)
        x = np.cross(z, [0, 1.0, 0]); x /= np.linalg.norm(x)
        R = np.stack([x, np.cross(z, x), z])
        t = -R @ C
        M = K @ np.c_[R[:, :2], t] @ A
        f = cv2.warpPerspective(tex, M, (W, H), flags=cv2.INTER_AREA, borderValue=(60, 60, 60)).astype(np.float32)
        f = cv2.GaussianBlur(f, (0, 0), 0.8) * (0.92 + 0.06 * np.sin(u)) + rng.normal(0, 4, f.shape)
        yield np.clip(f, 0, 255).astype(np.uint8), R, t
