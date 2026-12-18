"""Render a court as seen from the stands, with known camera pose and player positions."""
import cv2
import numpy as np

from court import L, W, draw_template


def render(rng, w=1280, h=720, players=8):
    f = rng.uniform(0.75, 1.0) * w
    C = np.array([L / 2 + rng.uniform(-5, 5), W + rng.uniform(9, 15), rng.uniform(6, 10)])
    target = np.array([L / 2 + rng.uniform(-2, 2), W / 2 + rng.uniform(-1, 1), 0])
    z = (target - C) / np.linalg.norm(target - C)
    x = np.cross(z, [0, 0, 1.0]); x /= np.linalg.norm(x)
    x = -x if x[0] < 0 else x
    y = np.cross(z, x)
    y = -y if y[2] > 0 else y
    R = np.stack([x, y, z])
    K = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]])
    P = K @ np.c_[R, -R @ C]
    H = P[:, [0, 1, 3]]
    H /= H[2, 2]
    s, m = 40, 1.5
    tex = draw_template(s, m).astype(np.float32)
    grain = cv2.resize(rng.normal(0, 1, (tex.shape[0], 40)).astype(np.float32), tex.shape[1::-1])
    tex += grain[..., None] * 5
    S = np.linalg.inv(np.array([[s, 0, m * s], [0, s, m * s], [0, 0, 1.0]]))
    img = np.full((h, w, 3), (70, 62, 60), np.float32)
    cv2.warpPerspective(tex, H @ S, (w, h), dst=img, borderMode=cv2.BORDER_TRANSPARENT, flags=cv2.INTER_AREA)
    feet = []
    proj = lambda p: (P @ np.r_[p, 1])[:2] / (P @ np.r_[p, 1])[2]
    for i, (px, py) in enumerate(sorted(zip(rng.uniform(1, L - 1, players), rng.uniform(1, W - 1, players)), key=lambda t: t[1])):
        a, b = proj((px, py, 0)), proj((px, py, 1.9))
        r = np.linalg.norm(a - b)
        col = (60, 50, 200) if i % 2 else (190, 110, 40)
        cv2.ellipse(img, (tuple((a + b) / 2 + [0, r * 0.08]), (r * 0.3, r * 0.85), 0), col, -1, cv2.LINE_AA)
        cv2.circle(img, tuple(int(v) for v in b + [0, r * 0.07]), max(2, int(r * 0.09)), (120, 150, 200), -1, cv2.LINE_AA)
        feet.append(((px, py), a))
    img *= np.linspace(rng.uniform(0.75, 1.0), 1.0, w, dtype=np.float32)[None, :, None]
    img = cv2.GaussianBlur(img, (0, 0), 0.8) + rng.normal(0, 4, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8), H, feet
