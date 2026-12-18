"""Render overhead coin photos with a known answer, for testing before you shoot your own."""
import cv2
import numpy as np

from coins import CARD_MM, COINS

METAL = {"silver": (186, 190, 192), "gold": (70, 165, 205)}


def _disc(mm, finish, scale, rng):
    n = int(mm * scale)
    y, x = np.mgrid[0:n, 0:n].astype(np.float32)
    d = np.hypot(x - n / 2 + 0.5, y - n / 2 + 0.5) / (n / 2)
    rim, core = ("silver", "gold") if finish == "bimetal" else (finish, finish)
    img = np.where((d < 0.68)[..., None], np.float32(METAL[core]), np.float32(METAL[rim]))
    img *= (1 + 0.16 * (x - y) / n)[..., None]                       # slanted light
    relief = cv2.GaussianBlur(rng.normal(0, 1, (n, n)).astype(np.float32), (0, 0), n / 45)
    relief = relief / relief.std() * 9 * (d < 0.8)
    img += relief[..., None]
    img[(d > 0.88) & (d < 0.92)] *= 0.72
    img[d > 0.97] *= 0.6
    return np.clip(img, 0, 255), np.clip((1 - d) * n / 2, 0, 1)


def render(rng, n_coins=None, scale=7.0):
    W, Hh = 260, 190  # table size in mm
    w, h = int(W * scale), int(Hh * scale)
    base = np.float32(rng.choice([(70, 62, 58), (92, 120, 78), (60, 78, 112)]))
    grain = cv2.resize(rng.normal(0, 1, (h // 4, w // 4)).astype(np.float32), (w, h))
    img = base + grain[..., None] * 5
    cx, cy = 12 * scale, 12 * scale
    cv2.rectangle(img, (int(cx), int(cy)), (int(cx + CARD_MM[0] * scale), int(cy + CARD_MM[1] * scale)), (232, 226, 222), -1, cv2.LINE_AA)
    cv2.rectangle(img, (int(cx + 6 * scale), int(cy + 14 * scale)), (int(cx + 18 * scale), int(cy + 24 * scale)), (90, 180, 210), -1)
    taken = [(12 + CARD_MM[0] / 2, 12 + CARD_MM[1] / 2, 54)]
    truth, names = [], list(COINS)
    for _ in range(n_coins or int(rng.integers(4, 16))):
        name = names[rng.integers(len(names))]
        mm = COINS[name]["mm"]
        for _ in range(200):
            x, y = rng.uniform(22, W - 22), rng.uniform(22, Hh - 22)
            if all(np.hypot(x - a, y - b) > mm / 2 + r + 1.5 for a, b, r in taken):
                break
        else:
            continue
        taken.append((x, y, mm / 2))
        tex, al = _disc(mm, COINS[name]["finish"], scale, rng)
        n = tex.shape[0]
        x0, y0 = int(x * scale - n / 2), int(y * scale - n / 2)
        sh = cv2.GaussianBlur(np.pad(al, 20), (0, 0), 7)
        ys, xs = y0 - 14, x0 - 14
        img[ys:ys + n + 40, xs:xs + n + 40] *= (1 - 0.4 * sh[: img.shape[0] - ys, : img.shape[1] - xs])[..., None]
        al = al[..., None]
        img[y0:y0 + n, x0:x0 + n] = img[y0:y0 + n, x0:x0 + n] * (1 - al) + tex * al
        truth.append(name)
    q = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    M = cv2.getPerspectiveTransform(q, q + rng.uniform(-0.035, 0.035, (4, 2)).astype(np.float32) * w)
    img = cv2.warpPerspective(img, M, (w, h), borderMode=cv2.BORDER_REPLICATE)
    img = img * np.linspace(rng.uniform(0.75, 1), rng.uniform(0.85, 1.05), w, dtype=np.float32)[None, :, None]
    img = cv2.GaussianBlur(img, (0, 0), 0.9) + rng.normal(0, 4, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8), truth
