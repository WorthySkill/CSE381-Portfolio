"""Fill sheets like volunteers do and photograph them badly, with the truth kept."""
import cv2
import numpy as np

import sheet


def _scribble(img, x, y, rng, strength=1.0):
    r = sheet.R * rng.uniform(0.82, 1.02) * (1 if strength > 0.8 else 0.6)
    c = (x + rng.normal(0, 1.3), y + rng.normal(0, 1.3))
    lay = img.copy()
    cv2.ellipse(lay, (c, (2 * r, 2 * r * rng.uniform(0.85, 1)), rng.uniform(0, 180)), tuple(rng.uniform(25, 75, 3)), -1, cv2.LINE_AA)
    a = rng.uniform(0.8, 0.97) if strength > 0.8 else strength
    return cv2.addWeighted(lay, a, img, 1 - a, 0)


def filled(rng, key, ability):
    img = cv2.cvtColor(sheet.template(), cv2.COLOR_GRAY2BGR)
    sid = "".join(str(v) for v in rng.integers(0, 10, sheet.ID_DIGITS))
    for d, v in enumerate(sid):
        img = _scribble(img, *sheet.id_xy(d, int(v)), rng)
    truth, odd = [], []
    for q, k in enumerate(key):
        a = k if rng.random() < ability - 0.35 * q / len(key) else int(rng.integers(len(sheet.OPTIONS)))
        u = rng.random()
        if u < 0.02:
            truth.append(-1)
            continue
        img = _scribble(img, *sheet.question_xy(q, a), rng)
        if u < 0.05:  # second full mark
            img = _scribble(img, *sheet.question_xy(q, (a + 1 + int(rng.integers(3))) % 4), rng)
            odd.append(q + 1)
        truth.append(a)
    return img, {"id": sid, "answers": truth, "odd": odd}


def photograph(img, rng):
    h, w = img.shape[:2]
    W, H = 1500, 2000
    desk = np.full((H, W, 3), rng.uniform(60, 130, 3), np.float32)
    q = np.float32([[140, 130], [W - 140, 130], [W - 140, H - 130], [140, H - 130]]) + rng.uniform(-100, 100, (4, 2)).astype(np.float32)
    M = cv2.getPerspectiveTransform(np.float32([[0, 0], [w, 0], [w, h], [0, h]]), q)
    out = cv2.warpPerspective(img.astype(np.float32), M, (W, H), dst=desk, borderMode=cv2.BORDER_TRANSPARENT, flags=cv2.INTER_AREA)
    light = cv2.resize(rng.uniform(0.55, 1.05, (3, 3)).astype(np.float32), (W, H), interpolation=cv2.INTER_CUBIC)
    sh = np.ones((H, W), np.float32)  # hard shadow of a hand or phone
    x0, y0 = rng.uniform(0, W), rng.uniform(0, H)
    cv2.fillPoly(sh, [np.int32([[x0, y0], [x0 + 700, y0 + 200], [x0 + 500, y0 + 900], [x0 - 200, y0 + 700]])], 0.6)
    out = out * (light * cv2.GaussianBlur(sh, (0, 0), 12))[..., None]
    return np.clip(cv2.GaussianBlur(out, (0, 0), rng.uniform(0.6, 1.3)) + rng.normal(0, 6, out.shape), 0, 255).astype(np.uint8)
