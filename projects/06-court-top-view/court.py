"""Court line detection and registration to the FIBA template."""
import itertools

import cv2
import numpy as np

L, W = 28.0, 15.0  # FIBA court, metres


def template_segments():
    """Straight court lines as (x1, y1, x2, y2) in metres."""
    s = [(0, 0, L, 0), (0, W, L, W), (0, 0, 0, W), (L, 0, L, W), (L / 2, 0, L / 2, W)]
    for x0, d in ((0, 1), (L, -1)):
        a, b = W / 2 - 2.45, W / 2 + 2.45
        s += [(x0, a, x0 + d * 5.8, a), (x0, b, x0 + d * 5.8, b), (x0 + d * 5.8, a, x0 + d * 5.8, b)]
        s += [(x0, 0.9, x0 + d * 2.99, 0.9), (x0, W - 0.9, x0 + d * 2.99, W - 0.9)]
    return s


def template_arcs(n=40):
    def arc(cx, cy, r, a, b):
        t = np.linspace(a, b, n)
        return np.c_[cx + r * np.cos(t), cy + r * np.sin(t)]
    th = np.arcsin(6.6 / 6.75)
    out = [arc(L / 2, W / 2, 1.8, 0, 2 * np.pi), arc(1.575, W / 2, 6.75, -th, th), arc(L - 1.575, W / 2, 6.75, np.pi - th, np.pi + th)]
    return out + [arc(5.8, W / 2, 1.8, -np.pi / 2, np.pi / 2), arc(L - 5.8, W / 2, 1.8, np.pi / 2, 3 * np.pi / 2)]


def template_points(step=0.25):
    p = []
    for x1, y1, x2, y2 in template_segments():
        n = max(2, int(np.hypot(x2 - x1, y2 - y1) / step))
        p.append(np.c_[np.linspace(x1, x2, n), np.linspace(y1, y2, n)])
    return np.vstack(p + template_arcs())


def draw_template(scale=30, margin=1.5, floor=(110, 160, 205), line=(255, 255, 255)):
    m = lambda p: np.round((np.asarray(p) + margin) * scale).astype(np.int32)
    img = np.full((int((W + 2 * margin) * scale), int((L + 2 * margin) * scale), 3), (96, 120, 70), np.uint8)
    cv2.rectangle(img, tuple(map(int, m((0, 0)))), tuple(map(int, m((L, W)))), floor, -1)
    t = max(2, round(0.07 * scale))
    for x1, y1, x2, y2 in template_segments():
        cv2.line(img, tuple(map(int, m((x1, y1)))), tuple(map(int, m((x2, y2)))), line, t, cv2.LINE_AA)
    for a in template_arcs():
        cv2.polylines(img, [m(a)], False, line, t, cv2.LINE_AA)
    return img


def line_mask(img):
    """White paint: bright, colourless, and thin (top-hat removes wide bright areas)."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    v = hsv[..., 2]
    th = cv2.morphologyEx(v, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17)))
    return (((th > 28) & (hsv[..., 1] < 95) & (v > 110)) * 255).astype(np.uint8)


def detect_lines(mask, top=16):
    """Hough lines as unit (a, b, c), duplicates merged, refitted on their own pixels."""
    h, w = mask.shape
    hl = cv2.HoughLinesP(mask, 1, np.pi / 360, 60, minLineLength=w // 12, maxLineGap=14)
    if hl is None:
        return []
    seg = sorted(np.asarray(hl).reshape(-1, 4).astype(float), key=lambda s: -np.hypot(s[2] - s[0], s[3] - s[1]))
    out = []
    ys, xs = np.nonzero(mask)
    P = np.c_[xs, ys].astype(float)
    for x1, y1, x2, y2 in seg:
        n = np.array([y2 - y1, x1 - x2]) / np.hypot(x2 - x1, y2 - y1)
        for tol in (4, 2.5):
            near = np.abs((P - (x1, y1)) @ n) < tol
            lo, hi = min(x1, x2) - 15, max(x1, x2) + 15
            lo2, hi2 = min(y1, y2) - 15, max(y1, y2) + 15
            near &= (P[:, 0] > lo) & (P[:, 0] < hi) & (P[:, 1] > lo2) & (P[:, 1] < hi2)
            Q = P[near]
            if len(Q) < 20:
                break
            c = Q.mean(0)
            n = np.linalg.svd(Q - c, full_matrices=False)[2][1]
            x1, y1 = c
        if len(Q) < 20:
            continue
        l = np.array([n[0], n[1], -n @ c])
        l *= np.sign(l[1]) if abs(l[1]) > 1e-6 else 1
        ends = np.array([[0, -(l[2]) / l[1]], [w, -(l[2] + l[0] * w) / l[1]]]) if abs(l[1]) > 0.3 else None
        dup = False
        for o, _ in out:
            if abs(o[:2] @ l[:2]) > 0.998 and np.abs(np.r_[c, 1] @ o) < 7:
                dup = True
        if not dup:
            out.append((l, len(Q)))
        if len(out) == top:
            break
    return [l for l, _ in out]


def _meet(a, b):
    p = np.cross(a, b)
    return p[:2] / p[2] if abs(p[2]) > 1e-9 else np.array([1e9, 1e9])


def register(img, refine=True):
    """Try line-pair hypotheses (Farin et al. 2004 style) and keep the court that best covers the paint."""
    mask = line_mask(img)
    lines = detect_lines(mask)
    h, w = mask.shape
    dist = np.minimum(cv2.distanceTransform(255 - mask, cv2.DIST_L2, 5), 12)
    ang = [np.degrees(np.arctan2(-l[0], l[1])) for l in lines]
    along = [l for l, a in zip(lines, ang) if abs(a) < 14]       # touchlines: near-horizontal from the stands
    across = [l for l, a in zip(lines, ang) if abs(a) >= 14]
    along.sort(key=lambda l: -(l[2] + l[0] * w / 2) / l[1])
    across.sort(key=lambda l: -(l[2] + l[1] * h * 0.6) / (l[0] if abs(l[0]) > 1e-6 else 1e-6))
    tx, ty = [0, 5.8, L / 2, L - 5.8, L], [0, W / 2 - 2.45, W / 2 + 2.45, W]
    pts = template_points(0.5)
    P = np.c_[pts, np.ones(len(pts))]
    best, score = None, -1
    cell = 12  # coarse grid: how much of the paint does the projected court explain?
    paint = np.add.reduceat(np.add.reduceat((mask > 0).astype(np.float32), np.arange(0, h, cell), 0), np.arange(0, w, cell), 1)
    ph, pw = paint.shape
    corners = np.float64([[0, 0, 1], [L, 0, 1], [L, W, 1], [0, W, 1]])

    def rate(H):
        """Precision (court lines that lie on paint) times recall (paint that lies on court lines)."""
        c = corners @ H.T
        if (c[:, 2] <= 1e-6).any() or cv2.contourArea((c[:, :2] / c[:, 2:]).astype(np.float32)) < 0.15 * h * w:
            return -1, None
        q = P @ H.T
        if (q[:, 2] <= 1e-6).any():
            return -1, None
        q = q[:, :2] / q[:, 2:]
        ok = (q[:, 0] > 2) & (q[:, 0] < w - 3) & (q[:, 1] > 2) & (q[:, 1] < h - 3)
        if ok.sum() < 0.35 * len(q):
            return -1, None
        d = dist[q[ok, 1].astype(int), q[ok, 0].astype(int)]
        g = (q[ok] / cell).astype(int)
        seen = np.zeros((ph + 2, pw + 2), bool)
        for dy in (0, 1, 2):
            for dx in (0, 1, 2):
                seen[g[:, 1] + dy, g[:, 0] + dx] = True
        return (d < 4).mean() * paint[seen[1:-1, 1:-1]].sum() / (paint.sum() + 1), q
    for a, b in itertools.combinations(along, 2):        # a above b in the image
        for c, d in itertools.combinations(across, 2):   # c left of d
            q = np.float32([_meet(a, c), _meet(a, d), _meet(b, d), _meet(b, c)])
            if np.abs(q).max() > 5 * w or not cv2.isContourConvex(np.round(q).astype(np.int32)):
                continue
            for y0, y1 in itertools.combinations(ty, 2):
                for x0, x1 in itertools.combinations(tx, 2):
                    H = cv2.getPerspectiveTransform(np.float32([[x0, y0], [x1, y0], [x1, y1], [x0, y1]]), q)
                    s, _ = rate(H)
                    if s > score:
                        best, score = H, s
    if best is None:
        return None, 0, mask, lines
    if refine:  # pull template points onto the nearest paint and refit
        full = template_points(0.15)
        lab = cv2.distanceTransformWithLabels(255 - mask, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
        ys, xs = np.nonzero(mask)
        where = np.zeros((lab[1].max() + 1, 2), np.float32)
        where[lab[1][ys, xs]] = np.c_[xs, ys]
        for r in (8, 5, 3, 3):
            q = cv2.perspectiveTransform(full[None].astype(np.float64), best)[0]
            ok = (q > 2).all(1) & (q[:, 0] < w - 3) & (q[:, 1] < h - 3)
            i = q[ok].astype(int)
            d = lab[0][i[:, 1], i[:, 0]]
            near = d < r
            H, _ = cv2.findHomography(full[ok][near].astype(np.float64), where[lab[1][i[:, 1], i[:, 0]]][near].astype(np.float64), cv2.RANSAC, 2.5)
            if H is not None and rate(H)[0] >= score * 0.98:
                best = H
                score = max(score, rate(H)[0])
    return best, float(score), mask, lines


def to_court(H, xy):
    """Image point (feet or ball on the floor) to metres on the court."""
    return cv2.perspectiveTransform(np.float64([[xy]]), np.linalg.inv(H))[0, 0]


def top_view(img, H, scale=30, margin=1.5):
    S = np.array([[scale, 0, margin * scale], [0, scale, margin * scale], [0, 0, 1.0]])
    return cv2.warpPerspective(img, S @ np.linalg.inv(H), (int((L + 2 * margin) * scale), int((W + 2 * margin) * scale)))


def overlay(img, H):
    v = img.copy()
    for s in template_segments():
        q = cv2.perspectiveTransform(np.float64([[s[:2], s[2:]]]), H)[0]
        cv2.line(v, *[tuple(int(np.clip(c, -5000, 5000)) for c in p) for p in q], (40, 60, 240), 2, cv2.LINE_AA)
    for a in template_arcs():
        q = cv2.perspectiveTransform(a[None].astype(np.float64), H)[0]
        cv2.polylines(v, [np.round(np.clip(q, -5000, 5000)).astype(np.int32)], False, (40, 60, 240), 2, cv2.LINE_AA)
    return v
