"""Find coins, size them against a bank card in the same photo, and total the value."""
import cv2
import numpy as np

CARD_MM = (85.60, 53.98)  # ISO ID-1: any bank or national ID card
# Diameter in mm, value in EGP, finish. Check these against the coins you photograph:
# older issues of the same denomination have other sizes.
COINS = {
    "25 pt": {"mm": 21.0, "egp": 0.25, "finish": "silver"},
    "50 pt": {"mm": 23.0, "egp": 0.50, "finish": "gold"},
    "1 EGP": {"mm": 25.0, "egp": 1.00, "finish": "bimetal"},
}
PX_PER_MM = 8  # resolution of the rectified table plane


def find_card(img):
    """The card is the largest convex quadrilateral with the right side ratio."""
    s = 900 / max(img.shape[:2])
    small = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    best, area = None, 0
    for ch in cv2.split(cv2.cvtColor(small, cv2.COLOR_BGR2LAB)):
        e = cv2.dilate(cv2.Canny(cv2.GaussianBlur(ch, (5, 5), 0), 25, 75), np.ones((3, 3), np.uint8))
        for c in cv2.findContours(e, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
            h = cv2.convexHull(c)
            a = cv2.contourArea(h)
            if a < 0.01 * small.shape[0] * small.shape[1] or a < area:
                continue
            q = cv2.approxPolyDP(h, 0.03 * cv2.arcLength(h, True), True).reshape(-1, 2).astype(np.float32)
            if len(q) != 4:
                continue
            side = np.linalg.norm(q - np.roll(q, -1, 0), axis=1)
            long, short = sorted([(side[0] + side[2]) / 2, (side[1] + side[3]) / 2], reverse=True)
            if 1.25 < long / short < 2.0:
                best, area = q, a
    if best is None:
        return None
    g = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    best = cv2.cornerSubPix(g, best.reshape(-1, 1, 2).copy(), (5, 5), (-1, -1), (3, 30, 0.01)).reshape(4, 2)
    side = np.linalg.norm(best - np.roll(best, -1, 0), axis=1)
    if side[0] < side[1]:
        best = np.roll(best, -1, 0)
    return best / s


def table_plane(img, card):
    """Homography from the card corners gives a top view with a known scale."""
    w, h = (v * PX_PER_MM for v in CARD_MM)
    H = cv2.getPerspectiveTransform(np.float32(card), np.float32([[0, 0], [w, 0], [w, h], [0, h]]))
    if np.linalg.det(H) < 0:
        H = cv2.getPerspectiveTransform(np.float32(card), np.float32([[0, h], [w, h], [w, 0], [0, 0]]))
    ih, iw = img.shape[:2]
    c = cv2.perspectiveTransform(np.float32([[[0, 0], [iw, 0], [iw, ih], [0, ih]]]), H)[0]
    lo = c.min(0)
    size = np.minimum(np.ceil(c.max(0) - lo), 4000).astype(int)
    H = np.array([[1, 0, -lo[0]], [0, 1, -lo[1]], [0, 0, 1]]) @ H
    return cv2.warpPerspective(img, H, tuple(map(int, size)), borderMode=cv2.BORDER_REPLICATE), H


def detect(top, card_top):
    """HoughCircles inside the plausible radius range, refined on the edge ring."""
    k = 0.5  # half scale is plenty for detection and four times faster
    small = cv2.resize(top, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    g = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), (7, 7), 1.5)
    mm = [c["mm"] for c in COINS.values()]
    r0, r1 = int(min(mm) / 2 * PX_PER_MM * k * 0.88), int(max(mm) / 2 * PX_PER_MM * k * 1.12)
    c = cv2.HoughCircles(g, cv2.HOUGH_GRADIENT, 1.2, r0 * 1.8, param1=90, param2=30, minRadius=r0, maxRadius=r1)
    if c is None:
        return []
    gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)
    th = np.linspace(0, 2 * np.pi, 120, endpoint=False)
    radii = np.arange(r0 * 0.9, r1 * 1.08, 0.25)
    out = []
    for x, y, r in np.asarray(c).reshape(-1, 3):
        if cv2.pointPolygonTest(np.float32(card_top) * k, (float(x), float(y)), False) > 0:
            continue
        for _ in range(3):  # snap radius then centre to the strongest outward edge
            px = (x + radii[:, None] * np.cos(th)).astype(np.float32)
            py = (y + radii[:, None] * np.sin(th)).astype(np.float32)
            rad = np.abs(cv2.remap(gx, px, py, 1) * np.cos(th).astype(np.float32) + cv2.remap(gy, px, py, 1) * np.sin(th).astype(np.float32))
            near = np.abs(radii - r) < 0.12 * r
            rad[~near] = 0
            ring = radii[rad.argmax(0)]
            ok = np.abs(ring - np.median(ring)) < 2
            A = np.c_[np.cos(th[ok]), np.sin(th[ok]), np.ones(ok.sum())]
            dx, dy, r = np.linalg.lstsq(A, ring[ok], rcond=None)[0]
            x, y = x + dx, y + dy
        out.append((x / k, y / k, r / k))
    return out


def finish(top, x, y, r):
    """Colour of the rim and of the centre, relative to the local table colour."""
    lab = cv2.cvtColor(top, cv2.COLOR_BGR2LAB).astype(np.float32)
    yy, xx = np.ogrid[:top.shape[0], :top.shape[1]]
    d = np.hypot(xx - x, yy - y)
    b = [np.median(lab[..., 2][(d > a * r) & (d < z * r)]) - 128 for a, z in ((0.0, 0.5), (0.76, 0.92))]
    gold_in, gold_rim = b[0] > 14, b[1] > 14
    return "bimetal" if gold_in != gold_rim else "gold" if gold_in else "silver"


def count(img, use_colour=True):
    card = find_card(img)
    if card is None:
        raise ValueError("No reference card found: put a bank-card-sized card flat beside the coins")
    top, H = table_plane(img, card)
    ct = cv2.perspectiveTransform(np.float32(card)[None], H)[0]
    coins = []
    for x, y, r in detect(top, ct):
        mm = 2 * r / PX_PER_MM
        f = finish(top, x, y, r)
        # Size decides; the colour term settles denominations that are close in size.
        cost = {n: abs(mm - c["mm"]) + (1.2 if use_colour and f != c["finish"] else 0) for n, c in COINS.items()}
        name = min(cost, key=cost.get)
        coins.append({"name": name, "mm": round(mm, 2), "finish": f, "xyr": (x, y, r)})
    return {"coins": coins, "total": sum(COINS[c["name"]]["egp"] for c in coins), "top": top, "H": H, "card": card}


def draw(res):
    v = res["top"].copy()
    for c in res["coins"]:
        x, y, r = map(int, c["xyr"])
        cv2.circle(v, (x, y), r, (60, 220, 60), 5, cv2.LINE_AA)
        for i, t in enumerate((c["name"], f"{c['mm']:.1f}mm")):
            p = (x - 70, y + 36 * i)
            cv2.putText(v, t, p, 0, 1.0, (0, 0, 0), 7, cv2.LINE_AA)
            cv2.putText(v, t, p, 0, 1.0, (255, 255, 255), 2, cv2.LINE_AA)
    return v
