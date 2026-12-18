"""Read a photographed sheet: rectify, threshold, measure fill, decide, flag doubts."""
import cv2
import numpy as np

import sheet

_params = cv2.aruco.DetectorParameters()
_params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
DETECTOR = cv2.aruco.ArucoDetector(sheet.DICT, _params)


class SheetError(ValueError):
    pass


def rectify(photo):
    corners, ids, _ = DETECTOR.detectMarkers(photo)
    found = {} if ids is None else {int(i): c.reshape(4, 2) for i, c in zip(np.ravel(ids), corners) if int(i) in sheet.MARKERS}
    if len(found) < 3:
        raise SheetError(f"only {len(found)} of 4 corner markers visible")
    src = np.vstack([found[i] for i in found])
    m = sheet.MARK - 1
    dst = np.vstack([np.float32([[x, y], [x + m, y], [x + m, y + m], [x, y + m]]) for x, y in (sheet.MARKERS[i] for i in found)])
    Hm, _ = cv2.findHomography(src, dst, cv2.RANSAC, 4)
    return cv2.warpPerspective(photo, Hm, (sheet.W, sheet.H), flags=cv2.INTER_CUBIC, borderValue=(255, 255, 255))


def ink(flat):
    """Adaptive threshold: 255 where there is ink, whatever the lighting."""
    g = cv2.GaussianBlur(cv2.cvtColor(flat, cv2.COLOR_BGR2GRAY), (3, 3), 0)
    return cv2.adaptiveThreshold(g, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 75, 18)


_yy, _xx = np.mgrid[-11:12, -11:12]
_DISC = np.hypot(_xx, _yy) <= 10.5


def fill(mask, x, y):
    """Share of ink in the bubble, allowing a 3 px shift for paper that is not quite flat."""
    best = 0
    for dx in (-3, 0, 3):
        for dy in (-3, 0, 3):
            p = mask[y + dy - 11:y + dy + 12, x + dx - 11:x + dx + 12]
            best = max(best, (p[_DISC] > 0).mean())
    return best


def decide(f, full=0.62, faint=0.42):
    """One clear mark gives its index. Everything doubtful goes to a person."""
    f = np.asarray(f)
    on = np.where(f >= full)[0]
    if len(on) > 1:
        return -1, "multiple"
    if len(on) == 1:
        rest = np.delete(f, on[0]).max()
        return int(on[0]), "ambiguous" if rest >= faint + 0.1 else "ok"
    return (-1, "blank") if f.max() < faint else (int(f.argmax()), "ambiguous")


def read_sheet(photo):
    flat = rectify(photo)
    mask = ink(flat)
    sid, id_ok = "", True
    for d in range(sheet.ID_DIGITS):
        v, why = decide([fill(mask, *sheet.id_xy(d, v)) for v in range(10)])
        sid += str(v) if v >= 0 else "?"
        id_ok &= why == "ok"
    ans, why = zip(*[decide([fill(mask, *sheet.question_xy(q, o)) for o in range(len(sheet.OPTIONS))]) for q in range(sheet.QUESTIONS)])
    return {"id": sid, "id_ok": id_ok, "answers": list(ans), "status": list(why), "flat": flat, "mask": mask}


def grade(r, key):
    """Doubtful questions are never scored silently: they are listed for review."""
    return {"id": r["id"], "score": sum(a == k and s == "ok" for a, s, k in zip(r["answers"], r["status"], key)),
            "review": [q + 1 for q, s in enumerate(r["status"]) if s in ("multiple", "ambiguous")],
            "blank": [q + 1 for q, s in enumerate(r["status"]) if s == "blank"]}


def item_analysis(reads, key):
    """Facility = share answering right. Discrimination = facility of the top minus bottom 27 %."""
    ok = np.array([[a == k and s == "ok" for a, s, k in zip(r["answers"], r["status"], key)] for r in reads], float)
    order = np.argsort(-ok.sum(1), kind="stable")
    n = max(1, round(0.27 * len(reads)))
    return ok.mean(0), ok[order[:n]].mean(0) - ok[order[-n:]].mean(0)


def draw(r, key):
    v = r["flat"].copy()
    for q, (a, s, k) in enumerate(zip(r["answers"], r["status"], key)):
        if s in ("multiple", "ambiguous"):
            x, y = sheet.question_xy(q, 0)
            cv2.rectangle(v, (x - 28, y - 21), (x + 75 * (len(sheet.OPTIONS) - 1) + 28, y + 21), (0, 150, 255), 4)
        elif a >= 0:
            cv2.circle(v, sheet.question_xy(q, a), 21, (70, 180, 60) if a == k else (50, 50, 230), 4, cv2.LINE_AA)
        if a != k:
            cv2.circle(v, sheet.question_xy(q, k), 21, (70, 180, 60), 1, cv2.LINE_AA)
    return v
