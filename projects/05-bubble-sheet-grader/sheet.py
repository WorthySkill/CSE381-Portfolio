"""Sheet geometry, shared by the template maker and the grader. Units are pixels at 150 dpi A4."""
import cv2
import numpy as np

W, H = 1240, 1754
QUESTIONS, OPTIONS, ID_DIGITS = 40, "ABCD", 6
R = 15                       # bubble radius
MARK = 70                    # corner marker size
MARKERS = {0: (60, 60), 1: (W - 60 - MARK, 60), 2: (W - 60 - MARK, H - 60 - MARK), 3: (60, H - 60 - MARK)}
DICT = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)


def question_xy(q, o):
    col, line = divmod(q, 20)
    return 250 + col * 480 + o * 75, 700 + line * 46


def id_xy(d, v):
    return 250 + d * 60, 250 + v * 36


def template():
    img = np.full((H, W), 255, np.uint8)
    for i, (x, y) in MARKERS.items():
        img[y:y + MARK, x:x + MARK] = cv2.aruco.generateImageMarker(DICT, i, MARK)
    put = lambda t, p, s=0.7, k=1: cv2.putText(img, t, p, cv2.FONT_HERSHEY_SIMPLEX, s, 60, k, cv2.LINE_AA)
    put("CSE381 ANSWER SHEET", (430, 110), 1.1, 2)
    put("Fill each bubble fully with a dark pen. One answer per question.", (310, 150), 0.6)
    put("STUDENT ID", (250, 210), 0.65, 2)
    put("Name: ______________________________", (680, 290))
    put("Date: ____________   Version: _______", (680, 350))
    for d in range(ID_DIGITS):
        for v in range(10):
            x, y = id_xy(d, v)
            cv2.circle(img, (x, y), R - 2, 120, 1, cv2.LINE_AA)
            put(str(v), (x - 5, y + 5), 0.4)
    for q in range(QUESTIONS):
        x, y = question_xy(q, 0)
        put(f"{q + 1:>2}", (x - 70, y + 7), 0.65, 2)
        for o, t in enumerate(OPTIONS):
            x, y = question_xy(q, o)
            cv2.circle(img, (x, y), R, 120, 1, cv2.LINE_AA)
            put(t, (x - 6, y + 6), 0.45)
    return img
