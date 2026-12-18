"""MOG2 detection, nearest-neighbour tracking, line-crossing counts and a rough speed."""
import cv2
import numpy as np


class Detector:
    def __init__(self, min_area=0.006):
        self.bg = cv2.createBackgroundSubtractorMOG2(history=300, varThreshold=40, detectShadows=True)
        self.min_area = min_area

    def step(self, f, learn=-1):
        m = self.bg.apply(cv2.GaussianBlur(f, (5, 5), 0), learningRate=learn)
        m = np.uint8(m == 255) * 255  # 127 marks shadow
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        k = max(7, f.shape[1] // 24) | 1
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
        out = []
        for c in cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
            if cv2.contourArea(c) > self.min_area * m.size:
                out.append(cv2.boundingRect(c))
        return out, m


class Track:
    n = 0

    def __init__(self, box, t):
        Track.n += 1
        self.id, self.hist, self.miss, self.counted, self.votes, self.speed = Track.n, [(t, box)], 0, False, [], None

    @property
    def box(self):
        return self.hist[-1][1]

    def centre(self, k=-1):
        x, y, w, h = self.hist[k][1]
        return np.array([x + w / 2, y + h / 2])


class Counter:
    """line = ((x1, y1), (x2, y2)) as fractions of the frame. H maps pixels to metres on the road."""
    def __init__(self, line, shape, fps, H=None, max_miss=8):
        h, w = shape[:2]
        self.a, self.b = np.array(line[0]) * (w, h), np.array(line[1]) * (w, h)
        self.tracks, self.t, self.fps, self.H, self.max_miss = [], 0, fps, H, max_miss
        self.gate = 0.22 * w
        self.done = []

    def side(self, p):
        d = self.b - self.a
        return np.sign(d[0] * (p[1] - self.a[1]) - d[1] * (p[0] - self.a[0]))

    def ground(self, p):
        return cv2.perspectiveTransform(np.float64([[p]]), self.H)[0, 0]

    def step(self, boxes):
        self.t += 1
        free = list(range(len(boxes)))
        pairs = []
        for i, tr in enumerate(self.tracks):
            v = (tr.centre() - tr.centre(0)) / max(1, tr.hist[-1][0] - tr.hist[0][0]) if len(tr.hist) > 2 else 0
            pred = tr.centre() + v * (self.t - tr.hist[-1][0])
            for j, (x, y, w, h) in enumerate(boxes):
                pairs.append((np.linalg.norm(pred - (x + w / 2, y + h / 2)), i, j))
        used, crossed = set(), []
        for d, i, j in sorted(pairs):
            if d < self.gate and i not in used and j in free:
                used.add(i); free.remove(j)
                tr = self.tracks[i]
                tr.hist.append((self.t, boxes[j])); tr.miss = 0
                if not tr.counted and len(tr.hist) >= 4 and self.side(tr.centre(0)) * self.side(tr.centre()) < 0:
                    tr.counted = True  # started on one side, now on the other
                    if self.H is not None:
                        k = max(0, len(tr.hist) - 12)
                        dt = (tr.hist[-1][0] - tr.hist[k][0]) / self.fps
                        tr.speed = 3.6 * np.linalg.norm(self.ground(tr.centre()) - self.ground(tr.centre(k))) / dt
                    crossed.append(tr)
                    self.done.append(tr)
        for i, tr in enumerate(self.tracks):
            tr.miss += i not in used
        self.tracks = [t for t in self.tracks if t.miss <= self.max_miss] + [Track(boxes[j], self.t) for j in free]
        return crossed
