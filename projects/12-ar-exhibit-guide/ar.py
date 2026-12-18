"""Marker tracking, pose and overlay for a small exhibit guide."""
import json

import cv2
import numpy as np

DICT = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)


class Guide:
    def __init__(self, K, dist, exhibits="exhibits.json", dictionary=DICT):
        self.K, self.dist = np.asarray(K, float), np.asarray(dist, float)
        data = json.load(open(exhibits, encoding="utf-8"))
        self.size = data["marker_mm"]
        self.info = {int(k): v for k, v in data["markers"].items()}
        p = cv2.aruco.DetectorParameters()
        p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        self.det = cv2.aruco.ArucoDetector(dictionary, p)
        s = self.size / 2
        self.obj = np.float32([[-s, s, 0], [s, s, 0], [s, -s, 0], [-s, -s, 0]])
        self.prev = {}

    def poses(self, img):
        """Marker id -> (rvec, tvec, corners). Keeps the pose branch closest to the last frame."""
        c, ids, _ = self.det.detectMarkers(img)
        out = {}
        if ids is None:
            return out
        for q, i in zip(c, np.ravel(ids)):
            n, rv, tv, err = cv2.solvePnPGeneric(self.obj, q.reshape(4, 2), self.K, self.dist, flags=cv2.SOLVEPNP_IPPE_SQUARE)
            k = 0
            err = np.ravel(err)
            if n == 2 and err[1] < 2 * err[0] + 0.2 and int(i) in self.prev:
                # A flat square has two mirror poses; near a tie, trust continuity.
                last = cv2.Rodrigues(self.prev[int(i)])[0]
                k = int(np.argmin([np.linalg.norm(cv2.Rodrigues(r)[0] - last) for r in rv]))
            out[int(i)] = (rv[k], tv[k], q.reshape(4, 2))
            self.prev[int(i)] = rv[k]
        return out

    def project(self, pts, r, t):
        return cv2.projectPoints(np.float32(pts), r, t, self.K, self.dist)[0].reshape(-1, 2)

    def card(self, info, w=460, h=250):
        img = np.full((h, w, 3), (46, 38, 32), np.uint8)
        col = tuple(info.get("colour", [60, 170, 240]))
        cv2.rectangle(img, (0, 0), (12, h), col, -1)
        cv2.putText(img, info["title"], (30, 48), cv2.FONT_HERSHEY_DUPLEX, 0.95, (255, 255, 255), 1, cv2.LINE_AA)
        line, y = "", 92
        for word in info["text"].split() + [None]:
            if word is None or cv2.getTextSize(line + " " + word, 0, 0.62, 1)[0][0] > w - 50:
                cv2.putText(img, line, (30, y), 0, 0.62, (225, 225, 225), 1, cv2.LINE_AA)
                line, y = word or "", y + 30
            else:
                line = (line + " " + word).strip()
        return img

    def draw(self, img):
        v = img.copy()
        for i, (r, t, _) in self.poses(img).items():
            if i not in self.info:
                continue
            info, s = self.info[i], self.size / 2
            col = tuple(info.get("colour", [60, 170, 240]))
            if info.get("model", "card") == "box":
                b = np.float32([[x, y, z] for z in (0, 1.4 * s) for x, y in ((-s, -s), (s, -s), (s, s), (-s, s))])
                p = self.project(b, r, t).astype(int)
                for a, c in [(k, (k + 1) % 4) for k in range(4)] + [(k + 4, (k + 1) % 4 + 4) for k in range(4)] + [(k, k + 4) for k in range(4)]:
                    cv2.line(v, tuple(map(int, p[a])), tuple(map(int, p[c])), col, 3, cv2.LINE_AA)
            # The card stands above the marker, in the marker's own plane, so it moves with it.
            card = self.card(info)
            h, w = card.shape[:2]
            W = 2.9 * self.size
            H = W * h / w
            q = self.project([[-W / 2, s * 1.25 + H, 0], [W / 2, s * 1.25 + H, 0], [W / 2, s * 1.25, 0], [-W / 2, s * 1.25, 0]], r, t)
            if not cv2.isContourConvex(q.astype(np.int32)) or np.abs(q).max() > 1e4:
                continue
            M = cv2.getPerspectiveTransform(np.float32([[0, 0], [w, 0], [w, h], [0, h]]), np.float32(q))
            lay = cv2.warpPerspective(card, M, v.shape[1::-1], flags=cv2.INTER_AREA)
            a = cv2.warpPerspective(np.full((h, w), 235, np.uint8), M, v.shape[1::-1])[..., None] / 255.0
            v = np.uint8(v * (1 - a) + lay * a)
        return v
