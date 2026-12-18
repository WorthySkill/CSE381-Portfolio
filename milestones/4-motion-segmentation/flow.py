"""Pyramidal Lucas-Kanade from scratch, checked against OpenCV."""
import cv2
import numpy as np


def lucas_kanade(a, b, pts, win=10, levels=3, iters=12):
    """Track points from grey image a to b by solving the 2x2 normal equations on every pyramid level."""
    A, B = [a.astype(np.float32)], [b.astype(np.float32)]
    for _ in range(levels - 1):
        A.append(cv2.pyrDown(A[-1])); B.append(cv2.pyrDown(B[-1]))
    off = np.stack(np.meshgrid(np.arange(-win, win + 1), np.arange(-win, win + 1)), -1).astype(np.float32)
    d = np.zeros((len(pts), 2), np.float32)
    good = np.ones(len(pts), bool)

    def sample(img, p):
        q = p[:, None, None] + off
        return cv2.remap(img, q[..., 0].reshape(len(p), -1), q[..., 1].reshape(len(p), -1), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    for l in range(levels - 1, -1, -1):
        p = pts.astype(np.float32) / 2 ** l
        Ix = cv2.Scharr(A[l], cv2.CV_32F, 1, 0) / 32
        Iy = cv2.Scharr(A[l], cv2.CV_32F, 0, 1) / 32
        gx, gy, t = sample(Ix, p), sample(Iy, p), sample(A[l], p)
        a11, a22, a12 = (gx * gx).sum(1), (gy * gy).sum(1), (gx * gy).sum(1)
        det = a11 * a22 - a12 ** 2
        small = (a11 + a22 - np.sqrt((a11 - a22) ** 2 + 4 * a12 ** 2)) / 2 / gx.shape[1]
        good &= small > 0.05  # aperture problem: both eigenvalues must be large
        det = np.where(det > 1e-3, det, np.inf)
        d *= 2
        for _ in range(iters):
            e = t - sample(B[l], p + d)
            bx, by = (gx * e).sum(1), (gy * e).sum(1)
            d += np.stack([(a22 * bx - a12 * by) / det, (a11 * by - a12 * bx) / det], 1)
    return pts + d, good


def forward_backward(track, a, b, pts, tol=1.0):
    """Keep only points that return home when tracked b to a."""
    q, g1 = track(a, b, pts)
    r, g2 = track(b, a, q)
    return q, g1 & g2 & (np.linalg.norm(r - pts, axis=1) < tol)


def opencv_lk(a, b, pts):
    q, s, _ = cv2.calcOpticalFlowPyrLK(a, b, np.float32(pts).reshape(-1, 1, 2), None, winSize=(21, 21), maxLevel=2)
    return q.reshape(-1, 2), s.ravel() > 0
