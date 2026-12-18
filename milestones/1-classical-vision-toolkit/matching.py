"""SIFT matching and the ratio-test ablation, scored against a known homography."""
import cv2
import numpy as np


def candidates(a, b, n=3000):
    sift = cv2.SIFT_create(n)
    ka, da = sift.detectAndCompute(a, None)
    kb, db = sift.detectAndCompute(b, None)
    m = cv2.BFMatcher().knnMatch(da, db, k=2)
    P, Q = np.float64([ka[x.queryIdx].pt for x, _ in m]), np.float64([kb[x.trainIdx].pt for x, _ in m])
    return P, Q, np.array([x.distance / max(y.distance, 1e-6) for x, y in m])


def correct(P, Q, H, tol=10.0):
    """The published homography is up to 8 px off in the lower left of this pair, so 10 px is the
    smallest tolerance that does not mark right matches as wrong."""
    return np.linalg.norm(cv2.perspectiveTransform(P[None], H)[0] - Q, axis=1) < tol


def ablation(P, Q, ratio, H, steps=(0.5, 0.6, 0.7, 0.75, 0.8, 0.9, 1.0)):
    """Precision = right matches among kept ones. Recall = right matches kept among all right ones."""
    good = correct(P, Q, H)
    out = []
    for t in steps:
        keep = ratio <= t
        out.append({"ratio": t, "kept": int(keep.sum()), "precision": round(float(good[keep].mean()), 3), "recall": round(float((good & keep).sum() / good.sum()), 3)})
    return out
