"""Week 11 baseline: colour histogram + LBP texture + kNN, written with NumPy."""
import cv2
import numpy as np


def describe(rgb):
    im = cv2.resize(rgb, (128, 128), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(im, cv2.COLOR_RGB2HSV)
    hs = cv2.calcHist([hsv], [0, 1], None, [18, 8], [0, 180, 0, 256]).ravel()
    g = cv2.cvtColor(im, cv2.COLOR_RGB2GRAY).astype(np.int16)
    code = np.zeros_like(g[1:-1, 1:-1])
    for k, (dy, dx) in enumerate([(-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1)]):
        code |= (g[1 + dy:127 + dy, 1 + dx:127 + dx] >= g[1:-1, 1:-1]).astype(np.int16) << k
    lbp = np.bincount(code.ravel(), minlength=256).astype(np.float32)
    # Hellinger scaling: square roots make Euclidean distance suit histograms.
    return np.sqrt(np.concatenate([hs / hs.sum(), lbp / lbp.sum()]))


def knn(X, y, Q, k=5):
    d = (Q ** 2).sum(1)[:, None] + (X ** 2).sum(1) - 2 * Q @ X.T
    near = np.argpartition(d, k, 1)[:, :k]
    w = 1 / (np.take_along_axis(d, near, 1) + 1e-6)
    votes = np.zeros((len(Q), y.max() + 1))
    for j in range(k):
        votes[np.arange(len(Q)), y[near[:, j]]] += w[:, j]
    return votes.argmax(1)
