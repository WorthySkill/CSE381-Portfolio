"""Harris corner detector built from scratch on the NumPy filters."""
import numpy as np

from filtering import convolve, smooth


def response(grey, sigma=1.5, k=0.05):
    g = smooth(grey, 1.0) / 255
    Ix = convolve(g, np.array([[1, 0, -1], [2, 0, -2], [1, 0, -1]]) / 8)
    Iy = convolve(g, np.array([[1, 2, 1], [0, 0, 0], [-1, -2, -1]]) / 8)
    A, B, C = smooth(Ix * Ix, sigma), smooth(Iy * Iy, sigma), smooth(Ix * Iy, sigma)
    return A * B - C * C - k * (A + B) ** 2


def corners(grey, n=300, radius=6, border=12):
    """Greedy non-maximum suppression: strongest first, then clear its neighbourhood."""
    R = response(grey)
    R[:border] = R[-border:] = 0
    R[:, :border] = R[:, -border:] = 0
    free, pts = np.ones(R.shape, bool), []
    order = np.argsort(-R, axis=None)
    floor = 0.002 * R.max()
    for y, x in zip(*np.unravel_index(order, R.shape)):
        if R[y, x] < floor or len(pts) == n:
            break
        if free[y, x]:
            pts.append((x, y))
            free[max(0, y - radius):y + radius + 1, max(0, x - radius):x + radius + 1] = False
    return np.array(pts), R
