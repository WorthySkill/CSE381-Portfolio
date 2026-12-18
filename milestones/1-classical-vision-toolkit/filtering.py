"""Convolution, Gaussian smoothing and image pyramids from scratch."""
import numpy as np


def convolve(img, k):
    """True convolution (kernel flipped) with reflected borders."""
    k = np.flip(np.atleast_2d(k))
    h, w = k.shape
    p = np.pad(img.astype(np.float64), ((h // 2, h // 2), (w // 2, w // 2)), mode="reflect")
    out = np.zeros(img.shape)
    for i in range(h):
        for j in range(w):
            if k[i, j]:
                out += k[i, j] * p[i:i + img.shape[0], j:j + img.shape[1]]
    return out


def gaussian_kernel(sigma):
    r = int(np.ceil(3 * sigma))
    g = np.exp(-np.arange(-r, r + 1) ** 2 / (2 * sigma ** 2))
    return g / g.sum()


def smooth(img, sigma):
    """Separable: one pass along rows and one along columns gives the 2-D Gaussian."""
    g = gaussian_kernel(sigma)
    return convolve(convolve(img, g[None]), g[:, None])


def pyramid(img, levels=4):
    out = [img.astype(np.float64)]
    for _ in range(levels - 1):
        out.append(smooth(out[-1], 1.0)[::2, ::2])
    return out
