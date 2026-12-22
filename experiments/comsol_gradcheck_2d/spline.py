"""C2 cardinal cubic B-spline and discrete biharmonic DCT-II Sobolev filter."""

from __future__ import annotations

import numpy as np
from scipy.fft import dctn, idctn
from scipy.ndimage import spline_filter


def lift(data: np.ndarray, gamma: float) -> np.ndarray:
    """Apply biharmonic DCT-II Sobolev filter (I + gamma Delta^2)^{-1} and prefilter cubic B-spline."""
    arr = np.asarray(data, dtype=np.float64)
    n = arr.shape[0]
    eig = 4.0 * np.sin(np.arange(n, dtype=np.float64) * np.pi / (2.0 * n)) ** 2
    filt = idctn(
        dctn(arr, norm="ortho") / (1.0 + float(gamma) * (eig[None, :] + eig[:, None]) ** 2),
        norm="ortho",
    )
    return spline_filter(filt, order=3, mode="mirror")


def basis(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate 1D cardinal cubic B-spline basis, 1st, and 2nd derivatives on [-1.2, 1.2] (h = 0.025)."""
    z = (np.asarray(x, dtype=np.float64) + 1.2) * 40.0
    i = np.floor(z).astype(int)
    t = z - i
    b = np.stack(((1.0 - t) ** 3, 4.0 - 6.0 * t * t + 3.0 * t**3, 1.0 + 3.0 * t + 3.0 * t * t - 3.0 * t**3, t**3), -1) / 6.0
    d = np.stack((-(1.0 - t) ** 2, -4.0 * t + 3.0 * t * t, 1.0 + 2.0 * t - 3.0 * t * t, t * t), -1) * 20.0
    dd = np.stack((1.0 - t, 3.0 * t - 2.0, 1.0 - 3.0 * t, t), -1) * 1600.0
    return i[..., None] + np.arange(-1, 3), b, d, dd


def evaluate(
    c: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    sigma: float = 4.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate spline value v, partial derivatives (v_x, v_y), and screened operator (-Delta + sigma) v."""
    i, b, d, e = basis(x)
    j, B, D, E = basis(y)
    block = c[j[..., None], i[..., None, :]]

    def dot(bx: np.ndarray, by: np.ndarray) -> np.ndarray:
        return np.einsum("...i,...ji,...j->...", bx, block, by)

    u = dot(b, B)
    return u, dot(d, B), dot(b, D), float(sigma) * u - dot(e, B) - dot(b, E)


__all__ = ["basis", "evaluate", "lift"]
