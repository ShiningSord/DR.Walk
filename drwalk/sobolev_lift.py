"""Biharmonic DCT-II Sobolev filtering and cardinal cubic B-spline lifting."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.fft import dctn, idctn

from .metal import BSpline3D


def dct2_filter_3d(
    arr: np.ndarray,
    alpha_xy: float = 0.0,
    alpha_z: float = 0.0,
) -> np.ndarray:
    """Apply (I + alpha_xy (L_x + L_y)^2 + alpha_z L_z^2)^{-1} in separable DCT-II space."""
    a = np.asarray(arr, dtype=np.float64)
    if alpha_xy <= 0.0 and alpha_z <= 0.0:
        return a.copy()
    nz, ny, nx = a.shape
    lz = 2.0 * (1.0 - np.cos(math.pi * np.arange(nz, dtype=np.float64) / nz))
    ly = 2.0 * (1.0 - np.cos(math.pi * np.arange(ny, dtype=np.float64) / ny))
    lx = 2.0 * (1.0 - np.cos(math.pi * np.arange(nx, dtype=np.float64) / nx))
    lxy = ly[None, :, None] + lx[None, None, :]
    denom = 1.0 + float(alpha_xy) * (lxy * lxy) + float(alpha_z) * (lz[:, None, None] ** 2)
    spec = dctn(a, type=2, norm="ortho")
    return idctn(spec / denom, type=2, norm="ortho")


def lift_spline3d(
    u_zyx: np.ndarray,
    box_or_scene: Any,
    *,
    box_hi: tuple[float, float, float] | None = None,
    alpha: float | None = None,
    alpha_xy: float = 0.0,
    alpha_z: float = 0.0,
) -> BSpline3D:
    """Apply optional DCT-II biharmonic Sobolev smoothing and prefilter into a BSpline3D."""
    axy = float(alpha_xy if alpha is None else alpha)
    az = float(alpha_z if alpha is None else alpha)
    smoothed = dct2_filter_3d(u_zyx, axy, az)
    return BSpline3D.from_samples(smoothed, box_or_scene, box_hi=box_hi)


__all__ = ["dct2_filter_3d", "lift_spline3d"]
