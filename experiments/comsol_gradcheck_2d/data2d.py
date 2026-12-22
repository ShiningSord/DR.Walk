"""In-distribution convex polar P1 FEM snapshots and six-channel Cartesian operator inputs.

Strictly independent of the non-convex 3-lobed and 4-lobed test cavities and COMSOL references:
all generated training/validation cavities have Fourier orders m <= 2 with certified positive curvature.
"""

from __future__ import annotations

import json
from pathlib import Path
import time

import numpy as np
from scipy.ndimage import map_coordinates
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree

N, NR = 160, 32
SEED, TRAIN, VALID = 611, 352, 32
TAU = 2.0 * np.pi
T = np.arange(N, dtype=np.float64) * TAU / N
AXIS = np.linspace(-1.2, 1.2, 97)
X, Y = np.meshgrid(AXIS, AXIS)
R, TH = np.hypot(X, Y), np.arctan2(Y, X)


def modes(t: np.ndarray) -> np.ndarray:
    """Low-order Fourier basis m <= 2 used exclusively for convex training geometries."""
    return np.stack([np.ones_like(t), np.cos(t), np.sin(t), np.cos(2.0 * t), np.sin(2.0 * t)])


def volume(x: np.ndarray, y: np.ndarray, coeff: np.ndarray) -> np.ndarray:
    """Smooth tensor-product Fourier sources, |kx|, |ky| <= 1."""
    cx, sx = np.cos(np.pi * x), np.sin(np.pi * x)
    cy, sy = np.cos(np.pi * y), np.sin(np.pi * y)
    return np.einsum(
        "i,i...->...",
        coeff,
        np.stack((np.ones_like(x), cx, sx, cy, sy, cx * cy, cx * sy, sx * cy, sx * sy)),
    )


def sdf(radius: np.ndarray) -> np.ndarray:
    """Signed distance to the linear polygon boundary, positive inside the conductor."""
    t = np.arange(len(radius), dtype=np.float64) * TAU / len(radius)
    points = np.stack([radius * np.cos(t), radius * np.sin(t)], -1)
    grid = np.stack([X, Y], -1)
    j = cKDTree(points).query(grid)[1]

    def distance(i: np.ndarray) -> np.ndarray:
        p = points[i]
        edge = points[(i + 1) % len(t)] - p
        u = np.clip(((grid - p) * edge).sum(-1) / (edge * edge).sum(-1), 0.0, 1.0)
        return np.linalg.norm(grid - p - u[..., None] * edge, axis=-1)

    return np.minimum(distance(j), distance(j - 1)) * np.sign(R - np.interp(TH, t, radius, period=TAU))


def features(radius: np.ndarray, f: np.ndarray, g: np.ndarray) -> np.ndarray:
    """Build 6-channel 97x97 Cartesian input tensor (SDF, outer mask, x, y, f/3, radial drive/3)."""
    g_arr = np.asarray(g, dtype=np.float64)
    a = modes(np.arange(len(g_arr), dtype=np.float64) * TAU / len(g_arr)) @ g_arr / len(g_arr)
    a[1:] *= 2.0
    drive = np.einsum("i,ijk->jk", a, modes(TH))
    drive[R == 0] = a[0]
    return np.stack((sdf(radius), R <= 1.0, X, Y, f / 3.0, drive / 3.0)).astype(np.float32)


def solve(radius: np.ndarray, sigma: float, h: float, fc: np.ndarray, gc: np.ndarray) -> np.ndarray:
    """Variational P1 discretization on polar grid with consistent volume and Robin boundary mass."""
    a = np.arange(NR * N)
    b = a + 1 - N * (a % N == N - 1)
    tri = np.vstack([np.stack((a, a + N, b), 1), np.stack((b, a + N, b + N), 1)])
    rho = radius + (1.0 - radius) * np.linspace(0.0, 1.0, NR + 1)[:, None]
    xy = np.stack((rho * np.cos(T), rho * np.sin(T)), 2).reshape(-1, 2)
    pts = xy[tri]
    edge = np.roll(pts, 1, 1) - np.roll(pts, -1, 1)
    area = 0.5 * np.abs(edge[:, 0, 0] * edge[:, 1, 1] - edge[:, 0, 1] * edge[:, 1, 0])
    mass = area[:, None, None] * (1.0 + np.eye(3)) / 12.0
    stiffness = (edge @ edge.transpose(0, 2, 1)) / (4.0 * area[:, None, None])

    def assemble(idx: np.ndarray, vals: np.ndarray):
        m = idx.shape[1]
        return coo_matrix(
            (vals.ravel(), (idx.repeat(m, axis=1).ravel(), np.tile(idx, (1, m)).ravel())),
            shape=(len(xy), len(xy)),
        ).tocsc()

    def boundary(idx: np.ndarray):
        length = np.linalg.norm(xy[idx[:, 1]] - xy[idx[:, 0]], axis=1)
        return assemble(idx, length[:, None, None] * (1.0 + np.eye(2)) / 6.0)

    e = np.stack((a[:N], b[:N]), 1)
    inner, outer = boundary(e), boundary(e + NR * N)
    lhs = assemble(tri, stiffness + sigma * mass) + h * inner + 2.0 * outer
    rhs = assemble(tri, mass) @ volume(*xy.T, fc) + outer[:, -N:] @ (gc @ modes(T))
    return spsolve(lhs, rhs).reshape(NR + 1, N)


def extend(values: np.ndarray, co: np.ndarray) -> np.ndarray:
    """Smoothly extend polar P1 training labels onto the [-1.2, 1.2]^2 Cartesian collar."""
    j = np.arange(-64, NR + 65)
    data = values[j.clip(0, NR)].copy()
    for rev, idx in [(False, j < 0), (True, j > NR)]:
        v = values[::-1] if rev else values
        d = (NR - j[idx] if rev else j[idx])[:, None]
        p = np.polynomial.polynomial.polyfit(np.arange(6.0), v[:6], 3)
        data[idx] = v[0] + d * p[1] + d * d * p[2]
    r = np.einsum("i,ijk->jk", co, modes(TH))
    z = map_coordinates(data, [(R - r) / (1.0 - r) * NR + 64.0, (TH % TAU) * N / TAU], order=3, mode="grid-wrap")
    w = np.clip(R / max(0.12, float((co @ modes(T)).min())), 0.0, 1.0)
    w = w**3 * (10.0 + w * (-15.0 + 6.0 * w))
    return (w * z + (1.0 - w) * values[0].mean()).astype(np.float32)


def curvature_bound(co: np.ndarray) -> float:
    """Certified all-angle lower bound on r(theta) - r''(theta) ensuring strict convexity."""
    _, b, c, d, e = co
    lipschitz = 2.0 * np.hypot(b, c) + 10.0 * np.hypot(d, e)
    samples = (co * np.array([1.0, 2.0, 2.0, 5.0, 5.0])) @ modes(T)
    return float(np.min(samples) - np.pi / N * lipschitz)


def generate_dataset(out_dir: str | Path, *, n_train: int = TRAIN, n_valid: int = VALID, seed: int = SEED) -> dict:
    """Generate the strictly convex P1 FEM dataset (convex.npz + dataset.json)."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    start = time.perf_counter()
    rows = []
    total = int(n_train + n_valid)
    for i in range(total):
        r0 = 0.26 + 0.18 * np.sqrt(rng.random())
        while True:
            b, c, d, e = rng.uniform(-1.0, 1.0, 4) * [0.14, 0.14, 0.075, 0.075]
            if i % 11 == 0:
                b = c = d = e = 0.0
            if curvature_bound(np.array([r0, b, c, d, e])) > 0.02:
                break
        co = np.array([r0, b, c, d, e])
        radius = co @ modes(T)
        sigma, h = rng.uniform([1.75, 0.8], [2.75, 1.0])
        fc = rng.uniform(-1.0, 1.0, 9) * [3.0, 1.0, 1.0, 1.0, 1.0, 1.5, 1.5, 1.5, 1.5]
        if i % 2:
            fc.fill(0.0)
        gc = rng.uniform(-1.0, 1.0, 5) * [1.5, 2.5, 2.5, 3.0, 3.0]
        field = solve(radius, float(sigma), float(h), fc, gc)
        inputs = features(radius, volume(X, Y, fc), gc @ modes(T))
        rows.append((co, sigma, h, fc, gc, inputs, extend(field, co), field[[0, -1]]))
        if (i + 1) % 64 == 0:
            print(f"P1 solves {i + 1}/{total} ({time.perf_counter() - start:.2f}s)", flush=True)

    ds = dict(zip(("geometry", "sigma", "h", "fc", "gc", "features", "target", "traces"), map(np.stack, zip(*rows))))
    np.savez(out / "convex.npz", **ds)
    a = ds["geometry"]

    def bounds(v: np.ndarray) -> list[float]:
        return [float(v.min()), float(v.max())]

    info = dict(
        samples=len(a),
        train=int(n_train),
        validation=int(n_valid),
        seed=int(seed),
        family="r0 + c1 cos(theta) + s1 sin(theta) + c2 cos(2 theta) + s2 sin(2 theta)",
        r0_range=bounds(a[:, 0]),
        sigma_range=bounds(ds["sigma"]),
        h_R_range=bounds(ds["h"]),
        h_out=2.0,
        m_ge_3_count=0,
        circles=int(np.all(a[:, 1:] == 0.0, axis=1).sum()),
        min_certified_r_minus_rpp=float(min(map(curvature_bound, a))),
        zero_source_count=int((ds["fc"] == 0.0).all(1).sum()),
        source="random Cartesian Fourier modes |kx|, |ky| <= 1 or zero",
        boundary="independent random Fourier coefficients, m=0,1,2",
        solver=f"P1 FEM {N} angular x {NR} radial intervals, consistent mass and Robin matrices",
        extension="quadratic one-sided radial jets, quintic blending to constant in core",
        seconds=time.perf_counter() - start,
    )
    (out / "dataset.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    return info


__all__ = [
    "AXIS",
    "N",
    "NR",
    "R",
    "SEED",
    "T",
    "TAU",
    "TH",
    "TRAIN",
    "VALID",
    "X",
    "Y",
    "curvature_bound",
    "extend",
    "features",
    "generate_dataset",
    "modes",
    "sdf",
    "solve",
    "volume",
]
