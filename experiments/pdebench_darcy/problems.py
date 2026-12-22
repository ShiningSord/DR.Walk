"""Analytic Darcy scenes, official steady PDEBench holdout splits, and synthetic smoke fallback."""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import lru_cache
from hashlib import sha256
import os
from pathlib import Path
from typing import ClassVar

import numpy as np
from scipy.ndimage import label

from . import ASSETS_DIR, REF_DIR

LEFT, RIGHT, BOTTOM, TOP = range(4)
ALL_DIRICHLET = 15
MIXED = (1 << LEFT) | (1 << RIGHT)
EDGES = np.linspace(0.0, 1.0, 5)
REGIMES = ("id_pdebench", "inhomogeneous_source", "contrast_1000", "mixed_neumann")
GRID_SIZE = 64
DATASET_FILENAME = "2D_DarcyFlow_beta1.0_Train.hdf5"
MANUFACTURED_NAME = "2D Piecewise-Constant Multiscale Darcy (4x4 / 8x8 Heterogeneous Blocks)"


def default_assets_dir() -> Path:
    """Resolve active assets directory (env DRWALK_DARCY_ASSETS or suite assets/)."""
    env = os.environ.get("DRWALK_DARCY_ASSETS")
    return Path(env).resolve() if env else ASSETS_DIR


def resolve_dataset_path(assets_dir: str | Path | None = None) -> Path | None:
    """Locate 2D_DarcyFlow_beta1.0_Train.hdf5 inside assets_dir or standard subdirectories."""
    root = Path(assets_dir) if assets_dir is not None else default_assets_dir()
    for cand in (root / DATASET_FILENAME, root / "data" / DATASET_FILENAME):
        if cand.is_file():
            return cand
    return None


def _immutable(values, shape: tuple[int, ...]) -> np.ndarray:
    array = np.array(values, dtype=np.float64, copy=True)
    if array.shape != shape or not np.isfinite(array).all():
        raise ValueError(f"expected finite array with shape {shape}")
    array.flags.writeable = False
    return array


@dataclass(frozen=True)
class DarcyScene:
    """Piecewise-constant variable-coefficient 2D Darcy PDE scene on [0, 1]^2."""

    is_uniform_grid: ClassVar[bool] = False
    a: np.ndarray
    x: np.ndarray | None = None
    y: np.ndarray | None = None
    beta: float = 1.0
    dirichlet_mask: int = ALL_DIRICHLET
    forcing: np.ndarray | None = None
    boundary: np.ndarray | None = None

    def __post_init__(self) -> None:
        a = np.asarray(self.a, dtype=np.float64)
        if a.ndim != 2:
            raise ValueError("permeability must be a two-dimensional array")
        if self.is_uniform_grid:
            if a.shape[0] != a.shape[1] or not 2 <= len(a) <= 128:
                raise ValueError("the uniform grid must be square with 2 to 128 cells per axis")
        elif not all(1 <= n <= 8 for n in a.shape):
            raise ValueError("the block partition must be between 1x1 and 8x8")
        if not np.isfinite(a).all() or np.any(a <= 0) or not np.isfinite(self.beta):
            raise ValueError("permeability must be positive and PDE data finite")
        if not isinstance(self.dirichlet_mask, (int, np.integer)) or not 1 <= self.dirichlet_mask <= 15:
            raise ValueError("at least one Dirichlet wall is needed for a unique solution")
        ny, nx = a.shape
        object.__setattr__(self, "a", _immutable(a, (ny, nx)))
        for name, n in (("x", nx), ("y", ny)):
            values = getattr(self, name)
            uniform = np.linspace(0.0, 1.0, n + 1)
            axis = _immutable(uniform if values is None else values, (n + 1,))
            if self.is_uniform_grid and not np.array_equal(axis, uniform):
                raise ValueError("uniform grid boundaries must be spaced by 1/G")
            if axis[0] != 0 or axis[-1] != 1 or np.any(np.diff(axis) <= 0):
                raise ValueError("block boundaries must strictly partition [0, 1]")
            object.__setattr__(self, name, axis)
        forcing = self.forcing
        if self.is_uniform_grid:
            if forcing is not None:
                raise ValueError("use source_modes to specify uniform-grid forcing")
        else:
            if forcing is None:
                forcing = np.broadcast_to((1.0,) + (0.0,) * 11, (ny, nx, 12))
            object.__setattr__(self, "forcing", _immutable(forcing, (ny, nx, 12)))
        boundary = (
            np.broadcast_to(np.zeros((4, 6)), (ny, nx, 4, 6))
            if self.boundary is None
            else _immutable(self.boundary, (ny, nx, 4, 6))
        )
        object.__setattr__(self, "boundary", boundary)

    def indices(self, x, y) -> tuple[np.ndarray, np.ndarray]:
        ix = np.clip(np.searchsorted(self.x, x, side="right") - 1, 0, len(self.x) - 2)
        iy = np.clip(np.searchsorted(self.y, y, side="right") - 1, 0, len(self.y) - 2)
        return ix, iy

    def source(self, x, y, ix=None, iy=None) -> np.ndarray:
        if ix is None:
            ix, iy = self.indices(x, y)
        c = self.forcing[iy, ix]
        s, t = x - self.x[ix], y - self.y[iy]
        p = (c[..., 6] + s * (c[..., 7] + s * c[..., 8])) * t
        p = (p + c[..., 3] + s * (c[..., 4] + s * c[..., 5])) * t
        p += c[..., 0] + s * (c[..., 1] + s * c[..., 2])
        return self.beta * (p + c[..., 9] * np.sin(c[..., 10] * x) * np.sin(c[..., 11] * y))

    def wall_value(self, wall: int, t, ix=None, iy=None) -> np.ndarray:
        if ix is None:
            fixed = int(wall in (RIGHT, TOP))
            ix, iy = self.indices(fixed, t) if wall < BOTTOM else self.indices(t, fixed)
        c = self.boundary[iy, ix, wall]
        s = t - (self.y[iy] if wall < BOTTOM else self.x[ix])
        return c[..., 0] + s * (c[..., 1] + s * c[..., 2]) + c[..., 3] * np.sin(c[..., 4] * t + c[..., 5])


@dataclass(frozen=True)
class DarcyGridScene(DarcyScene):
    """Uniform [iy, ix] permeability grid with a constant plus two analytic sine source modes."""

    is_uniform_grid: ClassVar[bool] = True
    source_modes: tuple = (1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

    def __post_init__(self) -> None:
        super().__post_init__()
        object.__setattr__(self, "source_modes", tuple(_immutable(self.source_modes, (7,))))

    def indices(self, x, y) -> tuple[np.ndarray, np.ndarray]:
        n = len(self.a)
        return tuple(np.clip(np.floor(n * np.asarray(t)).astype(int), 0, n - 1) for t in (x, y))

    def source(self, x, y, ix=None, iy=None) -> np.ndarray:
        f, b, px, py, c, qx, qy = self.source_modes
        value = np.full(np.broadcast_shapes(np.shape(x), np.shape(y)), f)
        if b:
            value += b * np.sin(px * x) * np.sin(py * y)
        if c:
            value += c * np.sin(qx * x) * np.sin(qy * y)
        return self.beta * value


def benchmark_scene(design: np.ndarray, regime: str = "id_pdebench") -> DarcyGridScene:
    """Build one of the four Sec. 5.2 Darcy shift regimes from a 64x64 binary permeability field."""
    if regime not in REGIMES:
        raise ValueError(f"unknown regime {regime!r}")
    scene = DarcyGridScene(design)
    if regime == "inhomogeneous_source":
        return replace(scene, source_modes=(1.0, 3.0, 2.0 * np.pi, np.pi, 2.0, 2.0 * np.pi, 2.0 * np.pi))
    if regime == "contrast_1000":
        return replace(scene, a=np.where(scene.a > 0.5, 10.0, 0.01))
    if regime == "mixed_neumann":
        wall = np.zeros((*scene.a.shape, 4, 6))
        wall[-1, :, TOP, 3:5] = (0.25, np.pi)
        return replace(scene, boundary=wall, dirichlet_mask=MIXED)
    return scene


@dataclass(frozen=True)
class PDEBenchSplit:
    indices: tuple[int, ...]
    permeability: np.ndarray
    pressure: np.ndarray | None = None

    def provenance(self) -> dict:
        def digest(a, dtype: str) -> str:
            return sha256(np.asarray(a, dtype=dtype).tobytes(order="C")).hexdigest()

        result = {
            "hdf5_indices": list(self.indices),
            "samples": len(self.indices),
            "indices_sha256": digest(self.indices, "<u4"),
            "permeability_sha256": digest(self.permeability, "<f4"),
        }
        if self.pressure is not None:
            result["pressure_sha256"] = digest(self.pressure, "<f4")
        return result


def isolated_high_components(a: np.ndarray) -> int:
    """Count four-connected high-permeability islands without an outer boundary face."""
    components, n = label(a > 0.5)
    outer = np.unique(np.concatenate((components[0], components[-1], components[:, 0], components[:, -1])))
    return int(n - int(np.count_nonzero(outer)))


def canonical_reference_design() -> tuple[np.ndarray, np.ndarray, tuple[np.ndarray, np.ndarray]]:
    """Load the locked canonical #202 64x64 permeability field and 25 probes from references/."""
    blob = np.load(REF_DIR / "canonical_design_202.npz")
    a = np.asarray(blob["permeability"], dtype=np.float32)
    probes = np.asarray(blob["probes"], dtype=np.float64)
    coords = (np.asarray(blob["x_coordinate"], dtype=np.float32), np.asarray(blob["y_coordinate"], dtype=np.float32))
    return a, probes, coords


def synthetic_darcy_design(n: int = GRID_SIZE, *, seed: int = 202) -> np.ndarray:
    """Generate a smooth-thresholded two-phase 64x64 permeability field (0.1 / 1.0) without HDF5."""
    rng = np.random.default_rng(seed)
    t = (np.arange(n) + 0.5) / n
    xx, yy = np.meshgrid(t, t, indexing="xy")
    field = np.zeros((n, n), dtype=np.float64)
    for kx in range(1, 5):
        for ky in range(1, 5):
            amp = rng.normal() / (kx * kx + ky * ky)
            phase = rng.uniform(0.0, 2.0 * np.pi)
            field += amp * np.sin(2.0 * np.pi * (kx * xx + ky * yy) + phase)
    return np.where(field >= 0.0, 1.0, 0.1).astype(np.float32)


@lru_cache(maxsize=4)
def pdebench_coordinates(assets_dir: str | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Return stride-2 HDF5 (x, y) coordinates (falls back to locked canonical_design_202.npz)."""
    ds_path = resolve_dataset_path(assets_dir)
    if ds_path is not None:
        import h5py

        with h5py.File(ds_path, "r") as data:
            axes = tuple(np.asarray(data[f"{axis}-coordinate"][::2], dtype=np.float32) for axis in ("x", "y"))
    else:
        _, _, axes = canonical_reference_design()
    for axis in axes:
        axis.flags.writeable = False
    return axes


@lru_cache(maxsize=4)
def design_splits(quick: bool = False, assets_dir: str | None = None) -> dict[str, PDEBenchSplit]:
    """Read official PDEBench splits and transpose HDF5 [ix, iy] -> continuous [iy, ix]."""
    ds_path = resolve_dataset_path(assets_dir)
    if ds_path is None:
        raise FileNotFoundError(
            f"PDEBench dataset '{DATASET_FILENAME}' not found in {assets_dir or default_assets_dir()}. "
            "Stage it with `python -m experiments.pdebench_darcy.assets.setup_assets --local-source <dir>` "
            "or `--download`, or run `--mode smoke` for zero-download verification."
        )
    import h5py

    groups = {
        "calibration": (0, 64 if quick else 128),
        "solver_calibration": (160, 172 if quick else 176),
        "test": (200, 212 if quick else 232),
        "hints_train": (1000, 1128 if quick else 1512),
    }
    splits: dict[str, PDEBenchSplit] = {}
    with h5py.File(ds_path, "r") as data:
        candidates = data["nu"][200:232, ::2, ::2].transpose(0, 2, 1)
        canonical = next(
            i for i, a in enumerate(candidates, 200) if 0.25 <= np.mean(a > 0.5) <= 0.75 and isolated_high_components(a) == 0
        )
        for name, (lo, hi) in groups.items():
            indices = np.arange(lo, hi)
            order = np.arange(len(indices))
            if name == "test":
                if not lo <= canonical < hi:
                    raise ValueError("canonical PDEBench index must belong to consecutive test split")
                order = np.r_[canonical - lo, order[order != canonical - lo]]
            a = np.ascontiguousarray(data["nu"][lo:hi, ::2, ::2][order].transpose(0, 2, 1))
            a.flags.writeable = False
            u = None
            if name == "test":
                u = np.ascontiguousarray(data["tensor"][lo:hi, 0, ::2, ::2][order].transpose(0, 2, 1))
                u.flags.writeable = False
            splits[name] = PDEBenchSplit(tuple(map(int, indices[order])), a, u)
    return splits


def probe_points() -> np.ndarray:
    """Sixteen separated interior probes plus nine interleaved interior probes (25 total)."""
    axes = ((0.15, 0.38, 0.62, 0.85), (0.26, 0.50, 0.74))
    return np.array([(x, y) for axis in axes for y in axis for x in axis], dtype=np.float64)


def manufactured_scene(contrast: float, mask: int = MIXED, *, x: np.ndarray = EDGES, y: np.ndarray = EDGES):
    """Exact piecewise-quadratic multiscale Darcy scene with continuous flux across all interfaces."""
    x_arr, y_arr = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    nx, ny = len(x_arr) - 1, len(y_arr) - 1
    ax = np.where(np.arange(nx) % 2, np.sqrt(contrast), 1.0)
    ay = np.where(np.arange(ny) % 2, 1.0, np.sqrt(contrast))

    def axis_polynomial(edges, material, value, slope, curve):
        width = np.diff(edges)
        coeff = np.zeros((len(width), 3))
        coeff[:, 1] = (slope + 2.0 * curve * edges[:-1]) / material
        coeff[:, 2] = curve / material
        coeff[:, 0] = value + np.r_[0.0, np.cumsum(width * (coeff[:, 1] + width * coeff[:, 2]))[:-1]]
        return coeff

    px = axis_polynomial(x_arr, ax, 0.03, 0.18, -0.12)
    py = axis_polynomial(y_arr, ay, 0.055, -0.06, 0.13)
    a = ay[:, None] * ax
    f = np.zeros((ny, nx, 3, 3))
    f[:, :, :, 0] -= 2.0 * a[..., None] * px[None, :, 2, None] * py[:, None, :]
    f[:, :, 0, :] -= 2.0 * a[..., None] * py[:, None, 2, None] * px[None, :, :]
    boundary = np.zeros((ny, nx, 4, 6))
    for wall in (LEFT, RIGHT, BOTTOM, TOP):
        normal = px if wall < BOTTOM else py
        tangent = py if wall < BOTTOM else px
        last = wall in (RIGHT, TOP)
        coeff = normal[-1 if last else 0]
        axis = x_arr if wall < BOTTOM else y_arr
        end = axis[-1] - axis[-2] if last else 0.0
        if mask & (1 << wall):
            value = coeff[0] + end * (coeff[1] + end * coeff[2])
            g = value * tangent
        else:
            material = a[:, -1 if last else 0] if wall < BOTTOM else a[-1 if last else 0]
            sign = 1 if last else -1
            g = ((sign * (coeff[1] + 2.0 * end * coeff[2])) * material)[:, None] * tangent
        if wall < BOTTOM:
            boundary[:, -1 if last else 0, wall, :3] = g
        else:
            boundary[-1 if last else 0, :, wall, :3] = g
    scene = DarcyScene(
        a,
        x_arr,
        y_arr,
        dirichlet_mask=mask,
        forcing=np.pad(f.reshape(ny, nx, 9), ((0, 0), (0, 0), (0, 3))),
        boundary=boundary,
    )

    def exact(points, ix=None, iy=None) -> np.ndarray:
        xx, yy = np.moveaxis(np.asarray(points, dtype=np.float64), -1, 0)
        if ix is None:
            ix, iy = scene.indices(xx, yy)
        s, t = xx - x_arr[ix], yy - y_arr[iy]
        return (px[ix, 0] + s * (px[ix, 1] + s * px[ix, 2])) * (py[iy, 0] + t * (py[iy, 1] + t * py[iy, 2]))

    return scene, exact


__all__ = [
    "ALL_DIRICHLET",
    "BOTTOM",
    "DATASET_FILENAME",
    "DarcyGridScene",
    "DarcyScene",
    "EDGES",
    "GRID_SIZE",
    "LEFT",
    "MANUFACTURED_NAME",
    "MIXED",
    "PDEBenchSplit",
    "REGIMES",
    "RIGHT",
    "TOP",
    "benchmark_scene",
    "canonical_reference_design",
    "default_assets_dir",
    "design_splits",
    "isolated_high_components",
    "manufactured_scene",
    "pdebench_coordinates",
    "probe_points",
    "resolve_dataset_path",
    "synthetic_darcy_design",
]
