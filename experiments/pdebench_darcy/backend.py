"""ctypes bindings for the native Metal & CPU 2D variable-coefficient Darcy WoSt engine."""

from __future__ import annotations

import ctypes as ct
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import subprocess
from threading import Lock

import numpy as np
from scipy.stats import t

from drwalk.cv_stats import pilot_variance_upper

from . import METAL_DIR
from .sobolev_lift import BSplineGrid2D

U = ct.c_uint32
F = ct.c_float
PTR = ct.c_void_p
LIBRARY = METAL_DIR / "libdrwalk_darcy2d.dylib"
WALK_EPS = 1e-5
INTERFACE_EPS = 1e-5
PILOT_RISK = 0.005
PILOT_SAFETY_FACTOR = 1.35
BOOTSTRAP_RESAMPLES = 400
GRID_FEATURE = 32
WALK_DTYPE = np.dtype([("base", "<f4"), ("control", "<f4"), ("steps", "<u4"), ("status", "<u4")])
SPLINE_DTYPE = np.dtype([("x", "<f4"), ("y", "<f4"), ("ix", "<u4"), ("iy", "<u4")])


class Problem(ct.Structure):
    _fields_ = [
        ("x", F * 9),
        ("y", F * 9),
        ("a", F * 64),
        ("forcing", F * (64 * 12)),
        ("wall", F * (64 * 4 * 6)),
        ("beta", F),
        ("eps", F),
        ("eps_interface", F),
        ("mx", U),
        ("my", U),
        ("dirichlet_mask", U),
        ("max_steps", U),
        ("sx", U),
        ("sy", U),
        ("features", U),
    ]


class Batch(ct.Structure):
    _fields_ = [(name, U) for name in ("queries", "walks", "seed_lo", "seed_hi", "stream", "first_walk")]


class StencilView(ct.Structure):
    _fields_ = [(name, PTR) for name in ("east", "west", "north", "south", "diag", "inverse")] + [("n", ct.c_int)]


def ensure_metal_built() -> Path:
    """Return path to libdrwalk_darcy2d.dylib, compiling via Make if absent."""
    if not LIBRARY.is_file():
        subprocess.run(["make", "-C", str(METAL_DIR), "all"], check=True)
    return LIBRARY


@lru_cache(maxsize=1)
def _library() -> ct.CDLL:
    lib = ct.CDLL(str(ensure_metal_built()))
    signatures = {
        "darcy_last_error": (ct.c_char_p, []),
        "darcy_device": (ct.c_int, [PTR, U, ct.POINTER(U), ct.POINTER(U)]),
        "darcy_philox_words": (ct.c_int, [PTR, U, PTR, ct.c_int]),
        "darcy_cpu_walks": (ct.c_int, [ct.POINTER(Problem), PTR, PTR, ct.POINTER(Batch), PTR]),
        "darcy_cpu_grid_walks": (ct.c_int, [ct.POINTER(Problem), PTR, PTR, PTR, ct.POINTER(Batch), PTR]),
        "darcy_grid_geometry": (ct.c_int, [U, U, PTR, PTR, PTR]),
        "darcy_metal_walks": (ct.c_int, [ct.POINTER(Problem), PTR, PTR, ct.POINTER(Batch), PTR]),
        "darcy_prepare": (PTR, [ct.POINTER(Problem), PTR, PTR, U]),
        "darcy_prepare_grid": (PTR, [ct.POINTER(Problem), PTR, PTR, PTR, U]),
        "darcy_release": (None, [PTR]),
        "darcy_run_prepared": (ct.c_int, [PTR, ct.POINTER(Batch), PTR, ct.POINTER(ct.c_double), ct.POINTER(U)]),
        "darcy_spline_eval": (ct.c_int, [ct.POINTER(Problem), PTR, PTR, U, PTR]),
        "darcy_sor": (None, [ct.POINTER(StencilView), PTR, PTR, ct.c_int, ct.c_double, ct.c_int]),
        "darcy_stencil_product": (None, [ct.POINTER(StencilView), PTR, PTR]),
        "darcy_mg_apply": (None, [ct.POINTER(StencilView), ct.c_int, ct.c_int, ct.c_int, PTR, PTR, PTR, PTR]),
    }
    for name, (result, arguments) in signatures.items():
        function = getattr(lib, name)
        function.restype, function.argtypes = result, arguments
    return lib


def _check(status: int) -> None:
    if status:
        err = _library().darcy_last_error()
        raise RuntimeError(err.decode() if err else "Unknown Metal Darcy backend error")


def metal_device_info() -> dict:
    """Query active Apple Metal GPU device capabilities."""
    name, mem, width = ct.create_string_buffer(256), U(), U()
    _check(_library().darcy_device(name, len(name), ct.byref(mem), ct.byref(width)))
    return {
        "name": name.value.decode(),
        "threadgroup_memory_bytes": int(mem.value),
        "simd_width": int(width.value),
        "fast_math": True,
        "fp_contract": True,
    }


def metal_available() -> bool:
    """Return True if an Apple Metal GPU device is accessible in the current environment."""
    try:
        info = metal_device_info()
        return bool(info.get("name"))
    except Exception:
        return False


def _point_array(points) -> np.ndarray:
    a = np.ascontiguousarray(points, dtype=np.float32)
    if a.ndim != 2 or a.shape[1] != 2 or len(a) == 0 or not np.isfinite(a).all() or np.any((a < 0) | (a > 1)):
        raise ValueError("points must be a nonempty array of positions in the closed unit square")
    return a


def _pack_spline(scene, coefficients: np.ndarray, sx: int, sy: int) -> np.ndarray:
    c = coefficients.astype(np.float64)
    scale_x = 0.5 * sx * scene.a / np.diff(scene.x)
    scale_y = 0.5 * sy * scene.a / np.diff(scene.y)[:, None]
    left = scale_x[..., None] * (c[..., 0] - c[..., 2])
    right = scale_x[..., None] * (c[..., -1] - c[..., -3])
    bottom = scale_y[..., None] * (c[..., 0, :] - c[..., 2, :])
    top = scale_y[..., None] * (c[..., -1, :] - c[..., -3, :])
    right[:, :-1] += left[:, 1:]
    left[:, 1:] = right[:, :-1]
    top[:-1] += bottom[1:]
    bottom[1:] = top[:-1]
    faces = np.concatenate((left, right, bottom, top), axis=-1, dtype=np.float32)
    return np.concatenate((coefficients.ravel(), faces.ravel()))


@dataclass(frozen=True)
class GridGeometry:
    n: int
    data: np.ndarray

    @property
    def k_box(self) -> np.ndarray:
        n = self.n
        return self.data[n * n : 2 * n * n].view(np.uint32).reshape(n, n)

    @property
    def vtx_r(self) -> np.ndarray:
        n = self.n
        return self.data[2 * n * n : 2 * n * n + (n + 1) ** 2].reshape(n + 1, n + 1)

    @property
    def vedge(self) -> np.ndarray:
        n = self.n
        offset = 2 * n * n + (n + 1) ** 2
        return self.data[offset : offset + 4 * n * (n - 1)].reshape(n, n - 1, 4)

    @property
    def hedge(self) -> np.ndarray:
        n = self.n
        offset = 2 * n * n + (n + 1) ** 2 + 4 * n * (n - 1)
        return self.data[offset : offset + 4 * n * (n - 1)].reshape(n - 1, n, 4)


def _grid_walls(scene) -> np.ndarray:
    g = scene.boundary
    return np.asarray((g[:, 0, 0], g[:, -1, 1], g[0, :, 2], g[-1, :, 3]), dtype=np.float32)


def grid_geometry(scene) -> GridGeometry:
    """Build uniform-grid acceleration tables in native host code."""
    if not scene.is_uniform_grid:
        raise ValueError("grid geometry requires a uniform Darcy scene")
    n = len(scene.a)
    a = np.ascontiguousarray(scene.a, dtype=np.float32)
    if not np.isfinite(a).all() or np.any(a <= 0):
        raise ValueError("uniform-grid permeability must be positive and finite in FP32")
    walls = _grid_walls(scene)
    clearance = 2 * n * n + (n + 1) ** 2 + 8 * n * (n - 1) + 24 * n
    size = clearance + 1 + 12 * n + 3 * (4 - scene.dirichlet_mask.bit_count()) * n * (n - 1)
    data = np.empty(size, dtype=np.float32)
    _check(_library().darcy_grid_geometry(n, scene.dirichlet_mask, a.ctypes.data, walls.ctypes.data, data.ctypes.data))
    data = data[: int(data[clearance])]
    data.flags.writeable = False
    return GridGeometry(n, data)


def _problem(scene, spline, eps: float, eps_interface: float, max_steps: int) -> tuple[Problem, np.ndarray]:
    p = Problem()
    if not (np.isfinite(eps) and np.isfinite(eps_interface) and eps >= 2**-24 and eps_interface >= 2**-24):
        raise ValueError("FP32 walk tolerances must be finite and at least 2^-24")
    if min(np.min(np.diff(scene.x)), np.min(np.diff(scene.y))) <= 4 * max(eps, eps_interface):
        raise ValueError("blocks are too narrow for the requested snap tolerances")
    if not isinstance(max_steps, (int, np.integer)) or not 1 <= max_steps < 2**32 - 1:
        raise ValueError("invalid walk step limit")
    p.beta, p.eps, p.eps_interface = scene.beta, eps, eps_interface
    p.my, p.mx = scene.a.shape
    p.dirichlet_mask, p.max_steps = scene.dirichlet_mask, max_steps
    features = 16 if scene.dirichlet_mask == 15 else 0
    coefficients = np.zeros(1, dtype=np.float32)
    if scene.is_uniform_grid:
        p.forcing[:7] = scene.source_modes
        features |= GRID_FEATURE
        features |= 4 if scene.source_modes[1] == scene.source_modes[4] == 0.0 else 0
        features |= 8 if not np.any(_grid_walls(scene)) else 0
        if spline is not None:
            if not isinstance(spline, BSplineGrid2D):
                raise ValueError("uniform-grid walks require a global BSplineGrid2D")
            p.sx, p.sy = spline.intervals
            coefficients = np.ascontiguousarray(spline.coefficients, dtype=np.float32)
            if (p.sx, p.sy) != (p.mx, p.my) or not np.isfinite(coefficients).all():
                raise ValueError("incompatible uniform-grid spline coefficients")
            features |= 3
        p.features = features
        return p, coefficients

    p.x[: len(scene.x)], p.y[: len(scene.y)] = scene.x, scene.y
    p.a[: scene.a.size] = scene.a.ravel()
    p.forcing[: scene.forcing.size] = scene.forcing.ravel()
    p.wall[: scene.boundary.size] = scene.boundary.ravel()
    features |= 4 if (not np.any(scene.forcing[..., 1:]) and np.all(scene.forcing[..., 0] == scene.forcing[0, 0, 0])) else 0
    features |= 8 if not np.any(scene.boundary) else 0
    if spline is not None:
        if not np.array_equal(spline.x, scene.x) or not np.array_equal(spline.y, scene.y):
            raise ValueError("spline and scene must share the exact material partition")
        p.sx, p.sy = spline.intervals
        features |= 3 if spline.continuous else 1
        coefficients = np.ascontiguousarray(spline.coefficients, dtype=np.float32)
        if coefficients.shape != (*scene.a.shape, p.sy + 3, p.sx + 3) or not np.isfinite(coefficients).all():
            raise ValueError("incompatible spline coefficients")
        coefficients = _pack_spline(scene, coefficients, p.sx, p.sy)
    p.features = features
    return p, coefficients


def _batch(n: int, walks: int, seed: int, stream: int, first_walk: int) -> Batch:
    if any(not isinstance(v, (int, np.integer)) for v in (walks, seed, stream, first_walk)):
        raise ValueError("walk indexing and seed must be integer")
    if not (1 <= walks and n * walks < 2**32 and 0 <= seed < 2**64 and 0 <= stream < 2**31 and 0 <= first_walk <= 2**32 - walks):
        raise ValueError("walk stream, seed, or size outside supported range")
    seed_i = int(seed)
    return Batch(n, walks, seed_i & 0xFFFFFFFF, seed_i >> 32, stream, first_walk)


def philox_words(inputs, *, gpu: bool = True) -> np.ndarray:
    """Evaluate Philox4x32-10 words on Metal GPU or CPU reference."""
    data = np.ascontiguousarray(inputs, dtype=np.uint32)
    if data.ndim != 2 or data.shape[1] != 6 or not 1 <= len(data) < 2**32:
        raise ValueError("expected rows of four Philox counter and two key words")
    out = np.empty((len(data), 4), dtype=np.uint32)
    _check(_library().darcy_philox_words(data.ctypes.data, len(data), out.ctypes.data, int(gpu)))
    return out


@dataclass(frozen=True)
class WalkBatch:
    samples: np.ndarray
    gpu_seconds: float | None = None
    resubmitted: int = 0

    @property
    def Y_base(self) -> np.ndarray:
        return self.samples["base"]

    @property
    def C_u(self) -> np.ndarray:
        return self.samples["control"]

    @property
    def steps(self) -> np.ndarray:
        return self.samples["steps"]

    @property
    def status(self) -> np.ndarray:
        return self.samples["status"]


def _walks(gpu: bool, scene, points, n_walks: int, spline, seed: int, stream: int, first_walk: int, eps: float, eps_interface: float, max_steps: int) -> WalkBatch:
    if scene.is_uniform_grid and gpu:
        with PreparedDarcyWalks(scene, points, spline, eps=eps, eps_interface=eps_interface, max_steps=max_steps) as prepared:
            return prepared.run(n_walks, seed=seed, stream=stream, first_walk=first_walk)
    problem, coeff = _problem(scene, spline, eps, eps_interface, max_steps)
    pts = _point_array(points)
    batch = _batch(len(pts), n_walks, seed, stream, first_walk)
    out = np.empty((len(pts), n_walks), dtype=WALK_DTYPE)
    if scene.is_uniform_grid:
        grid = grid_geometry(scene)
        _check(_library().darcy_cpu_grid_walks(ct.byref(problem), pts.ctypes.data, coeff.ctypes.data, grid.data.ctypes.data, ct.byref(batch), out.ctypes.data))
        return WalkBatch(out)
    function = _library().darcy_metal_walks if gpu else _library().darcy_cpu_walks
    _check(function(ct.byref(problem), pts.ctypes.data, coeff.ctypes.data, ct.byref(batch), out.ctypes.data))
    return WalkBatch(out)


def metal_walks(
    scene,
    points,
    n_walks: int,
    spline=None,
    *,
    seed: int = 0,
    stream: int = 0,
    first_walk: int = 0,
    eps: float = WALK_EPS,
    eps_interface: float = INTERFACE_EPS,
    max_steps: int = 32768,
) -> WalkBatch:
    return _walks(True, scene, points, n_walks, spline, seed, stream, first_walk, eps, eps_interface, max_steps)


def cpu_walks(
    scene,
    points,
    n_walks: int,
    spline=None,
    *,
    seed: int = 0,
    stream: int = 0,
    first_walk: int = 0,
    eps: float = WALK_EPS,
    eps_interface: float = INTERFACE_EPS,
    max_steps: int = 32768,
) -> WalkBatch:
    return _walks(False, scene, points, n_walks, spline, seed, stream, first_walk, eps, eps_interface, max_steps)


class PreparedDarcyWalks:
    """Own Metal scene buffers explicitly; a fresh instance charges all uploads."""

    def __init__(
        self,
        scene,
        points,
        spline=None,
        *,
        eps: float = WALK_EPS,
        eps_interface: float = INTERFACE_EPS,
        max_steps: int = 32768,
        geometry: GridGeometry | None = None,
    ) -> None:
        self._lock = Lock()
        problem, coeff = _problem(scene, spline, eps, eps_interface, max_steps)
        pts = _point_array(points)
        self.n = len(pts)
        if scene.is_uniform_grid:
            grid = grid_geometry(scene) if geometry is None else geometry
            if grid.n != problem.mx:
                raise ValueError("geometry size does not match the scene")
            self._p = _library().darcy_prepare_grid(ct.byref(problem), pts.ctypes.data, coeff.ctypes.data, grid.data.ctypes.data, self.n)
        else:
            self._p = _library().darcy_prepare(ct.byref(problem), pts.ctypes.data, coeff.ctypes.data, self.n)
        _check(not self._p)

    def run(self, n_walks: int, *, seed: int = 0, stream: int = 0, first_walk: int = 0) -> WalkBatch:
        batch = _batch(self.n, n_walks, seed, stream, first_walk)
        out = np.empty((self.n, n_walks), dtype=WALK_DTYPE)
        duration, resubmitted = ct.c_double(), U()
        with self._lock:
            if not self._p:
                raise RuntimeError("prepared Darcy scene is closed")
            _check(_library().darcy_run_prepared(self._p, ct.byref(batch), out.ctypes.data, ct.byref(duration), ct.byref(resubmitted)))
        return WalkBatch(out, float(duration.value), int(resubmitted.value))

    def close(self) -> None:
        with self._lock:
            if getattr(self, "_p", None):
                _library().darcy_release(self._p)
                self._p = None

    def __enter__(self) -> PreparedDarcyWalks:
        return self

    def __exit__(self, *_) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()


def metal_spline_eval(scene, spline, points, blocks=None) -> np.ndarray:
    coords = _point_array(points)
    p, coefficients = _problem(scene, spline, WALK_EPS, INTERFACE_EPS, 32768)
    query = np.empty(len(coords), SPLINE_DTYPE)
    query["x"], query["y"] = coords.T
    ix, iy = scene.indices(*coords.T) if blocks is None else np.asarray(blocks).T
    if np.any((ix < 0) | (ix >= p.mx) | (iy < 0) | (iy >= p.my)):
        raise ValueError("invalid spline block index")
    query["ix"], query["iy"] = ix, iy
    out = np.empty((len(coords), 4), dtype=np.float32)
    _check(_library().darcy_spline_eval(ct.byref(p), coefficients.ctypes.data, query.ctypes.data, len(query), out.ctypes.data))
    return out


@lru_cache(maxsize=128)
def _variance_t_quantile(n: int, risk: float) -> float:
    return float(t.isf(risk, n - 1))


def heavy_tail_pilot_variance_upper(
    samples: np.ndarray,
    risk: float = PILOT_RISK,
    safety_factor: float = PILOT_SAFETY_FACTOR,
    seed: int = 0,
) -> np.ndarray:
    """Calibrate a heavy-tail variance upper estimate on independent pilot walks."""
    pilot = np.asarray(samples, dtype=np.float64)
    chi_upper = pilot_variance_upper(pilot, risk=risk, safety_factor=safety_factor)
    n = pilot.shape[-1]
    squared = (pilot - pilot.mean(axis=-1, keepdims=True)) ** 2
    variance = squared.sum(axis=-1) / (n - 1)
    var_squared = squared.var(axis=-1, ddof=1)
    fourth_upper = variance + _variance_t_quantile(n, risk) * np.sqrt(var_squared / n)
    rng = np.random.Generator(np.random.Philox(seed))
    indices = rng.integers(0, n, size=(BOOTSTRAP_RESAMPLES, n), dtype=np.int64)
    indices += n * np.arange(BOOTSTRAP_RESAMPLES)[:, None]
    counts = np.bincount(indices.ravel(), minlength=BOOTSTRAP_RESAMPLES * n)
    weights = counts.reshape(BOOTSTRAP_RESAMPLES, n).astype(np.float64) / (n - 1)
    replicates = squared.reshape(-1, n) @ weights.T
    bootstrap = np.quantile(replicates, 1.0 - risk, axis=-1).reshape(variance.shape)
    second = squared.mean(axis=-1)
    kurtosis = np.divide((squared * squared).mean(axis=-1), second * second, out=np.zeros_like(second), where=second > 0)
    inflate = safety_factor * (1.0 + 0.18 * np.log1p(np.maximum(0.0, kurtosis - 6.0)))
    return np.maximum(np.maximum(chi_upper, fourth_upper), bootstrap * inflate)


__all__ = [
    "BOOTSTRAP_RESAMPLES",
    "GridGeometry",
    "INTERFACE_EPS",
    "LIBRARY",
    "PILOT_RISK",
    "PILOT_SAFETY_FACTOR",
    "PreparedDarcyWalks",
    "StencilView",
    "WALK_EPS",
    "WalkBatch",
    "cpu_walks",
    "ensure_metal_built",
    "grid_geometry",
    "heavy_tail_pilot_variance_upper",
    "metal_available",
    "metal_device_info",
    "metal_spline_eval",
    "metal_walks",
    "philox_words",
]
