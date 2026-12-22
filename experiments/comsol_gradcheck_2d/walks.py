"""ctypes bindings and analytical kernel/geometry checks for the 2D Walkin' Robin C++17 engines."""

from __future__ import annotations

import ctypes as ct
from functools import lru_cache
from pathlib import Path
import subprocess
import time

import numpy as np

from .problem import CPP_DIR, PI, geom, savejson


def ensure_cpp_built(*, blind: bool = False) -> Path:
    """Return path to libwost2d.dylib (or libwost2d_blind.dylib), compiling via Make if absent."""
    lib_name = "libwost2d_blind.dylib" if blind else "libwost2d.dylib"
    lib_path = CPP_DIR / lib_name
    if not lib_path.is_file():
        subprocess.run(["make", "-C", str(CPP_DIR), lib_name], check=True)
    return lib_path


@lru_cache(maxsize=2)
def load_library(*, blind: bool = False) -> ct.CDLL:
    """Load and bind the C++17 Walkin' Robin shared library."""
    lib_path = ensure_cpp_built(blind=blind)
    lib = ct.CDLL(str(lib_path))
    arr = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    lib.walk.argtypes = [ct.c_int] * 3 + [
        ct.c_uint64,
        ct.c_int,
        arr,
        arr,
        ct.c_int,
        arr,
        ct.c_double,
        arr,
        arr,
    ]
    lib.test_ball.argtypes = [ct.c_int, arr, arr, arr]
    lib.test_geometry.argtypes = [ct.c_int, arr, arr]
    for fn in (lib.walk, lib.test_ball, lib.test_geometry):
        fn.restype = None
    return lib


def run(
    xy: np.ndarray,
    n: int,
    stream: int,
    seed: int,
    c: np.ndarray,
    loads: np.ndarray | None = None,
    *,
    rr: float = 1.0,
    threads: int = 18,
    strict: bool = True,
    blind: bool = False,
) -> tuple[np.ndarray, dict]:
    """Run paired Vanilla + DR.Walk continuous 2D Walkin' Robin paths in native C++17."""
    xy_arr = np.ascontiguousarray(xy, dtype=np.float64)
    if xy_arr.ndim != 2 or xy_arr.shape[1] != 3 or len(xy_arr) == 0 or not np.isfinite(xy_arr).all():
        raise ValueError(f"Expected nonempty finite xy array with shape (Q, 3); got shape={xy_arr.shape}")
    c_arr = np.ascontiguousarray(c, dtype=np.float64)
    if loads is None:
        loads_arr = np.zeros((2, 128), dtype=np.float64)
    else:
        loads_arr = np.ascontiguousarray(loads, dtype=np.float64)
    if (
        n < 2
        or n % 2 != 0
        or threads < 1
        or not np.isfinite(rr)
        or rr <= 0.0
        or c_arr.shape != (97, 97)
        or not np.isfinite(c_arr).all()
        or loads_arr.ndim != 2
        or loads_arr.shape[0] != 2
        or loads_arr.shape[1] < 1
        or not np.isfinite(loads_arr).all()
    ):
        raise ValueError(
            f"Invalid walk FFI inputs: n={n}, threads={threads}, rr={rr}, "
            f"c={c_arr.shape}, loads={loads_arr.shape}"
        )
    lib = load_library(blind=blind)
    out = np.zeros((len(xy_arr), 16), dtype=np.float64)
    stats = np.zeros(9, dtype=np.float64)
    ts = time.perf_counter()
    lib.walk(
        len(xy_arr),
        int(n),
        int(threads),
        int(seed),
        int(stream),
        xy_arr,
        c_arr,
        int(loads_arr.shape[1]),
        loads_arr,
        float(rr),
        out,
        stats,
    )
    dt = time.perf_counter() - ts
    diag = dict(
        zip(
            "steps walls flats invalid negative overshoot vertex_sectors rho_min rho_max".split(),
            stats.tolist(),
        )
    )
    diag.update(
        queries=int(len(xy_arr)),
        N=int(n),
        walks=int(n * len(xy_arr)),
        seconds=float(dt),
        steps_per_walk=float(stats[0] / (n * len(xy_arr))),
    )
    if strict and np.any(stats[3:6]):
        raise ValueError(f"Walk diagnostic failure: {diag}")
    return out[:, :14].reshape(-1, 2, 7) / (n / 2.0), diag


def estimate(a: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """2-fold cross-fitted control variate: fit pooled within-query slope on opposite half."""
    y, y1, c, _, _, cc, yc = a.transpose(2, 0, 1)
    denom = np.maximum((cc - c * c).sum(0), 1e-30)
    beta = np.clip((yc - y1 * c).sum(0) / denom, 0.0, 1.5)[::-1]
    return y.mean(1), (y1 - c * beta).mean(1), beta


def boundary(t: np.ndarray, outer: bool = False, *, cavity: str = "3lobe") -> np.ndarray:
    """Build (len(t), 3) boundary query array [x, y, side_flag]."""
    r = np.ones_like(t) if outer else geom(t, cavity=cavity)[0]
    return np.column_stack((r * np.cos(t), r * np.sin(t), np.full_like(t, float(outer))))


def field(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Build (len(x), 3) interior query array [x, y, -1]."""
    return np.column_stack((x, y, -np.ones_like(x)))


def check_kernels(*, blind: bool = False, n_points: int = 10000, out_json: str | Path | None = None) -> dict:
    """Verify screened Poisson Green/Poisson kernels (to 50 digits) & certified safe-radius pruning."""
    import mpmath as mp
    from scipy.integrate import quad
    from scipy.special import i0, i1, k0, k1

    lib = load_library(blind=blind)
    cavity = "4lobe" if blind else "3lobe"
    mp.mp.dps = 50
    rng = np.random.default_rng(0)
    n = int(n_points)
    R = rng.uniform(0.000001, 0.625, n)
    u = rng.uniform(1e-12, 1.0, n)
    R[: min(64, n)] = np.geomspace(1e-10, 0.008, min(64, n))
    if n >= 128:
        u[64:128] = 1.0 - np.geomspace(1e-15, 1e-3, 64)
    R = np.ascontiguousarray(R, dtype=np.float64)
    u = np.ascontiguousarray(u, dtype=np.float64)
    out = np.zeros((n, 5), dtype=np.float64)
    lib.test_ball(n, R, u, out)
    r = R * u
    g = k0(2.0 * r) - k0(2.0 * R) / i0(2.0 * R) * i0(2.0 * r)
    q = 2.0 * r * (k1(2.0 * r) + k0(2.0 * R) / i0(2.0 * R) * i1(2.0 * r))
    err: dict[str, float] = dict(
        max_2pi_G=float(np.max(np.abs(out[:, 0] - g))),
        max_Q=float(np.max(np.abs(out[:, 1] - q))),
        max_Qdisk=float(np.max(np.abs(out[:, 3] - 1.0 / i0(2.0 * R)))),
    )

    sample_idx = (
        np.r_[64:128, 128:160, np.argsort(np.abs(out[:, 2] - g / (-np.log(u))))[-12:]]
        if n >= 160
        else np.arange(n)
    )
    errors = []
    for j in sample_idx:
        b = mp.mpf(float(R[j]))
        z = mp.mpf(float(u[j]))
        a_mp = b * z
        val = (mp.besselk(0, 2 * a_mp) - mp.besselk(0, 2 * b) / mp.besseli(0, 2 * b) * mp.besseli(0, 2 * a_mp)) / (
            -mp.log(z)
        )
        errors.append(abs(float(val) - float(out[j, 2])))
    err["max_G_ratio_vs_50digits"] = float(max(errors))
    err["max_flat_mass"] = float(
        max(
            abs(
                float(out[j, 4])
                - R[j]
                / PI
                * quad(
                    lambda z_val, r_val=R[j]: k0(2.0 * r_val * z_val)
                    - k0(2.0 * r_val) / i0(2.0 * r_val) * i0(2.0 * r_val * z_val),
                    0.0,
                    1.0,
                    epsabs=1e-13,
                )[0]
            )
            for j in range(min(64, n))
        )
    )

    t = rng.uniform(0.0, 2.0 * PI, n)
    r_inner = geom(t, cavity=cavity)[0]
    radius = r_inner + 0.0001 + (0.9998 - r_inner) * rng.uniform(size=n)
    xy = np.ascontiguousarray(np.column_stack((radius * np.cos(t), radius * np.sin(t))), dtype=np.float64)
    radii = np.zeros((n, 2), dtype=np.float64)
    lib.test_geometry(n, xy, radii)
    err["radius_max_abs_vs_exhaustive"] = float(np.max(np.abs(radii[:, 0] - radii[:, 1])))
    err["max_unsafe_excess"] = float(np.max(np.maximum(radii[:, 0] - radii[:, 1], 0.0)))

    report = dict(**err, random_points=n, segments_per_contour=512, cavity=cavity)
    if out_json is not None:
        savejson(out_json, report)
    if err["max_unsafe_excess"] != 0.0 or max(err.values()) >= 2e-13:
        raise AssertionError(f"Kernel/geometry accuracy check failed: {report}")
    return report


__all__ = [
    "boundary",
    "check_kernels",
    "ensure_cpp_built",
    "estimate",
    "field",
    "load_library",
    "run",
]
