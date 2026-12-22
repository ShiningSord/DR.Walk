"""Python ctypes interface to the multi-threaded C++17 Track 2 equal-engine solver."""

from __future__ import annotations

import ctypes
from functools import lru_cache
import os
from pathlib import Path
import subprocess
import numpy as np

from .coarse_fvm_prior import CoarseFVM2DPrior, Spline2D
from .coarse_harmonic_prior import CoarseHarmonic2DPrior, HarmonicPrior2D
from .fish_geometry import SmoothContour2D


_DIR = Path(__file__).resolve().parent
_LIB_PATH = _DIR / "cpp" / "libtrack2_fish.dylib"
_DEFAULT_THREADS = min(16, max(1, os.cpu_count() or 8))

_c_double_p = ctypes.POINTER(ctypes.c_double)
_c_int = ctypes.c_int
_c_double = ctypes.c_double
_c_uint32 = ctypes.c_uint32


def ensure_lib_built() -> Path:
    """Ensure cpp/libtrack2_fish.dylib is compiled, building via make if absent."""
    if not _LIB_PATH.exists():
        subprocess.run(["make", "-C", str(_LIB_PATH.parent), "all"], check=True)
    return _LIB_PATH


@lru_cache(maxsize=1)
def _load_lib() -> ctypes.CDLL:
    path = ensure_lib_built()
    lib = ctypes.CDLL(str(path))

    lib.t2_eval_primal_probes.argtypes = [
        _c_double_p, _c_int,
        _c_double_p, _c_int,
        _c_double, _c_double,
        _c_double_p, _c_int, _c_double, _c_double, _c_double,
        _c_int,
        _c_uint32, _c_uint32, _c_uint32,
        _c_int,
        _c_double_p, _c_double_p,
    ]
    lib.t2_eval_primal_probes.restype = None

    lib.t2_drwalk_no_prior_grad.argtypes = [
        _c_double_p, _c_int,
        _c_double_p, _c_int,
        _c_double_p, _c_double_p, _c_int,
        _c_double, _c_double,
        _c_double,
        _c_int, _c_int,
        _c_uint32, _c_uint32,
        _c_int,
        _c_double_p, _c_double_p, _c_double_p,
    ]
    lib.t2_drwalk_no_prior_grad.restype = None

    lib.t2_drwalk_prior_grad.argtypes = [
        _c_double_p, _c_int,
        _c_double_p, _c_int,
        _c_double_p, _c_double_p, _c_int,
        _c_double, _c_double,
        _c_double_p, _c_int, _c_double, _c_double, _c_double,
        _c_double_p,
        _c_double,
        _c_int, _c_int,
        _c_uint32, _c_uint32,
        _c_int,
        _c_double_p, _c_double_p, _c_double_p,
    ]
    lib.t2_drwalk_prior_grad.restype = None

    lib.t2_dwost_grad.argtypes = [
        _c_double_p, _c_int,
        _c_double_p, _c_double_p, _c_int,
        _c_double_p, _c_double_p, _c_int,
        _c_double, _c_double,
        _c_double, _c_double, _c_double, _c_double,
        _c_int, _c_int, _c_int,
        _c_uint32, _c_uint32,
        _c_int,
        _c_double_p, _c_double_p, _c_double_p,
    ]
    lib.t2_dwost_grad.restype = None

    lib.t2_eval_primal_probes_mfs.argtypes = [
        _c_double_p, _c_int,
        _c_double_p, _c_int,
        _c_double, _c_double,
        _c_double_p, _c_double_p, _c_int,
        _c_int,
        _c_uint32, _c_uint32, _c_uint32,
        _c_int,
        _c_double_p, _c_double_p,
    ]
    lib.t2_eval_primal_probes_mfs.restype = None

    lib.t2_drwalk_mfs_prior_grad.argtypes = [
        _c_double_p, _c_int,
        _c_double_p, _c_int,
        _c_double_p, _c_double_p, _c_int,
        _c_double, _c_double,
        _c_double_p, _c_double_p, _c_double_p, _c_int,
        _c_double,
        _c_int, _c_int,
        _c_uint32, _c_uint32,
        _c_int,
        _c_double_p, _c_double_p, _c_double_p,
    ]
    lib.t2_drwalk_mfs_prior_grad.restype = None
    return lib




def _as_c64(arr: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(arr, dtype=np.float64)


def _validate_points_2d(arr: np.ndarray, name: str, *, min_rows: int = 1) -> np.ndarray:
    out = _as_c64(arr)
    if out.ndim != 2 or out.shape[1] != 2 or len(out) < min_rows or not np.isfinite(out).all():
        raise ValueError(f"Expected finite 2D array '{name}' with shape (>={min_rows}, 2), got {out.shape}")
    return out


def _validate_matrix(arr: np.ndarray, name: str, expected_cols: int) -> np.ndarray:
    out = _as_c64(arr)
    if out.ndim != 2 or out.shape[0] < 1 or out.shape[1] != expected_cols or not np.isfinite(out).all():
        raise ValueError(f"Expected finite 2D array '{name}' with shape (>=1, {expected_cols}), got {out.shape}")
    return out


def _validate_positive_int(val: int, name: str) -> int:
    iv = int(val)
    if iv < 1:
        raise ValueError(f"{name} must be >= 1, got {val}")
    return iv


def _validate_spline2d(spline: Spline2D) -> np.ndarray:
    sp_c = _as_c64(spline.coeffs)
    expected = (int(spline.n) + 3, int(spline.n) + 3)
    if sp_c.shape != expected or not np.isfinite(sp_c).all():
        raise ValueError(f"Expected finite Spline2D coeffs with shape {expected}, got {sp_c.shape}")
    return sp_c


def _validate_mfs(poles: np.ndarray, coeffs: np.ndarray, name: str = "coeffs") -> tuple[np.ndarray, np.ndarray]:
    p = _validate_points_2d(poles, "poles", min_rows=1)
    c = _as_c64(coeffs)
    if c.ndim != 1 or len(c) != len(p) + 1 or not np.isfinite(c).all():
        raise ValueError(f"Expected finite MFS {name} of length {len(p) + 1}, got shape {c.shape}")
    return p, c


def _ptr(arr: np.ndarray | None):
    if arr is None:
        return _c_double_p()
    return arr.ctypes.data_as(_c_double_p)


def eval_primal_probes(
    contour: SmoothContour2D,
    probes: np.ndarray,
    dir_vec: tuple[float, float],
    *,
    n_walks: int = 1024,
    spline: Spline2D | None = None,
    seed: int = 12345,
    stream: int = 0,
    n_threads: int = _DEFAULT_THREADS,
) -> tuple[np.ndarray, np.ndarray]:
    """Stream 0: Estimate u(probes) via WoSt (raw or residual-lifted with Spline2D)."""
    pts = _validate_points_2d(contour.pts, "contour.pts", min_rows=3)
    prb = _validate_points_2d(probes, "probes", min_rows=1)
    _validate_positive_int(n_walks, "n_walks")
    _validate_positive_int(n_threads, "n_threads")
    n_seg = len(pts)
    n_p = len(prb)
    out_mean = np.empty(n_p, dtype=np.float64)
    out_var = np.empty(n_p, dtype=np.float64)

    if spline is not None:
        sp_c = _validate_spline2d(spline)
        sp_ptr = _ptr(sp_c)
        sp_n, sp_xm, sp_ym, sp_ih = spline.n, spline.x_min, spline.y_min, spline.inv_h
    else:
        sp_ptr = _c_double_p()
        sp_n, sp_xm, sp_ym, sp_ih = 0, 0.0, 0.0, 1.0

    _load_lib().t2_eval_primal_probes(
        _ptr(pts), n_seg,
        _ptr(prb), n_p,
        float(dir_vec[0]), float(dir_vec[1]),
        sp_ptr, sp_n, float(sp_xm), float(sp_ym), float(sp_ih),
        int(n_walks),
        int(seed & 0xFFFFFFFF), int((seed >> 32) & 0xFFFFFFFF), int(stream),
        int(n_threads),
        _ptr(out_mean), _ptr(out_var),
    )
    return out_mean, out_var


def step_dwost(
    contour: SmoothContour2D,
    probes: np.ndarray,
    u_target: np.ndarray,
    dir_vecs: list[tuple[float, float]],
    *,
    walks_probe: int = 1024,
    walks_grad: int = 64,
    walks_d2n: int = 64,
    walks_pass2: int = 256,
    rho_max: float = 1.0,
    eps_dwost: float = 0.005,
    phi_min_d2n: float = 0.06,
    phi_min_dir: float = 0.05,
    seed: int = 12345,
    n_threads: int = _DEFAULT_THREADS,
    return_cache: bool = False,
) -> tuple[np.ndarray, dict]:
    """One full unbiased DWoSt (Yu '25) gradient step across all illuminations."""
    pts = _validate_points_2d(contour.pts, "contour.pts", min_rows=3)
    prb = _validate_points_2d(probes, "probes", min_rows=1)
    n_seg = len(pts)
    V_pm = _validate_matrix(contour.V_obj_mid, "contour.V_obj_mid", n_seg)
    dV_pm = _validate_matrix(contour.dV_ds_mid, "contour.dV_ds_mid", n_seg)
    if V_pm.shape != dV_pm.shape:
        raise ValueError(f"V_obj_mid shape {V_pm.shape} != dV_ds_mid shape {dV_pm.shape}")
    _validate_positive_int(walks_grad, "walks_grad")
    _validate_positive_int(walks_d2n, "walks_d2n")
    _validate_positive_int(walks_pass2, "walks_pass2")
    _validate_positive_int(n_threads, "n_threads")
    n_dof = V_pm.shape[0]
    n_p = len(prb)

    grad_tot = np.zeros(n_dof, dtype=np.float64)
    info = {}
    for m, dv in enumerate(dir_vecs):
        s_m = int(seed + 10007 * m)
        u_hat, _ = eval_primal_probes(
            contour, prb, dv, n_walks=walks_probe, spline=None,
            seed=s_m, stream=10, n_threads=n_threads,
        )
        e_hat = _as_c64(u_hat - u_target[m])
        g_m = np.zeros(n_dof, dtype=np.float64)
        dsu = np.empty(n_seg, dtype=np.float64) if return_cache else None
        d2n = np.empty(n_seg, dtype=np.float64) if return_cache else None
        _load_lib().t2_dwost_grad(
            _ptr(pts), n_seg,
            _ptr(V_pm), _ptr(dV_pm), n_dof,
            _ptr(prb), _ptr(e_hat), n_p,
            float(dv[0]), float(dv[1]),
            float(rho_max), float(eps_dwost), float(phi_min_d2n), float(phi_min_dir),
            int(walks_grad), int(walks_d2n), int(walks_pass2),
            int(s_m & 0xFFFFFFFF), int((s_m >> 32) & 0xFFFFFFFF),
            int(n_threads),
            _ptr(g_m), _ptr(dsu), _ptr(d2n),
        )
        grad_tot += g_m
        if return_cache and m == 0:
            info["dsu"] = dsu
            info["d2n"] = d2n
            info["e_hat"] = e_hat
    return grad_tot, info


def step_drwalk_no_prior(
    contour: SmoothContour2D,
    probes: np.ndarray,
    u_target: np.ndarray,
    dir_vecs: list[tuple[float, float]],
    *,
    walks_probe: int = 1024,
    walks_u: int = 128,
    walks_lam: int = 128,
    delta_s: float = 0.005,
    seed: int = 12345,
    n_threads: int = _DEFAULT_THREADS,
    return_cache: bool = False,
) -> tuple[np.ndarray, dict]:
    """One full unbiased DR.Walk w/o prior (Eq. 14) gradient step across all illuminations."""
    pts = _validate_points_2d(contour.pts, "contour.pts", min_rows=3)
    prb = _validate_points_2d(probes, "probes", min_rows=1)
    n_seg = len(pts)
    V_pm = _validate_matrix(contour.V_obj_mid, "contour.V_obj_mid", n_seg)
    _validate_positive_int(walks_u, "walks_u")
    _validate_positive_int(walks_lam, "walks_lam")
    _validate_positive_int(n_threads, "n_threads")
    n_dof = V_pm.shape[0]
    n_p = len(prb)

    grad_tot = np.zeros(n_dof, dtype=np.float64)
    info = {}
    for m, dv in enumerate(dir_vecs):
        s_m = int(seed + 10007 * m)
        u_hat, _ = eval_primal_probes(
            contour, prb, dv, n_walks=walks_probe, spline=None,
            seed=s_m, stream=10, n_threads=n_threads,
        )
        e_hat = _as_c64(u_hat - u_target[m])
        g_m = np.zeros(n_dof, dtype=np.float64)
        dsu = np.empty(n_seg, dtype=np.float64) if return_cache else None
        dsl = np.empty(n_seg, dtype=np.float64) if return_cache else None
        _load_lib().t2_drwalk_no_prior_grad(
            _ptr(pts), n_seg,
            _ptr(V_pm), n_dof,
            _ptr(prb), _ptr(e_hat), n_p,
            float(dv[0]), float(dv[1]),
            float(delta_s),
            int(walks_u), int(walks_lam),
            int(s_m & 0xFFFFFFFF), int((s_m >> 32) & 0xFFFFFFFF),
            int(n_threads),
            _ptr(g_m), _ptr(dsu), _ptr(dsl),
        )
        grad_tot += g_m
        if return_cache and m == 0:
            info["dsu"] = dsu
            info["dslam"] = dsl
            info["e_hat"] = e_hat
    return grad_tot, info


def step_drwalk_prior(
    contour: SmoothContour2D,
    probes: np.ndarray,
    u_target: np.ndarray,
    dir_vecs: list[tuple[float, float]],
    *,
    grid_n: int = 40,
    walks_probe: int = 256,
    walks_u: int = 32,
    walks_lam: int = 32,
    delta_s: float = 0.005,
    seed: int = 12345,
    n_threads: int = _DEFAULT_THREADS,
    fvm_op: CoarseFVM2DPrior | None = None,
    return_cache: bool = False,
) -> tuple[np.ndarray, dict]:
    """One full unbiased DR.Walk + FVM Prior (Eq. 14 + C^2 cubic B-spline residual lifting) step."""
    pts = _validate_points_2d(contour.pts, "contour.pts", min_rows=3)
    prb = _validate_points_2d(probes, "probes", min_rows=1)
    n_seg = len(pts)
    V_pm = _validate_matrix(contour.V_obj_mid, "contour.V_obj_mid", n_seg)
    _validate_positive_int(walks_u, "walks_u")
    _validate_positive_int(walks_lam, "walks_lam")
    _validate_positive_int(n_threads, "n_threads")
    n_dof = V_pm.shape[0]
    n_p = len(prb)

    op = fvm_op if fvm_op is not None else CoarseFVM2DPrior(contour, grid_n=grid_n)
    grad_tot = np.zeros(n_dof, dtype=np.float64)
    info = {}
    for m, dv in enumerate(dir_vecs):
        s_m = int(seed + 10007 * m)
        sp_u = op.solve_primal(dv)
        u_hat, _ = eval_primal_probes(
            contour, prb, dv, n_walks=walks_probe, spline=sp_u,
            seed=s_m, stream=10, n_threads=n_threads,
        )
        e_hat = _as_c64(u_hat - u_target[m])
        sp_l = op.solve_adjoint_reg(prb, e_hat)

        g_m = np.zeros(n_dof, dtype=np.float64)
        dsu = np.empty(n_seg, dtype=np.float64) if return_cache else None
        dsl = np.empty(n_seg, dtype=np.float64) if return_cache else None
        sp_u_c = _validate_spline2d(sp_u)
        sp_l_c = _validate_spline2d(sp_l)
        if sp_u.n != sp_l.n:
            raise ValueError(f"Primal/adjoint spline grid mismatch: {sp_u.n} vs {sp_l.n}")
        _load_lib().t2_drwalk_prior_grad(
            _ptr(pts), n_seg,
            _ptr(V_pm), n_dof,
            _ptr(prb), _ptr(e_hat), n_p,
            float(dv[0]), float(dv[1]),
            _ptr(sp_u_c), sp_u.n, sp_u.x_min, sp_u.y_min, sp_u.inv_h,
            _ptr(sp_l_c),
            float(delta_s),
            int(walks_u), int(walks_lam),
            int(s_m & 0xFFFFFFFF), int((s_m >> 32) & 0xFFFFFFFF),
            int(n_threads),
            _ptr(g_m), _ptr(dsu), _ptr(dsl),
        )
        grad_tot += g_m
        if return_cache and m == 0:
            info["dsu"] = dsu
            info["dslam"] = dsl
            info["e_hat"] = e_hat
    return grad_tot, info


def eval_primal_probes_mfs(
    contour: SmoothContour2D,
    probes: np.ndarray,
    dir_vec: tuple[float, float],
    hp: HarmonicPrior2D,
    *,
    n_walks: int = 1024,
    seed: int = 12345,
    stream: int = 0,
    n_threads: int = _DEFAULT_THREADS,
) -> tuple[np.ndarray, np.ndarray]:
    """Stream 0 with coarse harmonic MFS prior (exact cross-fitted CV)."""
    pts = _validate_points_2d(contour.pts, "contour.pts", min_rows=3)
    prb = _validate_points_2d(probes, "probes", min_rows=1)
    poles, coeffs = _validate_mfs(hp.poles, hp.coeffs)
    _validate_positive_int(n_walks, "n_walks")
    _validate_positive_int(n_threads, "n_threads")
    out_mean = np.empty(len(prb), dtype=np.float64)
    out_var = np.empty(len(prb), dtype=np.float64)
    _load_lib().t2_eval_primal_probes_mfs(
        _ptr(pts), len(pts),
        _ptr(prb), len(prb),
        float(dir_vec[0]), float(dir_vec[1]),
        _ptr(poles), _ptr(coeffs), len(poles),
        int(n_walks),
        int(seed & 0xFFFFFFFF), int((seed >> 32) & 0xFFFFFFFF), int(stream),
        int(n_threads),
        _ptr(out_mean), _ptr(out_var),
    )
    return out_mean, out_var


def step_drwalk_mfs_prior(
    contour: SmoothContour2D,
    probes: np.ndarray,
    u_target: np.ndarray,
    dir_vecs: list[tuple[float, float]],
    *,
    n_in: int = 16,
    n_out: int = 16,
    walks_probe: int = 1024,
    walks_u: int = 32,
    walks_lam: int = 32,
    delta_s: float = 0.02,
    seed: int = 12345,
    n_threads: int = _DEFAULT_THREADS,
    mfs_op: CoarseHarmonic2DPrior | None = None,
    return_cache: bool = False,
) -> tuple[np.ndarray, dict]:
    """One full unbiased DR.Walk + Coarse Harmonic Prior (Eq. 14 + cross-fitted CV) step."""
    pts = _validate_points_2d(contour.pts, "contour.pts", min_rows=3)
    prb = _validate_points_2d(probes, "probes", min_rows=1)
    n_seg = len(pts)
    V_pm = _validate_matrix(contour.V_obj_mid, "contour.V_obj_mid", n_seg)
    _validate_positive_int(walks_u, "walks_u")
    _validate_positive_int(walks_lam, "walks_lam")
    _validate_positive_int(n_threads, "n_threads")
    n_dof = V_pm.shape[0]
    n_p = len(prb)

    op = mfs_op if mfs_op is not None else CoarseHarmonic2DPrior(contour, n_in=n_in, n_out=n_out)
    poles = _as_c64(op.poles)
    grad_tot = np.zeros(n_dof, dtype=np.float64)
    info = {}
    for m, dv in enumerate(dir_vecs):
        s_m = int(seed + 10007 * m)
        hp_u = op.solve_primal(dv)
        u_hat, _ = eval_primal_probes_mfs(
            contour, prb, dv, hp_u, n_walks=walks_probe,
            seed=s_m, stream=10, n_threads=n_threads,
        )
        e_hat = _as_c64(u_hat - u_target[m])
        hp_l = op.solve_adjoint_reg(prb, e_hat)

        g_m = np.zeros(n_dof, dtype=np.float64)
        dsu = np.empty(n_seg, dtype=np.float64) if return_cache else None
        dsl = np.empty(n_seg, dtype=np.float64) if return_cache else None
        poles_u, coeffs_u = _validate_mfs(poles, hp_u.coeffs, "hp_u.coeffs")
        _, coeffs_l = _validate_mfs(poles_u, hp_l.coeffs, "hp_l.coeffs")
        _load_lib().t2_drwalk_mfs_prior_grad(
            _ptr(pts), n_seg,
            _ptr(V_pm), n_dof,
            _ptr(prb), _ptr(e_hat), n_p,
            float(dv[0]), float(dv[1]),
            _ptr(poles_u), _ptr(coeffs_u), _ptr(coeffs_l), len(poles_u),
            float(delta_s),
            int(walks_u), int(walks_lam),
            int(s_m & 0xFFFFFFFF), int((s_m >> 32) & 0xFFFFFFFF),
            int(n_threads),
            _ptr(g_m), _ptr(dsu), _ptr(dsl),
        )
        grad_tot += g_m
        if return_cache and m == 0:
            info["dsu"] = dsu
            info["dslam"] = dsl
            info["e_hat"] = e_hat
    return grad_tot, info
