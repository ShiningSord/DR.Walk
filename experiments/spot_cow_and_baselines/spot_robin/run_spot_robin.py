"""Simultaneous 4-Target 3D Moving-Robin Spot Cow Joint Optimization (App. D.3, Fig. 11, Tab. 5).

100% shape-blind simultaneous optimization of ALL 4 targets from t = 0 using ONLY
6x32x32 outer-box Robin MSE against cached `data/u_ref_spot.npz`:
  - Block 1 (Shape):    3D Robin cow mesh (LargeSteps + VectorAdam + isotropic remeshing via drwalk.mesh_opt)
  - Block 2 (Cylinder): Layer-0 cylindrical heater (q_cyl, cyl_cx, cyl_cy, cyl_r)
  - Block 3 (Material): Layer-0 ceramic baseplate conductivity k1 (matched sigma1=4*k1, h_box_1=10*k1)
  - Block 4 (Robin BC): Cow Robin heat-transfer coefficient h_cow (fixed u_cow=2.0)

Zero frozen stages, zero geometric/silhouette/volume/symmetry penalty in the objective or gradients,
and zero interior probes (initialized from a volume-matched sphere).
"""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
import math
from pathlib import Path
import time

import numpy as np
from scipy.ndimage import label as cc_label

from drwalk.mesh_opt import (
    LargeSteps,
    VectorAdam,
    chamfer_distance_3d,
    count_fp32_degenerate_triangles,
    mesh_topology_stats,
    remesh_isotropic,
    signed_volume,
)

from .adjoint import (
    L4_BETA_MAX,
    L4_BOUNDS,
    L4_DEFAULT_CYL_LAT_QUAD,
    L4_DEFAULT_CYL_VOL_QUAD,
    L4_DEFAULT_FVM_GRID,
    L4_DEFAULT_INT_DZ,
    L4_DEFAULT_INT_QUAD,
    L4_FACE_RES,
    L4_FLAT_RADIUS_BOX,
    L4_FLAT_RADIUS_COW,
    L4_MAX_STEPS,
    L4_PARAM_NAMES,
    L4_RR_THRESHOLD,
    L4_UREF_PATH,
    L4_WALL_MARGIN,
    L4_Z_INT_MARGIN,
    check_l4_feasible,
    clamp_l4_scene,
    compute_l4_step_gradient,
    compute_unbiased_loss,
    face_cell_areas,
    load_l4_init_mesh,
    make_l4_gt_scene,
    make_l4_init_scene,
    make_l4_problems,
    pack_l4_params,
    surface_area,
    triangle_geometry,
    unpack_l4_params,
)
from .fvm_prior import CEILING_FVM_GRID, CoarseFVMOperator, lift_two_layer_spline, solve_coarse_fvm_prior
from .metal import (
    LBVH,
    RobinProblem,
    cross_fit_cv,
    eval_box_faces,
    eval_box_faces_cv,
    eval_points,
    eval_points_cv,
    eval_stencil,
    eval_stencil_cv,
    mesh_contains,
    mesh_signed_distance,
    metal_device_info,
)
from .scene import DEFAULT_SPOT_ROBIN_OBJ, PACKAGE_DIR, RobinCowScene, load_obj, save_obj

DEFAULT_OUT_DIR = PACKAGE_DIR / "outputs" / "spot_robin_run"
MAX_DISP_RATIO = 0.22
MAIN_REMESH_FRACS = (0.10, 0.20, 0.32, 0.45, 0.58, 0.72, 0.83, 0.92)
CEILING_REMESH_FRACS = (0.33, 0.67)
RAW_SCORE_TAGS = {"000", "025", "050", "075", "100"}

MAIN_CHECKPOINTS_L4 = [
    (0.0, "000"),
    (0.02, "002"),
    (0.04, "004"),
    (0.08, "008"),
    (0.15, "015"),
    (0.25, "025"),
    (0.375, "037p5"),
    (0.50, "050"),
    (0.625, "062p5"),
    (0.75, "075"),
    (0.875, "087p5"),
    (1.0, "100"),
]
CEILING_CHECKPOINTS_L4 = [(0.50, "ceil_540"), (1.0, "ceiling")]
BOX_FIELD_EXPORT_TAGS_RW = {"002", "004", "008", "015", "025", "050", "075", "100"}
BOX_FIELD_EXPORT_TAGS_VAN = {"025", "050", "075", "100"}
BOX_FIELD_EXPORT_TAGS_CEIL = {"ceil_540", "ceiling"}


# ---------------------------------------------------------------------------
# Geometry Safety, Schedules, Anatomy & Volumetric IoU Helpers
# ---------------------------------------------------------------------------


def clamp_mesh_to_safe_box(
    vertices: np.ndarray,
    scene: RobinCowScene,
    *,
    z_int_margin: float = L4_Z_INT_MARGIN,
    wall_margin: float = L4_WALL_MARGIN,
) -> np.ndarray:
    """Clamp vertices strictly inside the outer Robin box and above z_int + z_int_margin."""
    v = np.array(vertices, dtype=np.float64, copy=True)
    lo = np.array(
        [
            scene.box_lo[0] + wall_margin,
            scene.box_lo[1] + wall_margin,
            max(scene.box_lo[2] + wall_margin, scene.z_int + z_int_margin),
        ],
        dtype=np.float64,
    )
    hi = np.array(
        [
            scene.box_hi[0] - wall_margin,
            scene.box_hi[1] - wall_margin,
            scene.box_hi[2] - wall_margin,
        ],
        dtype=np.float64,
    )
    if np.any(lo >= hi):
        raise ValueError(f"Degenerate safe box: lo={lo}, hi={hi}")
    return np.clip(v, lo[None, :], hi[None, :])


def safe_apply_step(
    vertices: np.ndarray,
    faces: np.ndarray,
    delta: np.ndarray,
    scene: RobinCowScene,
    *,
    max_disp: float,
    z_int_margin: float = L4_Z_INT_MARGIN,
    wall_margin: float = L4_WALL_MARGIN,
    max_backtracks: int = 12,
    min_normal_dot: float = 0.0,
) -> tuple[np.ndarray, float]:
    """Cap max vertex displacement, clamp to safe box, and backtrack if faces flip or degenerate."""
    v0 = np.asarray(vertices, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    step = np.asarray(delta, dtype=np.float64)
    if not np.isfinite(step).all():
        return v0.copy(), 0.0
    norms = np.linalg.norm(step, axis=1)
    peak = float(np.max(norms)) if len(norms) else 0.0
    scale = min(1.0, float(max_disp) / peak) if peak > 0.0 else 0.0
    cr0 = np.cross(v0[f[:, 1]] - v0[f[:, 0]], v0[f[:, 2]] - v0[f[:, 0]])
    n0 = cr0 / np.maximum(np.linalg.norm(cr0, axis=1, keepdims=True), 1e-30)

    for _ in range(max_backtracks):
        cand = clamp_mesh_to_safe_box(v0 + scale * step, scene, z_int_margin=z_int_margin, wall_margin=wall_margin)
        if count_fp32_degenerate_triangles(cand, f) == 0 and signed_volume(cand, f) > 0.0:
            cr1 = np.cross(cand[f[:, 1]] - cand[f[:, 0]], cand[f[:, 2]] - cand[f[:, 0]])
            l1 = np.linalg.norm(cr1, axis=1, keepdims=True)
            if np.all(l1 > 1e-12):
                n1 = cr1 / l1
                if float(np.min(np.einsum("ij,ij->i", n0, n1))) > min_normal_dot:
                    return cand, scale
        scale *= 0.5
    return v0.copy(), 0.0


def volumetric_iou_spot(
    mesh_a: LBVH,
    mesh_b: LBVH,
    *,
    bounds_lo: tuple[float, float, float] = (-0.46, -0.29, -0.295),
    bounds_hi: tuple[float, float, float] = (0.46, 0.29, 0.54),
    res: int = 128,
    chunk_slices: int = 16,
    backend: str = "metal",
) -> float:
    """Exact signed-distance volumetric IoU on a res^3 grid inside the upper subdomain."""
    xs = np.linspace(bounds_lo[0], bounds_hi[0], int(res), dtype=np.float32)
    ys = np.linspace(bounds_lo[1], bounds_hi[1], int(res), dtype=np.float32)
    zs = np.linspace(bounds_lo[2], bounds_hi[2], int(res), dtype=np.float32)
    inter = 0
    union = 0
    for z0 in range(0, int(res), int(chunk_slices)):
        z1 = min(int(res), z0 + int(chunk_slices))
        xx, yy, zz = np.meshgrid(xs, ys, zs[z0:z1], indexing="ij")
        pts = np.ascontiguousarray(np.column_stack([xx.ravel(), yy.ravel(), zz.ravel()]), dtype=np.float32)
        in_a = mesh_signed_distance(mesh_a, pts, backend=backend) < 0.0
        in_b = mesh_signed_distance(mesh_b, pts, backend=backend) < 0.0
        inter += int(np.sum(in_a & in_b))
        union += int(np.sum(in_a | in_b))
    return float(inter) / float(union) if union > 0 else 1.0


def volume_centroid(vertices: np.ndarray, faces: np.ndarray) -> tuple[float, np.ndarray]:
    v = np.asarray(vertices, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    v0, v1, v2 = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    w_tet = np.einsum("ij,ij->i", v0, np.cross(v1, v2)) / 6.0
    vol = float(np.sum(w_tet))
    c_tet = 0.25 * (v0 + v1 + v2)
    ctr = np.sum(c_tet * w_tet[:, None], axis=0) / vol
    return vol, ctr


def slice_components(
    mesh: LBVH,
    z_height: float,
    *,
    x_bounds: tuple[float, float] = (-0.425, 0.425),
    y_bounds: tuple[float, float] = (-0.260, 0.260),
    nx: int = 192,
    ny: int = 128,
    min_area: float = 1e-4,
    backend: str = "metal",
) -> dict[str, object]:
    """Count connected interior cross-section components on the horizontal plane z = z_height."""
    xs = np.linspace(x_bounds[0], x_bounds[1], nx, dtype=np.float32)
    ys = np.linspace(y_bounds[0], y_bounds[1], ny, dtype=np.float32)
    cell_area = ((x_bounds[1] - x_bounds[0]) / (nx - 1)) * ((y_bounds[1] - y_bounds[0]) / (ny - 1))
    xx, yy = np.meshgrid(xs, ys, indexing="ij")
    pts = np.ascontiguousarray(
        np.column_stack([xx.ravel(), yy.ravel(), np.full(xx.size, z_height, dtype=np.float32)]),
        dtype=np.float32,
    )
    inside = (mesh_signed_distance(mesh, pts, backend=backend) < 0.0).reshape(nx, ny)
    labeled, n_raw = cc_label(inside)
    comps = []
    for cid in range(1, int(n_raw) + 1):
        mask = labeled == cid
        area = float(np.sum(mask)) * cell_area
        if area >= min_area:
            ix, iy = np.nonzero(mask)
            comps.append({"area": area, "cx": float(np.mean(xs[ix])), "cy": float(np.mean(ys[iy]))})
    comps.sort(key=lambda c: c["area"], reverse=True)
    return {"z": float(z_height), "n_components": len(comps), "components": comps}


def main_schedule(
    frac: float,
    lr_base: float,
    *,
    lr_min: float = 0.004,
    decay_start: float = 0.28,
) -> tuple[float, float, float, int, float]:
    """Return (L_target, lambda_ls, lr, remesh_iters, remesh_relax) for the 360 s main stage."""
    f = min(max(float(frac), 0.0), 1.0)
    if f < 0.20:
        l_target, lam_ls, r_iters, r_relax = 0.038, 9.0, 3, 0.38
    elif f < 0.45:
        l_target, lam_ls, r_iters, r_relax = 0.024, 5.0, 3, 0.35
    elif f < 0.72:
        l_target, lam_ls, r_iters, r_relax = 0.0175, 2.4, 2, 0.28
    else:
        l_target, lam_ls, r_iters, r_relax = 0.0145, 1.3, 2, 0.22

    if f <= decay_start:
        lr = float(lr_base)
    else:
        s = (f - decay_start) / max(1.0 - decay_start, 1e-12)
        lr_lo = min(float(lr_min), float(lr_base))
        lr = lr_lo + (float(lr_base) - lr_lo) * 0.5 * (1.0 + math.cos(math.pi * s))
    return l_target, lam_ls, float(lr), r_iters, r_relax


def ceiling_schedule(
    frac: float,
    lr_start: float,
    *,
    lr_end: float = 0.0015,
    l_hi: float = 0.0145,
    l_lo: float = 0.0135,
    lam_hi: float = 1.30,
    lam_lo: float = 0.95,
    remesh_iters: int = 2,
    remesh_relax: float = 0.14,
) -> tuple[float, float, float, int, float]:
    """Return (L_target, lambda_ls, lr, remesh_iters, remesh_relax) for the ceiling polish stage."""
    f = min(max(float(frac), 0.0), 1.0)
    l_target, lam_ls = (float(l_hi), float(lam_hi)) if f < 0.45 else (float(l_lo), float(lam_lo))
    lr = float(lr_end) + (float(lr_start) - float(lr_end)) * 0.5 * (1.0 + math.cos(math.pi * f))
    return l_target, lam_ls, float(lr), int(remesh_iters), float(remesh_relax)


def warmup_backend(
    scene: RobinCowScene,
    mesh: LBVH,
    prob_pri: RobinProblem,
    prob_adj: RobinProblem,
    *,
    backend: str = "metal",
) -> None:
    """Trigger one-time shader compilation and library loads outside timed runs."""
    op = CoarseFVMOperator(scene, mesh, (20, 14, 4, 18), backend=backend)
    sp, _, _, _ = op.solve_primal(rtol=1e-4, maxiter=50)
    pts = np.array([[0.39, 0.0, 0.0], [-0.39, 0.0, 0.1]], dtype=np.float32)
    st_pts = np.stack([pts + 0.002, pts - 0.002], axis=1)
    st_wts = np.full((2, 2), [250.0, -250.0], dtype=np.float32)
    e_zero = np.zeros((6, L4_FACE_RES, L4_FACE_RES), dtype=np.float32)
    _ = eval_box_faces(prob_pri, 8, mesh=mesh, seed=1, stream=0, backend=backend)
    _ = eval_box_faces_cv(prob_pri, 8, mesh=mesh, spline=sp, seed=1, stream=0, backend=backend)
    _ = eval_points(prob_pri, pts, 8, mesh=mesh, seed=1, stream=1, backend=backend)
    _ = eval_points_cv(prob_adj, pts, 8, mesh=mesh, robin_grid=e_zero, spline=sp, seed=1, stream=1, backend=backend)
    _ = eval_stencil(prob_pri, st_pts, st_wts, 8, mesh=mesh, seed=1, stream=2, backend=backend)
    _ = eval_stencil_cv(prob_adj, st_pts, st_wts, 8, mesh=mesh, robin_grid=e_zero, spline=sp, seed=1, stream=2, backend=backend)


def load_cached_uref(uref_path: Path = L4_UREF_PATH) -> tuple[np.ndarray, np.ndarray, dict[str, object]]:
    """Load the locked high-precision target outer-box field u_ref_spot.npz."""
    d = np.load(uref_path)
    u_ref = d["u_ref"].astype(np.float64)
    se_ref = d["se_ref"].astype(np.float64)
    meta = {
        "cached": True,
        "path": uref_path.name,
        "face_res": int(u_ref.shape[1]),
        "walks": int(d["walks"]),
        "vr_walk": float(d["vr_walk"]),
        "rmse_se": float(np.sqrt(np.mean(se_ref * se_ref))),
    }
    return u_ref, se_ref, meta


# ---------------------------------------------------------------------------
# Per-Block Scalar Adam & Parameter Recovery Diagnostics
# ---------------------------------------------------------------------------


class ScalarAdam:
    """Elementwise Adam for decoupled scalar blocks with configurable betas."""

    def __init__(self, dim: int, *, betas: tuple[float, float] = (0.85, 0.95), eps: float = 1e-8) -> None:
        self.dim = int(dim)
        self.beta1, self.beta2, self.eps = float(betas[0]), float(betas[1]), float(eps)
        self.step_count = 0
        self.m = np.zeros(self.dim, dtype=np.float64)
        self.v = np.zeros(self.dim, dtype=np.float64)

    def state_dict(self) -> dict[str, object]:
        return {
            "dim": self.dim,
            "beta1": self.beta1,
            "beta2": self.beta2,
            "step_count": int(self.step_count),
            "m": self.m.tolist(),
            "v": self.v.tolist(),
        }

    def load_state_dict(self, st: dict[str, object], *, m_damping: float = 0.5) -> None:
        self.step_count = int(st["step_count"])
        self.m = float(m_damping) * np.asarray(st["m"], dtype=np.float64).ravel()
        self.v = np.asarray(st["v"], dtype=np.float64).ravel()

    def compute_step(self, grad: np.ndarray, lr: float) -> np.ndarray:
        g = np.asarray(grad, dtype=np.float64).ravel()
        self.step_count += 1
        self.m = self.beta1 * self.m + (1.0 - self.beta1) * g
        self.v = self.beta2 * self.v + (1.0 - self.beta2) * (g * g)
        mh = self.m / (1.0 - self.beta1**self.step_count)
        vh = self.v / (1.0 - self.beta2**self.step_count)
        return -float(lr) * mh / (np.sqrt(vh) + self.eps)


class FullMatrixAdam:
    """Rotationally invariant full-matrix Adam preconditioner on a small coupled block."""

    def __init__(
        self,
        dim: int,
        *,
        betas: tuple[float, float] = (0.80, 0.92),
        reg_ratio: float = 0.05,
        trust_mult: float = 1.15,
        eps: float = 1e-8,
    ) -> None:
        self.dim = int(dim)
        self.beta1, self.beta2 = float(betas[0]), float(betas[1])
        self.reg_ratio, self.trust_mult, self.eps = float(reg_ratio), float(trust_mult), float(eps)
        self.step_count = 0
        self.m = np.zeros(self.dim, dtype=np.float64)
        self.G = np.zeros((self.dim, self.dim), dtype=np.float64)

    def state_dict(self) -> dict[str, object]:
        return {
            "dim": self.dim,
            "beta1": self.beta1,
            "beta2": self.beta2,
            "reg_ratio": self.reg_ratio,
            "trust_mult": self.trust_mult,
            "step_count": int(self.step_count),
            "m": self.m.tolist(),
            "G": self.G.tolist(),
        }

    def load_state_dict(self, st: dict[str, object], *, m_damping: float = 0.5) -> None:
        self.step_count = int(st["step_count"])
        self.m = float(m_damping) * np.asarray(st["m"], dtype=np.float64).ravel()
        self.G = np.asarray(st["G"], dtype=np.float64).reshape((self.dim, self.dim))

    def compute_step(self, grad: np.ndarray, lr: float) -> np.ndarray:
        g = np.asarray(grad, dtype=np.float64).ravel()
        self.step_count += 1
        self.m = self.beta1 * self.m + (1.0 - self.beta1) * g
        self.G = self.beta2 * self.G + (1.0 - self.beta2) * np.outer(g, g)
        mh = self.m / (1.0 - self.beta1**self.step_count)
        Gh = self.G / (1.0 - self.beta2**self.step_count)
        eig, Q = np.linalg.eigh(0.5 * (Gh + Gh.T))
        s_eig = np.sqrt(np.maximum(eig, 0.0))
        reg = max(self.eps, self.reg_ratio * float(np.max(s_eig)))
        step = -float(lr) * (Q @ ((Q.T @ mh) / (s_eig + reg)))
        nrm = float(np.linalg.norm(step))
        max_nrm = self.trust_mult * float(lr)
        if nrm > max_nrm and nrm > 0.0:
            step *= max_nrm / nrm
        return step


class L4BlockScalarOptimizer:
    """Per-block Adam optimizer for L4 physical parameters."""

    def __init__(
        self,
        *,
        qk_betas: tuple[float, float] = (0.80, 0.88),
        diag_betas: tuple[float, float] = (0.82, 0.90),
        reg_ratio: float = 0.15,
    ) -> None:
        self.opt_qk = FullMatrixAdam(2, betas=qk_betas, reg_ratio=reg_ratio, trust_mult=math.sqrt(2.0))
        self.opt_geom = ScalarAdam(3, betas=diag_betas)
        self.opt_hcow = ScalarAdam(1, betas=diag_betas)

    def state_dict(self) -> dict[str, object]:
        return {
            "qk": self.opt_qk.state_dict(),
            "geom": self.opt_geom.state_dict(),
            "hcow": self.opt_hcow.state_dict(),
        }

    def load_state_dict(self, st: dict[str, object], *, m_damping: float = 0.5) -> None:
        self.opt_qk.load_state_dict(st["qk"], m_damping=m_damping)
        self.opt_geom.load_state_dict(st["geom"], m_damping=m_damping)
        self.opt_hcow.load_state_dict(st["hcow"], m_damping=m_damping)

    def step(self, theta: np.ndarray, grad_theta: np.ndarray, lr_log: float, lr_geom: float) -> np.ndarray:
        th = np.asarray(theta, dtype=np.float64).ravel().copy()
        g = np.asarray(grad_theta, dtype=np.float64).ravel()
        dqk = self.opt_qk.compute_step(np.array([g[0], g[4]], dtype=np.float64), lr_log)
        dgeom = self.opt_geom.compute_step(g[1:4], lr_geom)
        dh = self.opt_hcow.compute_step(np.array([g[5]], dtype=np.float64), lr_log)
        th[0] += dqk[0]
        th[4] += dqk[1]
        th[1:4] += dgeom
        th[5] += dh[0]
        return th


def scene_params_dict(scene: RobinCowScene) -> dict[str, float]:
    """Extract the 6 live L4 scalar/material parameters from a RobinCowScene."""
    return {
        "q_cyl": float(scene.q_cyl),
        "cyl_cx": float(scene.cyl_cx),
        "cyl_cy": float(scene.cyl_cy),
        "cyl_r": float(scene.cyl_r),
        "k1": float(scene.k1),
        "h_cow": float(scene.h_cow),
    }


def scene_from_params_dict(params: dict[str, float], base_scene: RobinCowScene | None = None) -> RobinCowScene:
    """Reconstruct a RobinCowScene from a saved 6-parameter dict."""
    sc = make_l4_gt_scene() if base_scene is None else base_scene
    return replace(
        sc,
        q_cyl=float(params["q_cyl"]),
        cyl_cx=float(params["cyl_cx"]),
        cyl_cy=float(params["cyl_cy"]),
        cyl_r=float(params["cyl_r"]),
        k1=float(params["k1"]),
        h_cow=float(params["h_cow"]),
    )


def circle_iou_2d(cx1: float, cy1: float, r1: float, cx2: float, cy2: float, r2: float) -> float:
    """Exact closed-form 2D IoU between two disks."""
    r1, r2 = max(float(r1), 0.0), max(float(r2), 0.0)
    if r1 <= 0.0 and r2 <= 0.0:
        return 1.0
    if r1 <= 0.0 or r2 <= 0.0:
        return 0.0
    d = math.hypot(float(cx1) - float(cx2), float(cy1) - float(cy2))
    a1, a2 = math.pi * r1 * r1, math.pi * r2 * r2
    if d >= r1 + r2:
        inter = 0.0
    elif d <= abs(r1 - r2):
        r_min = min(r1, r2)
        inter = math.pi * r_min * r_min
    else:
        c1 = max(-1.0, min(1.0, (d * d + r1 * r1 - r2 * r2) / (2.0 * d * r1)))
        c2 = max(-1.0, min(1.0, (d * d + r2 * r2 - r1 * r1) / (2.0 * d * r2)))
        term = max(0.0, (-d + r1 + r2) * (d + r1 - r2) * (d - r1 + r2) * (d + r1 + r2))
        inter = r1 * r1 * math.acos(c1) + r2 * r2 * math.acos(c2) - 0.5 * math.sqrt(term)
    union = a1 + a2 - inter
    return float(inter / union) if union > 0.0 else 1.0


def compute_param_recovery(scene: RobinCowScene, gt_scene: RobinCowScene) -> dict[str, object]:
    """Compute exact absolute/% recovery errors on all 6 L4 parameters plus cylinder geometry metrics."""
    per_param: dict[str, dict[str, float | None]] = {}
    for name in L4_PARAM_NAMES:
        val = float(getattr(scene, name))
        gt = float(getattr(gt_scene, name))
        diff = val - gt
        abs_diff = abs(diff)
        rel_pct = float(100.0 * diff / gt) if abs(gt) > 1e-12 else None
        abs_rel_pct = float(100.0 * abs_diff / abs(gt)) if abs(gt) > 1e-12 else None
        per_param[name] = {
            "value": val,
            "gt": gt,
            "err": diff,
            "abs_err": abs_diff,
            "rel_err_pct": rel_pct,
            "abs_rel_err_pct": abs_rel_pct,
        }
    center_err_m = float(math.hypot(scene.cyl_cx - gt_scene.cyl_cx, scene.cyl_cy - gt_scene.cyl_cy))
    disk_iou = circle_iou_2d(
        scene.cyl_cx, scene.cyl_cy, scene.cyl_r,
        gt_scene.cyl_cx, gt_scene.cyl_cy, gt_scene.cyl_r,
    )
    h_cyl = float(scene.cyl_z_hi - scene.cyl_z_lo)
    p_est = float(scene.q_cyl * math.pi * (scene.cyl_r**2) * h_cyl)
    p_gt = float(gt_scene.q_cyl * math.pi * (gt_scene.cyl_r**2) * h_cyl)
    return {
        "params": per_param,
        "cyl_center_err_m": center_err_m,
        "cyl_center_err_mm": 1e3 * center_err_m,
        "cyl_center_err_pct_of_r": float(100.0 * center_err_m / gt_scene.cyl_r),
        "cyl_disk_iou": float(disk_iou),
        "cyl_total_power_est": p_est,
        "cyl_total_power_gt": p_gt,
        "cyl_total_power_rel_err_pct": float(100.0 * (p_est - p_gt) / p_gt),
        "max_nonzero_rel_err_pct": float(
            max(per_param[k]["abs_rel_err_pct"] for k in ("q_cyl", "cyl_cx", "cyl_r", "k1", "h_cow"))
        ),
        "feasible": bool(check_l4_feasible(scene)),
    }


def scalar_lr_schedule(
    frac: float,
    lr_log_start: float,
    lr_geom_start: float,
    *,
    lr_log_end: float,
    lr_geom_end: float,
    decay_start: float = 0.25,
) -> tuple[float, float]:
    """Smooth cosine LR decay for log-space scalars and linear cylinder geometry parameters."""
    f = min(max(float(frac), 0.0), 1.0)
    if f <= decay_start:
        return float(lr_log_start), float(lr_geom_start)
    s = (f - decay_start) / max(1.0 - decay_start, 1e-12)
    c = 0.5 * (1.0 + math.cos(math.pi * s))
    lr_log = float(lr_log_end) + (float(lr_log_start) - float(lr_log_end)) * c
    lr_geom = float(lr_geom_end) + (float(lr_geom_start) - float(lr_geom_end)) * c
    return float(lr_log), float(lr_geom)


# ---------------------------------------------------------------------------
# Core Simultaneous L4 Optimization Loop
# ---------------------------------------------------------------------------


def run_l4_optimization(
    name: str,
    scene_init: RobinCowScene,
    gt_scene: RobinCowScene,
    v_init: np.ndarray,
    f_init: np.ndarray,
    u_ref: np.ndarray,
    se_ref: np.ndarray,
    areas_box: np.ndarray,
    *,
    use_cv: bool,
    budget_s: float,
    max_steps: int | None = None,
    walks_box: int = 64,
    batch_faces: int = 0,
    walks_scalar: int = 8,
    walks_tan: int = 4,
    walks_cyl_vol: int = 12,
    walks_cyl_lat: int = 32,
    walks_int_lam: int = 32,
    walks_int_duz: int = 64,
    lr_shape: float = 0.030,
    lr_log_scalar: float = 0.058,
    lr_cyl_geom: float = 0.0060,
    schedule_mode: str = "main",
    fvm_grid: tuple[int, int, int, int] = L4_DEFAULT_FVM_GRID,
    seed_offset: int = 440_000,
    mesh_dir: Path | None = None,
    save_prefix: str | None = None,
    checkpoint_specs: list[tuple[float, str]] | None = None,
    remesh_fracs: tuple[float, ...] = MAIN_REMESH_FRACS,
    min_dihedral_deg: float = 20.0,
    walks_scalar_adj: int | None = None,
    walks_tan_adj: int | None = None,
    lr_shape_min: float = 0.004,
    decay_start: float = 0.28,
    shape_warmup_frac: float = 0.08,
    shape_warmup_min_scale: float = 0.03,
    scalar_min_frac: float = 0.20,
    scalar_decay_start: float = 0.35,
    scalar_betas: tuple[float, float] = (0.80, 0.88),
    scalar_reg_ratio: float = 0.15,
    scalar_opt_init_state: dict[str, object] | None = None,
    shape_opt_init_path: str | Path | None = None,
    shape_opt_save_path: str | Path | None = None,
    ceil_lr_shape_end: float = 0.0015,
    ceil_l_range: tuple[float, float] = (0.0145, 0.0135),
    ceil_lam_range: tuple[float, float] = (1.30, 0.95),
    ceil_remesh_relax: float = 0.14,
    ceil_lr_log_end: float | None = None,
    ceil_lr_geom_end: float | None = None,
    time_offset_s: float = 0.0,
    step_offset: int = 0,
    log_every: int = 15,
    backend: str = "metal",
) -> tuple[np.ndarray, np.ndarray, RobinCowScene, dict[str, object]]:
    """Run strictly equal-wall-clock (or fixed-step smoke) 4-target simultaneous L4 optimization."""

    def _shape_sched(fr: float) -> tuple[float, float, float, int, float]:
        if schedule_mode == "ceiling":
            return ceiling_schedule(
                fr, lr_shape, lr_end=ceil_lr_shape_end,
                l_hi=ceil_l_range[0], l_lo=ceil_l_range[1],
                lam_hi=ceil_lam_range[0], lam_lo=ceil_lam_range[1],
                remesh_iters=2, remesh_relax=ceil_remesh_relax,
            )
        l_t, lam_t, lr_base, r_it, r_rel = main_schedule(
            fr, lr_shape, lr_min=lr_shape_min, decay_start=decay_start,
        )
        if shape_warmup_frac > 0.0 and fr < shape_warmup_frac:
            s = 0.5 * (1.0 - math.cos(math.pi * fr / shape_warmup_frac))
            lr_eff = lr_base * (float(shape_warmup_min_scale) + (1.0 - float(shape_warmup_min_scale)) * s)
        else:
            lr_eff = lr_base
        return l_t, lam_t, float(lr_eff), r_it, r_rel

    def _scalar_sched(fr: float) -> tuple[float, float]:
        if schedule_mode == "ceiling":
            log_end = 0.20 * lr_log_scalar if ceil_lr_log_end is None else float(ceil_lr_log_end)
            geom_end = 0.20 * lr_cyl_geom if ceil_lr_geom_end is None else float(ceil_lr_geom_end)
            return scalar_lr_schedule(
                fr, lr_log_scalar, lr_cyl_geom,
                lr_log_end=log_end, lr_geom_end=geom_end, decay_start=0.0,
            )
        return scalar_lr_schedule(
            fr, lr_log_scalar, lr_cyl_geom,
            lr_log_end=scalar_min_frac * lr_log_scalar,
            lr_geom_end=scalar_min_frac * lr_cyl_geom,
            decay_start=scalar_decay_start,
        )

    scene = clamp_l4_scene(scene_init)
    theta = pack_l4_params(scene, log_space=True)
    opt_scalar = L4BlockScalarOptimizer(
        qk_betas=scalar_betas, diag_betas=(0.82, 0.90), reg_ratio=scalar_reg_ratio,
    )
    if scalar_opt_init_state is not None:
        opt_scalar.load_state_dict(scalar_opt_init_state, m_damping=0.5)

    v = clamp_mesh_to_safe_box(v_init, scene, z_int_margin=L4_Z_INT_MARGIN, wall_margin=L4_WALL_MARGIN)
    f = np.asarray(f_init, dtype=np.int32).copy()
    l_cur, lam_cur, lr_s_cur, _, _ = _shape_sched(0.0)
    ls = LargeSteps(v, f, lam_cur, laplacian="uniform")
    u_diff = ls.to_differential(v)
    opt_shape = VectorAdam(u_diff.shape, lr=lr_s_cur)
    if shape_opt_init_path is not None and Path(shape_opt_init_path).exists():
        st_sh = np.load(shape_opt_init_path)
        if st_sh["m"].shape == opt_shape.m.shape and st_sh["v"].shape == opt_shape.v.shape:
            opt_shape.step_count = int(st_sh["step_count"])
            opt_shape.m = 0.5 * st_sh["m"].astype(np.float64)
            opt_shape.v = st_sh["v"].astype(np.float64)

    x0_p: np.ndarray | None = None
    x0_a: np.ndarray | None = None
    rng_batch = np.random.default_rng(seed_offset + 999_983)

    elapsed = 0.0
    step = 0
    next_remesh_i = 0
    ckpts = list(checkpoint_specs or [])
    saved_ckpts: list[dict[str, object]] = []
    next_ckpt_i = 0

    def _maybe_save_ckpts(frac_now: float) -> None:
        nonlocal next_ckpt_i
        if save_prefix is None or mesh_dir is None:
            return
        while next_ckpt_i < len(ckpts) and frac_now >= ckpts[next_ckpt_i][0] - 1e-12:
            c_frac, c_tag = ckpts[next_ckpt_i]
            fname = f"{save_prefix}_{c_tag}.obj" if c_tag else f"{save_prefix}.obj"
            fpath = mesh_dir / fname
            sp_d = scene_params_dict(scene)
            save_obj(
                fpath, v, f,
                comment=(
                    f"{name} tag={c_tag} elapsed_s={time_offset_s + elapsed:.3f} "
                    f"step={step_offset + step} q_cyl={sp_d['q_cyl']:.6f} "
                    f"k1={sp_d['k1']:.6f} h_cow={sp_d['h_cow']:.6f}"
                ),
            )
            ckpt_rec = {
                "tag": c_tag,
                "target_frac": float(c_frac),
                "elapsed_s": float(time_offset_s + elapsed),
                "stage_elapsed_s": float(elapsed),
                "step": int(step_offset + step),
                "n_verts": int(len(v)),
                "n_faces": int(len(f)),
                "path": str(fpath),
                "scene_params": sp_d,
            }
            saved_ckpts.append(ckpt_rec)
            fpath.with_suffix(".json").write_text(json.dumps(ckpt_rec, indent=2), encoding="utf-8")
            next_ckpt_i += 1

    _maybe_save_ckpts(0.0)

    trace: dict[str, list[float | int]] = {
        k: []
        for k in (
            "step", "elapsed_s", "loss_unbiased", "loss_raw", "loss_se",
            "q_cyl", "cyl_cx", "cyl_cy", "cyl_r", "k1", "h_cow",
            "lr_shape", "lr_log_scalar", "lr_cyl_geom", "l_target", "lambda_ls",
            "n_faces", "step_scale", "peak_disp", "rms_disp",
            "step_s", "fvm_s", "box_s", "surf_s", "cyl_s", "k1_s", "volume",
            "min_h_tan", "n_tight_tan", "n_bad_stencils", "k1_n_dz_clamped",
            "vr_box", "vr_pri_s", "vr_adj_s", "vr_pri_t", "vr_adj_t",
            "vr_cyl_vol", "vr_cyl_lat", "vr_int_lam", "vr_int_duz",
        )
    }
    remesh_events: list[dict[str, object]] = []
    total_bad_weights = 0
    total_truncations = 0
    total_bad_stencils = 0
    total_backtracks = 0
    total_zero_steps = 0
    remesh_failures = 0

    while (elapsed < budget_s) and (max_steps is None or step < max_steps):
        t0 = time.perf_counter()
        frac = min(elapsed / max(budget_s, 1e-9), 1.0)
        l_target, lam_target, lr_s_t, _, _ = _shape_sched(frac)
        lr_log_t, lr_geom_t = _scalar_sched(frac)
        if abs(lam_target - lam_cur) > 1e-12:
            lam_cur = lam_target
            ls = LargeSteps(v, f, lam_cur, laplacian="uniform")
            u_diff = ls.to_differential(v)
        l_cur = l_target

        mesh = LBVH.build(v, f)
        grad_info = compute_l4_step_gradient(
            scene, v, f, mesh, u_ref, se_ref, areas_box,
            use_cv=use_cv,
            walks_box=walks_box, batch_faces=batch_faces,
            walks_scalar=walks_scalar, walks_tan=walks_tan,
            walks_scalar_adj=walks_scalar_adj, walks_tan_adj=walks_tan_adj,
            walks_cyl_vol=walks_cyl_vol, walks_cyl_lat=walks_cyl_lat,
            walks_int_lam=walks_int_lam, walks_int_duz=walks_int_duz,
            fvm_grid=fvm_grid, x0_primal=x0_p, x0_adjoint=x0_a,
            seed_base=seed_offset + 10 * step, rng_batch=rng_batch,
            backend=backend,
        )
        x0_p = grad_info["x_primal_cells"]
        x0_a = grad_info["x_adjoint_cells"]
        total_bad_weights += int(grad_info["bad_weights"])
        total_truncations += int(grad_info["truncations"])
        n_bs = int(grad_info["stencil_stats"]["n_bad_total"])
        total_bad_stencils += n_bs

        # Block 1 update (Shape)
        g_u = ls.gradient_to_differential(grad_info["g_vert_out"])
        u_cand = opt_shape.step(u_diff, g_u, lr=lr_s_t)
        v_cand = ls.from_differential(u_cand)
        v_new, step_scale = safe_apply_step(
            v, f, v_cand - v, scene,
            max_disp=MAX_DISP_RATIO * l_cur,
            z_int_margin=L4_Z_INT_MARGIN,
            wall_margin=L4_WALL_MARGIN,
            min_normal_dot=0.1,
        )
        if step_scale > 0.0:
            dv_safe = v_new - v
            bt_s = 1.0
            for _ in range(10):
                v_try = v + bt_s * dv_safe
                m_try = LBVH.build(v_try, f)
                c_try, _, n_try, _, _ = triangle_geometry(v_try, f)
                p_out_try = (c_try + 1e-4 * n_try).astype(np.float32)
                if int(np.sum(mesh_contains(m_try, p_out_try, backend=backend))) == 0:
                    v_new = v_try
                    step_scale *= bt_s
                    break
                bt_s *= 0.5
            else:
                v_new = v.copy()
                step_scale = 0.0
        disp = np.linalg.norm(v_new - v, axis=1)
        peak_disp = float(np.max(disp))
        rms_disp = float(np.sqrt(np.mean(disp * disp)))
        if step_scale < 1.0:
            total_backtracks += 1
        if step_scale == 0.0:
            total_zero_steps += 1
        if step_scale < 1.0 or not np.allclose(v_new, v_cand, atol=1e-14, rtol=0.0):
            u_diff = ls.to_differential(v_new)
        else:
            u_diff = u_cand
        v = v_new

        # Blocks 2-4 simultaneous update
        theta_cand = opt_scalar.step(theta, grad_info["g_opt_vec"], lr_log_t, lr_geom_t)
        scene = clamp_l4_scene(unpack_l4_params(theta_cand, scene, log_space=True, clamp=False))
        theta = pack_l4_params(scene, log_space=True)

        step_elapsed_pre_remesh = time.perf_counter() - t0
        frac_after = min((elapsed + step_elapsed_pre_remesh) / max(budget_s, 1e-9), 1.0)

        while next_remesh_i < len(remesh_fracs) and frac_after >= remesh_fracs[next_remesh_i]:
            r_frac = remesh_fracs[next_remesh_i]
            next_remesh_i += 1
            l_new, lam_new, _, r_iters, r_relax = _shape_sched(r_frac)
            tr0 = time.perf_counter()
            try:
                v_r, f_r = remesh_isotropic(
                    v, f, l_new, n_iters=r_iters, relax_weight=r_relax, min_dihedral_deg=min_dihedral_deg,
                )
                v_r = clamp_mesh_to_safe_box(v_r, scene, z_int_margin=L4_Z_INT_MARGIN, wall_margin=L4_WALL_MARGIN)
                topo_r = mesh_topology_stats(v_r, f_r)
                if not (topo_r["watertight"] and topo_r["volume"] > 0.0 and topo_r["euler"] == 2):
                    raise RuntimeError(f"Invalid topology after remesh: {topo_r}")
                m_r = LBVH.build(v_r, f_r)
                c_r, _, n_r, _, _ = triangle_geometry(v_r, f_r)
                p_out_r = (c_r + 1e-4 * n_r).astype(np.float32)
                n_self_int = int(np.sum(mesh_contains(m_r, p_out_r, backend=backend)))
                if n_self_int > 0:
                    raise RuntimeError(f"Remesh created {n_self_int} self-intersecting faces")
                opt_shape.transfer_to_remesh(v, v_r, damping=0.5)
                v, f = v_r, f_r.astype(np.int32)
                l_cur, lam_cur = l_new, lam_new
                ls = LargeSteps(v, f, lam_cur, laplacian="uniform")
                u_diff = ls.to_differential(v)
                remesh_events.append({
                    "step": int(step_offset + step + 1),
                    "elapsed_s": float(time_offset_s + elapsed + (time.perf_counter() - t0)),
                    "target_frac": float(r_frac),
                    "l_target": float(l_new),
                    "n_verts": int(len(v)),
                    "n_faces": int(len(f)),
                    "ok": True,
                })
            except Exception as exc:
                remesh_failures += 1
                remesh_events.append({"step": int(step_offset + step + 1), "ok": False, "error": str(exc)})

        dt_step = time.perf_counter() - t0
        elapsed += dt_step
        step += 1

        vol_now = signed_volume(v, f)
        cv = grad_info["cv"]
        trace["step"].append(int(step_offset + step))
        trace["elapsed_s"].append(float(time_offset_s + elapsed))
        trace["loss_unbiased"].append(float(grad_info["loss_unbiased"]))
        trace["loss_raw"].append(float(grad_info["loss_raw"]))
        trace["loss_se"].append(float(grad_info["loss_se"]))
        trace["q_cyl"].append(float(scene.q_cyl))
        trace["cyl_cx"].append(float(scene.cyl_cx))
        trace["cyl_cy"].append(float(scene.cyl_cy))
        trace["cyl_r"].append(float(scene.cyl_r))
        trace["k1"].append(float(scene.k1))
        trace["h_cow"].append(float(scene.h_cow))
        trace["lr_shape"].append(float(lr_s_t))
        trace["lr_log_scalar"].append(float(lr_log_t))
        trace["lr_cyl_geom"].append(float(lr_geom_t))
        trace["l_target"].append(float(l_cur))
        trace["lambda_ls"].append(float(lam_cur))
        trace["n_faces"].append(int(len(f)))
        trace["step_scale"].append(float(step_scale))
        trace["peak_disp"].append(peak_disp)
        trace["rms_disp"].append(rms_disp)
        trace["step_s"].append(float(dt_step))
        trace["fvm_s"].append(float(grad_info["fvm_s"]))
        trace["box_s"].append(float(grad_info["box_s"]))
        trace["surf_s"].append(float(grad_info["surf_s"]))
        trace["cyl_s"].append(float(grad_info["cyl_s"]))
        trace["k1_s"].append(float(grad_info["k1_s"]))
        trace["volume"].append(float(vol_now))
        trace["min_h_tan"].append(float(grad_info["stencil_stats"]["min_h_tan"]))
        trace["n_tight_tan"].append(int(grad_info["stencil_stats"]["n_tight_tan"]))
        trace["n_bad_stencils"].append(int(n_bs))
        trace["k1_n_dz_clamped"].append(int(grad_info["k1_n_dz_clamped"]))
        for k in ("box", "pri_s", "adj_s", "pri_t", "adj_t", "cyl_vol", "cyl_lat", "int_lam", "int_duz"):
            trace[f"vr_{k}"].append(float(cv[f"vr_{k}"]))

        _maybe_save_ckpts(min(elapsed / max(budget_s, 1e-9), 1.0))

        if step == 1 or step % log_every == 0 or elapsed >= budget_s or (max_steps is not None and step >= max_steps):
            print(
                f"  [{name}] s={step:4d} t={elapsed:6.1f}s F={len(f):5d} "
                f"L={grad_info['loss_unbiased']:+.3e} dt={dt_step:.2f}s sc={step_scale:.2f} "
                f"q={scene.q_cyl:6.2f} c=({scene.cyl_cx:+.4f},{scene.cyl_cy:+.4f}) "
                f"r={scene.cyl_r:.4f} k1={scene.k1:.4f} h={scene.h_cow:5.2f}",
                flush=True,
            )

    _maybe_save_ckpts(1.0)
    if shape_opt_save_path is not None:
        sp_out = Path(shape_opt_save_path)
        sp_out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(sp_out, step_count=np.int64(opt_shape.step_count), m=opt_shape.m, v=opt_shape.v)

    summary: dict[str, object] = {
        "name": name,
        "use_cv": bool(use_cv),
        "budget_s": float(budget_s),
        "elapsed_s": float(elapsed),
        "total_elapsed_s": float(time_offset_s + elapsed),
        "steps": int(step),
        "total_steps": int(step_offset + step),
        "mean_step_s": float(elapsed / max(step, 1)),
        "init_params": scene_params_dict(scene_init),
        "final_params": scene_params_dict(scene),
        "final_param_recovery": compute_param_recovery(scene, gt_scene),
        "total_bad_weights": int(total_bad_weights),
        "total_truncations": int(total_truncations),
        "total_bad_stencils": int(total_bad_stencils),
        "total_backtracks": int(total_backtracks),
        "total_zero_steps": int(total_zero_steps),
        "remesh_failures": int(remesh_failures),
        "remesh_events": remesh_events,
        "checkpoints": saved_ckpts,
        "scalar_opt_state": opt_scalar.state_dict(),
        "trace": trace,
    }
    return v, f, scene, summary


def score_l4_checkpoint(
    sc_ckpt: RobinCowScene,
    gt_scene: RobinCowScene,
    v_spot: np.ndarray,
    f_spot: np.ndarray,
    m_spot: LBVH,
    u_ref: np.ndarray,
    se_ref: np.ndarray,
    areas_box: np.ndarray,
    verts: np.ndarray,
    faces: np.ndarray,
    *,
    label: str,
    seed_cv: int,
    seed_raw: int | None = None,
    cv_walks: int = 2048,
    raw_walks: int = 8192,
    chamfer_samples: int = 50_000,
    iou_res: int = 128,
    backend: str = "metal",
) -> tuple[dict[str, object], np.ndarray, np.ndarray]:
    """Blind-score an exact (mesh, scene) L4 state and return (record, u_box_cv, se_box_cv)."""
    prob_pri_ckpt, _ = make_l4_problems(sc_ckpt)
    mesh = LBVH.build(verts, faces)
    prior = solve_coarse_fvm_prior(
        sc_ckpt, mesh, None,
        nx=CEILING_FVM_GRID[0], ny=CEILING_FVM_GRID[1], nz0=CEILING_FVM_GRID[2], nz1=CEILING_FVM_GRID[3],
        backend=backend,
    )
    sp = lift_two_layer_spline(prior.u0_primal, prior.u1_primal, sc_ckpt)
    tel_cv = eval_box_faces_cv(prob_pri_ckpt, cv_walks, mesh=mesh, spline=sp, seed=seed_cv, stream=5, backend=backend)
    assert tel_cv.bad_weights == 0
    cf = cross_fit_cv(tel_cv, beta_max=L4_BETA_MAX)
    u_cv = cf["estimate"].astype(np.float64)
    se_cv = cf["stderr"].astype(np.float64)
    loss_cv = compute_unbiased_loss(u_cv, se_cv, u_ref, se_ref, areas_box)
    diff_ref = u_cv - u_ref
    face_rms = [float(np.sqrt(np.mean(diff_ref[fi] ** 2))) for fi in range(6)]
    rec: dict[str, object] = {
        "label": label,
        "scene_params": scene_params_dict(sc_ckpt),
        "param_recovery": compute_param_recovery(sc_ckpt, gt_scene),
        "z_minus_rms": face_rms[4],
        "face_rms": face_rms,
        "loss_cv": {**loss_cv, "walks": int(cv_walks), "vr_walk": float(cf["vr_walk"])},
        "chamfer": chamfer_distance_3d(verts, faces, v_spot, f_spot, n_samples=chamfer_samples, seed=12345),
        "iou_128": float(volumetric_iou_spot(mesh, m_spot, res=iou_res, backend=backend)),
        "topology": mesh_topology_stats(verts, faces),
    }
    if seed_raw is not None:
        tel_raw = eval_box_faces(prob_pri_ckpt, raw_walks, mesh=mesh, seed=seed_raw, stream=6, backend=backend)
        assert tel_raw.bad_weights == 0
        rec["loss_raw_8k"] = compute_unbiased_loss(tel_raw.mean, tel_raw.stderr, u_ref, se_ref, areas_box)
    return rec, u_cv, se_cv


def main() -> None:
    parser = argparse.ArgumentParser(description="Simultaneous 4-Target 3D Moving-Robin Spot Cow Optimization")
    parser.add_argument("--stage", choices=("smoke", "main", "ceiling", "all"), default="smoke")
    parser.add_argument("--budget", type=float, default=360.0)
    parser.add_argument("--ceiling-budget", type=float, default=360.0)
    parser.add_argument("--smoke-steps", type=int, default=2)
    parser.add_argument("--only-method", choices=("both", "reswost", "vanilla"), default="both")
    parser.add_argument("--backend", choices=("metal", "cpu"), default="metal")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    mesh_dir = out_dir / "meshes"
    mesh_dir.mkdir(parents=True, exist_ok=True)

    if args.backend == "metal":
        print(f"[spot_robin] Metal GPU: {metal_device_info()}", flush=True)
    else:
        print("[spot_robin] Backend: CPU reference", flush=True)

    sc_gt = make_l4_gt_scene()
    sc_init = make_l4_init_scene()
    areas_box = face_cell_areas(sc_gt, L4_FACE_RES, L4_FACE_RES)
    v_spot, f_spot = load_obj(DEFAULT_SPOT_ROBIN_OBJ)
    v_init, f_init = load_l4_init_mesh()
    u_ref, se_ref, uref_meta = load_cached_uref(L4_UREF_PATH)

    m_init = LBVH.build(v_init, f_init)
    prob_pri_init, prob_adj_init = make_l4_problems(sc_init)
    warmup_backend(sc_init, m_init, prob_pri_init, prob_adj_init, backend=args.backend)

    if args.stage == "smoke":
        v_f, f_f, sc_f, summary = run_l4_optimization(
            "drwalk_l4_smoke",
            sc_init, sc_gt, v_init, f_init, u_ref, se_ref, areas_box,
            use_cv=True,
            budget_s=60.0,
            max_steps=args.smoke_steps,
            walks_box=16,
            batch_faces=128,
            walks_scalar=4,
            walks_tan=4,
            walks_cyl_vol=4,
            walks_cyl_lat=8,
            walks_int_lam=8,
            walks_int_duz=8,
            fvm_grid=(24, 16, 4, 22),
            remesh_fracs=(),
            mesh_dir=mesh_dir,
            save_prefix="smoke",
            checkpoint_specs=[(1.0, "final")],
            log_every=1,
            backend=args.backend,
        )
        topo = mesh_topology_stats(v_f, f_f)
        m_spot = LBVH.build(v_spot, f_spot)
        blind_rec, _, _ = score_l4_checkpoint(
            sc_f, sc_gt, v_spot, f_spot, m_spot, u_ref, se_ref, areas_box, v_f, f_f,
            label="drwalk_l4_smoke_final",
            seed_cv=910_001,
            seed_raw=None,
            cv_walks=32,
            chamfer_samples=2000,
            iou_res=32,
            backend=args.backend,
        )
        out_json = out_dir / "smoke_summary.json"
        out_json.write_text(
            json.dumps(
                {
                    "uref_meta": uref_meta,
                    "steps": summary["steps"],
                    "elapsed_s": summary["elapsed_s"],
                    "init_params": summary["init_params"],
                    "final_params": summary["final_params"],
                    "total_bad_weights": summary["total_bad_weights"],
                    "topology": topo,
                    "blind_score": blind_rec,
                },
                indent=2,
                allow_nan=False,
            ) + "\n",
            encoding="utf-8",
        )
        print(
            f"[spot_robin] Smoke test passed ({summary['steps']} steps, watertight={topo['watertight']}, "
            f"blind_loss={blind_rec['loss_cv']['unbiased']:.3e}, iou={blind_rec['iou_128']:.4f}) -> {out_json}",
            flush=True,
        )
        return

    state: dict[str, object] = {}
    if args.stage in ("main", "all"):
        if args.only_method in ("both", "reswost"):
            _, _, _, rw_sum = run_l4_optimization(
                "reswost_l4_360s",
                sc_init, sc_gt, v_init, f_init, u_ref, se_ref, areas_box,
                use_cv=True, budget_s=args.budget,
                walks_box=64, batch_faces=0, walks_scalar=8, walks_tan=4,
                walks_cyl_vol=12, walks_cyl_lat=32, walks_int_lam=32, walks_int_duz=64,
                mesh_dir=mesh_dir, save_prefix="reswost_l4",
                checkpoint_specs=MAIN_CHECKPOINTS_L4, remesh_fracs=MAIN_REMESH_FRACS,
                shape_opt_save_path=mesh_dir / "reswost_l4_100_shape_opt.npz",
                backend=args.backend,
            )
            state["reswost_l4"] = rw_sum

        if args.only_method in ("both", "vanilla"):
            _, _, _, van_sum = run_l4_optimization(
                "vanilla_l4_360s",
                sc_init, sc_gt, v_init, f_init, u_ref, se_ref, areas_box,
                use_cv=False, budget_s=args.budget,
                walks_box=64, batch_faces=512, walks_scalar=64, walks_tan=32,
                walks_cyl_vol=16, walks_cyl_lat=64, walks_int_lam=64, walks_int_duz=128,
                seed_offset=640_000, mesh_dir=mesh_dir, save_prefix="vanilla_l4",
                checkpoint_specs=MAIN_CHECKPOINTS_L4, remesh_fracs=MAIN_REMESH_FRACS,
                backend=args.backend,
            )
            state["vanilla_l4"] = van_sum

    if args.stage in ("ceiling", "all"):
        rw100 = mesh_dir / "reswost_l4_100.obj"
        if not rw100.exists():
            raise FileNotFoundError(f"Missing {rw100}; run --stage main first")
        v_c0, f_c0 = load_obj(rw100)
        rw_prev = state.get("reswost_l4", {})
        if "final_params" in rw_prev:
            sc_c0 = scene_from_params_dict(rw_prev["final_params"], sc_gt)
        else:
            sidecar = json.loads(rw100.with_suffix(".json").read_text(encoding="utf-8"))
            sc_c0 = scene_from_params_dict(sidecar["scene_params"], sc_gt)
        _, _, _, ceil_sum = run_l4_optimization(
            "reswost_l4_ceiling",
            sc_c0, sc_gt, v_c0, f_c0, u_ref, se_ref, areas_box,
            use_cv=True, budget_s=args.ceiling_budget,
            walks_box=128, batch_faces=0, walks_scalar=8, walks_tan=4,
            walks_scalar_adj=10, walks_tan_adj=4,
            walks_cyl_vol=16, walks_cyl_lat=48, walks_int_lam=48, walks_int_duz=96,
            lr_shape=0.008, lr_log_scalar=0.25 * 0.058, lr_cyl_geom=0.25 * 0.0060,
            schedule_mode="ceiling", fvm_grid=CEILING_FVM_GRID,
            seed_offset=840_000, mesh_dir=mesh_dir, save_prefix="reswost_l4",
            checkpoint_specs=CEILING_CHECKPOINTS_L4, remesh_fracs=CEILING_REMESH_FRACS,
            ceil_lr_log_end=0.06 * 0.058, ceil_lr_geom_end=0.06 * 0.0060,
            scalar_opt_init_state=rw_prev.get("scalar_opt_state"),
            shape_opt_init_path=mesh_dir / "reswost_l4_100_shape_opt.npz",
            time_offset_s=float(rw_prev.get("elapsed_s", args.budget)),
            step_offset=int(rw_prev.get("steps", 0)),
            log_every=5,
            backend=args.backend,
        )
        state["reswost_l4_ceiling"] = ceil_sum

    (out_dir / "run_state.json").write_text(json.dumps(state, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    # Score saved checkpoints with score_l4_checkpoint and emit renderer-compatible metrics.json
    m_spot = LBVH.build(v_spot, f_spot)
    init_score, u_init_cv, _ = score_l4_checkpoint(
        sc_init, sc_gt, v_spot, f_spot, m_spot, u_ref, se_ref, areas_box, v_init, f_init,
        label="init", seed_cv=920_000, seed_raw=930_000, backend=args.backend,
    )
    blind_scores: dict[str, object] = {"init": init_score}
    box_fields: dict[str, np.ndarray] = {
        "gt": np.asarray(u_ref, dtype=np.float32),
        "init": np.asarray(u_init_cv, dtype=np.float32),
    }
    seed_idx = 1
    for run_key, run_sum in state.items():
        scored_list: list[dict[str, object]] = []
        for ck in run_sum.get("checkpoints", []):
            ck_mesh_path = out_dir / str(ck["path"])
            if not ck_mesh_path.is_file():
                continue
            v_ck, f_ck = load_obj(ck_mesh_path)
            sc_ck = scene_from_params_dict(ck["scene_params"], sc_gt)
            tag = str(ck["tag"])
            lbl = run_key if run_key.endswith(f"_{tag}") else f"{run_key}_{tag}"
            rec, u_ck_cv, _ = score_l4_checkpoint(
                sc_ck, sc_gt, v_spot, f_spot, m_spot, u_ref, se_ref, areas_box, v_ck, f_ck,
                label=lbl,
                seed_cv=920_000 + seed_idx,
                seed_raw=(930_000 + seed_idx) if tag in RAW_SCORE_TAGS else None,
                backend=args.backend,
            )
            rec["checkpoint"] = ck
            scored_list.append(rec)
            box_fields[lbl] = np.asarray(u_ck_cv, dtype=np.float32)
            seed_idx += 1
        blind_scores[run_key] = scored_list

    box_fields_path = out_dir / "box_fields.npz"
    np.savez_compressed(box_fields_path, **box_fields)

    metrics_payload = {
        "gpu_device": metal_device_info() if args.backend == "metal" else "CPU",
        "physics": {
            "box_lo": list(sc_gt.box_lo),
            "box_hi": list(sc_gt.box_hi),
            "z_int": float(sc_gt.z_int),
            "k2": float(sc_gt.k2),
            "beta_box": float(sc_gt.beta_box),
            "u_cow": float(sc_gt.u_cow),
            "gt_params": scene_params_dict(sc_gt),
            "init_params": scene_params_dict(sc_init),
        },
        "u_ref": uref_meta,
        "runs": state,
        "blind_scores": blind_scores,
        "box_fields_path": box_fields_path.name,
        "box_fields_keys": sorted(box_fields.keys()),
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics_payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"[spot_robin] Saved run state & scored metrics -> {out_dir / 'run_state.json'}, {out_dir / 'metrics.json'}", flush=True)


if __name__ == "__main__":
    main()
