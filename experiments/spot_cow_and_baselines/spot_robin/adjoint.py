"""Simultaneous 4-Target Moving-Robin Joint Adjoint Engine (App. D.3 Spot Cow).

Computes strictly 3-stream-independent unbiased gradients for all 4 simultaneously mismatched
inverse blocks on RobinCowScene.v3():
  - Block 1 (shape): Moving-Robin Hadamard vertex gradient (normal/curvature + tangential)
  - Block 2 (cyl):   Layer-0 cylindrical heater source (q_cyl, cyl_cx, cyl_cy, cyl_r)
  - Block 3 (k1):    Green-reduced matched-manifold baseplate conductivity k1
                     reusing cyl_int from Block 2 + LBVH-clamped one-sided d_z u^+ on Gamma
  - Block 4 (h_cow): Cow Robin transfer coefficient h_cow (strictly 0 extra walks, sharing
                     exact Horvitz-Thompson surface (u, lam) from Block 1)

Strict 3-stream statistical isolation per step:
  - Stream 0 (seed_res, stream=0): outer-box residual e_box = u_cur - u_ref (CV uses sp_u
    built solely from deterministic geometry & params).
  - Adjoint FVM prior (use_cv=True): reuses the single assembled CSR matrix A from
    CoarseFVMOperator with Stream 0's e_box -> sp_lam (100% independent of Streams 1 & 2).
  - Stream 1 (seed_adj, stream=1): all adjoint lambda evaluations across disjoint query_ids.
  - Stream 2 (seed_pri, stream=2): all primal u evaluations across disjoint query_ids.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
from pathlib import Path
import time

import numpy as np

from .fvm_prior import CoarseFVMOperator, DEFAULT_FVM_GRID
from .metal import (
    BSpline2Layer,
    LBVH,
    RobinProblem,
    cross_fit_cv,
    eval_box_faces,
    eval_box_faces_cv,
    eval_points,
    eval_points_cv,
    eval_stencil,
    eval_stencil_cv,
    lbvh_ray_dist,
    mesh_contains,
)
from .scene import DEFAULT_INIT_SPHERE_OBJ, PACKAGE_DIR, RobinCowScene, load_obj

# ---------------------------------------------------------------------------
# Locked L4 Paths, Solver Defaults & Parameter Ordering
# ---------------------------------------------------------------------------

L4_DATA_DIR = PACKAGE_DIR / "data"
L4_INIT_SPHERE_OBJ = DEFAULT_INIT_SPHERE_OBJ
L4_UREF_PATH = L4_DATA_DIR / "u_ref_spot.npz"

L4_FACE_RES = 32
L4_FLAT_RADIUS_BOX = 0.015  # L1 / 3 for thin L1 = 0.045 ceramic baseplate
L4_FLAT_RADIUS_COW = 0.008
L4_MAX_STEPS = 8192
L4_RR_THRESHOLD = 0.25

L4_DELTA_N_S = 1e-4
L4_DELTA_TAN = 0.006
L4_MIN_DELTA_N_T = 4e-4
L4_SAGITTA_FACTOR = 0.75
L4_BETA_MAX = 1.25

L4_Z_INT_MARGIN = 0.008  # z_floor = z_int + 0.008 = -0.292
L4_WALL_MARGIN = 0.012

L4_DEFAULT_FVM_GRID: tuple[int, int, int, int] = DEFAULT_FVM_GRID
L4_DEFAULT_CYL_VOL_QUAD: tuple[int, int, int] = (8, 24, 6)
L4_DEFAULT_CYL_LAT_QUAD: tuple[int, int] = (24, 4)
L4_DEFAULT_INT_QUAD: tuple[int, int] = (16, 12)
L4_DEFAULT_INT_DZ = 0.0035

L4_QUERY_ID_CYL_VOL = 100_000
L4_QUERY_ID_CYL_LAT = 200_000
L4_QUERY_ID_INT = 300_000

L4_PARAM_NAMES: tuple[str, ...] = ("q_cyl", "cyl_cx", "cyl_cy", "cyl_r", "k1", "h_cow")
L4_OPT_NAMES: tuple[str, ...] = ("log_q_cyl", "cyl_cx", "cyl_cy", "cyl_r", "log_k1", "log_h_cow")
L4_LOG_MASK: tuple[bool, ...] = (True, False, False, False, True, True)


# ---------------------------------------------------------------------------
# Stream Isolation, Quadrature, Geometry & Curvature Helpers
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AdjointSeeds:
    """Explicit mutually disjoint (seed, stream) pairs for residual, adjoint, and primal."""

    residual: tuple[int, int] = (1001, 0)
    adjoint: tuple[int, int] = (2002, 1)
    primal: tuple[int, int] = (3003, 2)

    def __post_init__(self) -> None:
        pairs = (self.residual, self.adjoint, self.primal)
        if len(set(pairs)) != 3:
            raise ValueError(f"AdjointSeeds must use three distinct (seed, stream) pairs, got {pairs}")


def face_cell_areas(scene: RobinCowScene, res_u: int, res_v: int) -> np.ndarray:
    """Return exact cell areas shaped (6, res_u, res_v) in (x-, x+, y-, y+, z-, z+) order."""
    lx, ly, lz = scene.box_extent
    areas = np.empty((6, int(res_u), int(res_v)), dtype=np.float64)
    areas[0] = (ly / res_u) * (lz / res_v)
    areas[1] = (ly / res_u) * (lz / res_v)
    areas[2] = (lx / res_u) * (lz / res_v)
    areas[3] = (lx / res_u) * (lz / res_v)
    areas[4] = (lx / res_u) * (ly / res_v)
    areas[5] = (lx / res_u) * (ly / res_v)
    return areas


def apply_box_weights(e_box: np.ndarray, weights: np.ndarray | None = None) -> np.ndarray:
    """Optionally apply face or per-cell objective weights to residual grid e_box (6, ru, rv)."""
    arr = np.asarray(e_box, dtype=np.float64)
    if arr.ndim != 3 or arr.shape[0] != 6:
        raise ValueError(f"Expected e_box with shape (6, ru, rv), got {arr.shape}")
    if weights is None:
        return arr.copy()
    w = np.asarray(weights, dtype=np.float64)
    if w.shape == (6,):
        w = w[:, None, None]
    return np.broadcast_to(w, arr.shape) * arr


def compute_unbiased_loss(
    u_mean: np.ndarray,
    u_se: np.ndarray,
    u_ref: np.ndarray,
    se_ref: np.ndarray,
    areas: np.ndarray,
) -> dict[str, float]:
    """Unbiased outer-box MSE loss subtracting independent estimation variance."""
    diff = u_mean - u_ref
    d2 = diff * diff
    v = u_se * u_se + se_ref * se_ref
    term = d2 - v
    raw = 0.5 * float(np.sum(areas * d2))
    bias = 0.5 * float(np.sum(areas * v))
    unbiased = raw - bias
    var_term = 4.0 * np.maximum(0.0, term) * v + 2.0 * (v * v)
    se = 0.5 * math.sqrt(float(np.sum((areas * areas) * var_term)))
    return {"unbiased": unbiased, "raw": raw, "bias_corr": bias, "se": se}


def _indep_product_var(
    mean_x: np.ndarray,
    se_x: np.ndarray,
    mean_y: np.ndarray,
    se_y: np.ndarray,
) -> np.ndarray:
    vx = se_x * se_x
    vy = se_y * se_y
    return np.maximum(0.0, mean_x * mean_x * vy + mean_y * mean_y * vx + vx * vy)


def _gauss_legendre_interval(n: int, lo: float, hi: float) -> tuple[np.ndarray, np.ndarray]:
    nodes, weights = np.polynomial.legendre.leggauss(int(n))
    mid = 0.5 * (lo + hi)
    half = 0.5 * (hi - lo)
    return mid + half * nodes, half * weights


def _ray_box_zint_clearance(
    origins: np.ndarray,
    directions: np.ndarray,
    scene: RobinCowScene,
    *,
    has_interface: bool = True,
) -> np.ndarray:
    """Distance from each origin along each direction to the box walls (and z_int plane)."""
    orig = np.asarray(origins, dtype=np.float64)
    dirs = np.asarray(directions, dtype=np.float64)
    lo = np.asarray(scene.box_lo, dtype=np.float64)
    hi = np.asarray(scene.box_hi, dtype=np.float64)
    dist = np.full(len(orig), np.inf, dtype=np.float64)
    for ax in range(3):
        d = dirs[:, ax]
        pos = d > 1e-12
        neg = d < -1e-12
        if np.any(pos):
            dist[pos] = np.minimum(dist[pos], (hi[ax] - orig[pos, ax]) / d[pos])
        if np.any(neg):
            dist[neg] = np.minimum(dist[neg], (lo[ax] - orig[neg, ax]) / d[neg])
    if has_interface:
        dz = dirs[:, 2]
        above = orig[:, 2] > scene.z_int
        below = orig[:, 2] < scene.z_int
        m_down = above & (dz < -1e-12)
        m_up = below & (dz > 1e-12)
        if np.any(m_down):
            dist[m_down] = np.minimum(dist[m_down], (scene.z_int - orig[m_down, 2]) / dz[m_down])
        if np.any(m_up):
            dist[m_up] = np.minimum(dist[m_up], (scene.z_int - orig[m_up, 2]) / dz[m_up])
    return np.maximum(0.0, dist)


def triangle_geometry(
    vertices: np.ndarray,
    faces: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (centroids, areas, n_obj, t1, t2) for triangle mesh (V, 3), (F, 3)."""
    v = np.asarray(vertices, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    va, vb, vc = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    centroids = (va + vb + vc) / 3.0
    cr = np.cross(vb - va, vc - va)
    dbl_area = np.linalg.norm(cr, axis=1)
    areas = 0.5 * dbl_area
    n_obj = cr / dbl_area[:, None]
    helper = np.where(
        np.abs(n_obj[:, 0:1]) < 0.9,
        np.array([[1.0, 0.0, 0.0]], dtype=np.float64),
        np.array([[0.0, 1.0, 0.0]], dtype=np.float64),
    )
    t1 = np.cross(helper, n_obj)
    t1 /= np.linalg.norm(t1, axis=1, keepdims=True)
    t2 = np.cross(n_obj, t1)
    return centroids, areas, n_obj, t1, t2


def cotangent_mean_curvature(
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    dual: str = "mixed",
) -> np.ndarray:
    """Discrete vertex outward additive mean curvature H_obj = kappa_1 + kappa_2."""
    if dual not in ("mixed", "barycentric"):
        raise ValueError(f"Unsupported dual area type {dual!r}; expected 'mixed' or 'barycentric'")
    v = np.asarray(vertices, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    n_verts = len(v)
    i0, i1, i2 = f[:, 0], f[:, 1], f[:, 2]
    v0, v1, v2 = v[i0], v[i1], v[i2]

    e01, e02 = v1 - v0, v2 - v0
    e12, e10 = v2 - v1, v0 - v1
    e20, e21 = v0 - v2, v1 - v2

    cr = np.cross(e01, e02)
    dbl_area = np.maximum(np.linalg.norm(cr, axis=1), 1e-30)
    tri_area = 0.5 * dbl_area
    tri_n = cr / dbl_area[:, None]

    cot0 = np.einsum("ij,ij->i", e01, e02) / dbl_area
    cot1 = np.einsum("ij,ij->i", e12, e10) / dbl_area
    cot2 = np.einsum("ij,ij->i", e20, e21) / dbl_area

    d01 = np.einsum("ij,ij->i", e01, e01)
    d12 = np.einsum("ij,ij->i", e12, e12)
    d20 = np.einsum("ij,ij->i", e20, e20)
    l01 = np.maximum(np.sqrt(d01), 1e-30)
    l12 = np.maximum(np.sqrt(d12), 1e-30)
    l20 = np.maximum(np.sqrt(d20), 1e-30)
    ang0 = np.arccos(np.clip(np.einsum("ij,ij->i", e01, e02) / (l01 * l20), -1.0, 1.0))
    ang1 = np.arccos(np.clip(np.einsum("ij,ij->i", e12, e10) / (l12 * l01), -1.0, 1.0))
    ang2 = np.arccos(np.clip(np.einsum("ij,ij->i", e20, e21) / (l20 * l12), -1.0, 1.0))

    v_norm = np.zeros((n_verts, 3), dtype=np.float64)
    np.add.at(v_norm, i0, ang0[:, None] * tri_n)
    np.add.at(v_norm, i1, ang1[:, None] * tri_n)
    np.add.at(v_norm, i2, ang2[:, None] * tri_n)
    v_norm /= np.maximum(np.linalg.norm(v_norm, axis=1, keepdims=True), 1e-30)

    dual_area = np.zeros(n_verts, dtype=np.float64)
    if dual == "barycentric":
        third_area = tri_area / 3.0
        np.add.at(dual_area, i0, third_area)
        np.add.at(dual_area, i1, third_area)
        np.add.at(dual_area, i2, third_area)
    else:
        a0 = 0.125 * (d01 * cot2 + d20 * cot1)
        a1 = 0.125 * (d12 * cot0 + d01 * cot2)
        a2 = 0.125 * (d20 * cot1 + d12 * cot0)
        obt0, obt1, obt2 = cot0 < 0.0, cot1 < 0.0, cot2 < 0.0
        obt = obt0 | obt1 | obt2
        a0 = np.where(obt, np.where(obt0, 0.5 * tri_area, 0.25 * tri_area), a0)
        a1 = np.where(obt, np.where(obt1, 0.5 * tri_area, 0.25 * tri_area), a1)
        a2 = np.where(obt, np.where(obt2, 0.5 * tri_area, 0.25 * tri_area), a2)
        np.add.at(dual_area, i0, a0)
        np.add.at(dual_area, i1, a1)
        np.add.at(dual_area, i2, a2)

    hn = np.zeros((n_verts, 3), dtype=np.float64)
    np.add.at(hn, i0, 0.5 * (cot2[:, None] * (v0 - v1) + cot1[:, None] * (v0 - v2)))
    np.add.at(hn, i1, 0.5 * (cot0[:, None] * (v1 - v2) + cot2[:, None] * (v1 - v0)))
    np.add.at(hn, i2, 0.5 * (cot1[:, None] * (v2 - v0) + cot0[:, None] * (v2 - v1)))

    return np.einsum("ij,ij->i", hn, v_norm) / np.maximum(dual_area, 1e-30)


def face_mean_curvature(vertex_h_obj: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Average vertex mean curvature values onto triangle centroids."""
    return np.asarray(vertex_h_obj, dtype=np.float64)[np.asarray(faces, dtype=np.int64)].mean(axis=1)


def surface_area(vertices: np.ndarray, faces: np.ndarray) -> float:
    """Total triangle surface area."""
    v = np.asarray(vertices, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    va, vb, vc = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    return float(0.5 * np.sum(np.linalg.norm(np.cross(vb - va, vc - va), axis=1)))


def _cylinder_volume_quadrature(
    scene: RobinCowScene,
    nr: int,
    nphi: int,
    nz: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Stratified Gauss-Legendre volume quadrature inside the Layer-0 circular cylinder."""
    s_nodes, s_wts = _gauss_legendre_interval(nr, 0.0, 1.0)
    r_nodes = scene.cyl_r * np.sqrt(s_nodes)
    r_wts = 0.5 * (scene.cyl_r**2) * s_wts
    dphi = 2.0 * math.pi / nphi
    phi_nodes = (np.arange(nphi, dtype=np.float64) + 0.5) * dphi
    z_nodes, z_wts = _gauss_legendre_interval(nz, scene.cyl_z_lo, scene.cyl_z_hi)

    rr, pp, zz = np.meshgrid(r_nodes, phi_nodes, z_nodes, indexing="ij")
    wr, wz = np.meshgrid(r_wts, z_wts, indexing="ij")
    weights = np.broadcast_to((wr * wz)[:, None, :] * dphi, rr.shape).ravel()
    pts = np.column_stack(
        [
            scene.cyl_cx + (rr * np.cos(pp)).ravel(),
            scene.cyl_cy + (rr * np.sin(pp)).ravel(),
            zz.ravel(),
        ]
    )
    return pts, weights


def _cylinder_lateral_quadrature(
    scene: RobinCowScene,
    nphi: int,
    nz: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Gauss-Legendre x uniform angular quadrature on the cylinder lateral surface r = cyl_r."""
    dphi = 2.0 * math.pi / nphi
    phi_nodes = (np.arange(nphi, dtype=np.float64) + 0.5) * dphi
    z_nodes, z_wts = _gauss_legendre_interval(nz, scene.cyl_z_lo, scene.cyl_z_hi)

    pp, zz = np.meshgrid(phi_nodes, z_nodes, indexing="ij")
    cp = np.cos(pp).ravel()
    sp = np.sin(pp).ravel()
    weights = np.broadcast_to((scene.cyl_r * dphi) * z_wts[None, :], pp.shape).ravel()
    pts = np.column_stack(
        [
            scene.cyl_cx + scene.cyl_r * cp,
            scene.cyl_cy + scene.cyl_r * sp,
            zz.ravel(),
        ]
    )
    return pts, weights, cp, sp


# ---------------------------------------------------------------------------
# Surface Stencils, Field Evaluation & Shape Gradient Assembly
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SurfaceStencils:
    """Clamped exterior surface scalar and symmetric tangential difference stencils."""

    centroids: np.ndarray
    areas: np.ndarray
    n_obj: np.ndarray
    t1: np.ndarray
    t2: np.ndarray
    h_obj_face: np.ndarray
    p_scalar: np.ndarray
    delta_n_s: np.ndarray
    p_tan_base: np.ndarray
    delta_n_t: np.ndarray
    h_t1: np.ndarray
    h_t2: np.ndarray
    stencil_t1: np.ndarray
    stencil_t2: np.ndarray
    weights_t1: np.ndarray
    weights_t2: np.ndarray
    n_clamped_t1: int
    n_clamped_t2: int


def sample_stratified_faces(
    areas: np.ndarray,
    batch_faces: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, bool]:
    """Unbiased systematic stratified area-weighted face mini-batch (exact full mesh when F <= B)."""
    n_faces = len(areas)
    perm = rng.permutation(n_faces)
    if batch_faces <= 0 or n_faces <= batch_faces:
        return perm.astype(np.int64), areas[perm].astype(np.float64, copy=True), False
    a_perm = areas[perm]
    a_total = float(np.sum(a_perm))
    cdf = np.cumsum(a_perm) / a_total
    cdf[-1] = 1.0
    u0 = float(rng.random())
    u = (u0 + np.arange(batch_faces, dtype=np.float64)) / float(batch_faces)
    pos = np.clip(np.searchsorted(cdf, u, side="right"), 0, n_faces - 1)
    idx = perm[pos].astype(np.int64)
    wts = np.full(batch_faces, a_total / float(batch_faces), dtype=np.float64)
    return idx, wts, True


def build_subset_stencils(
    scene: RobinCowScene,
    mesh: LBVH,
    vertices: np.ndarray,
    faces: np.ndarray,
    face_idx: np.ndarray,
    face_weights: np.ndarray,
    h_obj_face_full: np.ndarray,
    *,
    delta_n_s: float = L4_DELTA_N_S,
    delta_tan: float = L4_DELTA_TAN,
    min_delta_n_t: float = L4_MIN_DELTA_N_T,
    sagitta_factor: float = L4_SAGITTA_FACTOR,
    has_interface: bool = True,
    backend: str = "metal",
) -> tuple[SurfaceStencils, dict[str, float | int]]:
    """Build exterior scalar & symmetric tangential stencils for face subset face_idx against full LBVH."""
    sub_faces = faces[face_idx]
    centroids, _areas_raw, n_obj, t1, t2 = triangle_geometry(vertices, sub_faces)
    h_obj_f = np.asarray(h_obj_face_full[face_idx], dtype=np.float64)
    ign = face_idx.astype(np.int32)

    clear_n = _ray_box_zint_clearance(centroids, n_obj, scene, has_interface=has_interface)
    ray_n = lbvh_ray_dist(mesh, centroids, n_obj, limit=clear_n, ignore_tri=ign, backend=backend).astype(np.float64)
    lim_n = np.minimum(ray_n, clear_n)
    max_n = 0.4 * lim_n
    lo = np.asarray(scene.box_lo, dtype=np.float64)
    hi = np.asarray(scene.box_hi, dtype=np.float64)

    def _out_of_box(pts: np.ndarray) -> np.ndarray:
        bad = np.any(pts <= lo, axis=1) | np.any(pts >= hi, axis=1)
        if has_interface:
            bad |= pts[:, 2] <= scene.z_int
        return bad

    dn_s = np.minimum(float(delta_n_s), max_n)
    p_scalar = centroids + dn_s[:, None] * n_obj
    ins_s = mesh_contains(mesh, p_scalar, backend=backend) | _out_of_box(p_scalar)
    for _ in range(12):
        if not np.any(ins_s):
            break
        dn_s[ins_s] = np.minimum(dn_s[ins_s] * 1.5 + 1e-5, 0.85 * lim_n[ins_s])
        p_scalar[ins_s] = centroids[ins_s] + dn_s[ins_s, None] * n_obj[ins_s]
        ins_s = mesh_contains(mesh, p_scalar, backend=backend) | _out_of_box(p_scalar)

    nom_dn_t = np.maximum(float(min_delta_n_t), float(sagitta_factor) * (delta_tan**2) * np.maximum(0.0, h_obj_f))
    dn_t = np.minimum(nom_dn_t, max_n)
    p0 = centroids + dn_t[:, None] * n_obj
    ins_0 = mesh_contains(mesh, p0, backend=backend) | _out_of_box(p0)
    for _ in range(12):
        if not np.any(ins_0):
            break
        dn_t[ins_0] = np.minimum(dn_t[ins_0] * 1.5 + 1e-5, 0.85 * lim_n[ins_0])
        p0[ins_0] = centroids[ins_0] + dn_t[ins_0, None] * n_obj[ins_0]
        ins_0 = mesh_contains(mesh, p0, backend=backend) | _out_of_box(p0)

    n_bad_scalar = int(np.sum(ins_s))
    n_bad_base = int(np.sum(ins_0))
    weights_eff = np.asarray(face_weights, dtype=np.float64).copy()
    safe_fallback = np.array([scene.box_hi[0] - 0.01, scene.box_hi[1] - 0.01, scene.box_hi[2] - 0.01], dtype=np.float64)
    if n_bad_scalar > 0:
        p_scalar[ins_s] = safe_fallback
        weights_eff[ins_s] = 0.0
    if n_bad_base > 0:
        p0[ins_0] = safe_fallback

    def _build_axis(t_dir: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, int, int]:
        c_pos = _ray_box_zint_clearance(p0, t_dir, scene, has_interface=has_interface)
        c_neg = _ray_box_zint_clearance(p0, -t_dir, scene, has_interface=has_interface)
        r_pos = lbvh_ray_dist(mesh, p0, t_dir, limit=c_pos, ignore_tri=-1, backend=backend).astype(np.float64)
        r_neg = lbvh_ray_dist(mesh, p0, -t_dir, limit=c_neg, ignore_tri=-1, backend=backend).astype(np.float64)
        h = np.minimum(float(delta_tan), 0.45 * np.minimum(np.minimum(r_pos, c_pos), np.minimum(r_neg, c_neg)))
        for _ in range(24):
            p_pos = (p0 + h[:, None] * t_dir).astype(np.float32)
            p_neg = (p0 - h[:, None] * t_dir).astype(np.float32)
            bad = mesh_contains(mesh, p_pos, backend=backend) | mesh_contains(mesh, p_neg, backend=backend)
            bad |= _out_of_box(p_pos) | _out_of_box(p_neg)
            if not np.any(bad):
                break
            h[bad] *= 0.5
        p_pos_f = (p0 + h[:, None] * t_dir).astype(np.float32)
        p_neg_f = (p0 - h[:, None] * t_dir).astype(np.float32)
        still_bad = (
            ins_0
            | mesh_contains(mesh, p_pos_f, backend=backend)
            | mesh_contains(mesh, p_neg_f, backend=backend)
            | _out_of_box(p_pos_f)
            | _out_of_box(p_neg_f)
            | (h <= 1e-12)
        )
        n_bad = int(np.sum(still_bad))
        if n_bad > 0:
            p_pos_f[still_bad] = p0[still_bad].astype(np.float32)
            p_neg_f[still_bad] = p0[still_bad].astype(np.float32)
        n_clamped = int(np.sum((~still_bad) & (h < float(delta_tan) * (1.0 - 1e-6))))
        n_tight = int(np.sum((~still_bad) & (h < 0.1 * float(delta_tan))))
        inv_2h = np.where(still_bad, 0.0, 0.5 / np.maximum(h, 1e-12)).astype(np.float32)
        st_pts = np.stack([p_pos_f, p_neg_f], axis=1)
        st_wts = np.stack([inv_2h, -inv_2h], axis=1)
        return h, st_pts, st_wts, n_clamped, n_tight, n_bad

    h_t1, st_t1, wt_t1, nc1, nt1, nb1 = _build_axis(t1)
    h_t2, st_t2, wt_t2, nc2, nt2, nb2 = _build_axis(t2)
    valid_h = np.concatenate([h_t1[wt_t1[:, 0] > 0], h_t2[wt_t2[:, 0] > 0]])
    min_h = float(np.min(valid_h)) if len(valid_h) > 0 else 0.0

    stencils = SurfaceStencils(
        centroids=centroids,
        areas=weights_eff,
        n_obj=n_obj,
        t1=t1,
        t2=t2,
        h_obj_face=h_obj_f,
        p_scalar=p_scalar,
        delta_n_s=dn_s,
        p_tan_base=p0,
        delta_n_t=dn_t,
        h_t1=h_t1,
        h_t2=h_t2,
        stencil_t1=st_t1,
        stencil_t2=st_t2,
        weights_t1=wt_t1,
        weights_t2=wt_t2,
        n_clamped_t1=nc1,
        n_clamped_t2=nc2,
    )
    stats = {
        "n_clamped_t1": nc1,
        "n_clamped_t2": nc2,
        "n_tight_tan": nt1 + nt2,
        "min_h_tan": min_h,
        "n_bad_scalar": n_bad_scalar,
        "n_bad_base": n_bad_base,
        "n_bad_tan": nb1 + nb2,
        "n_bad_total": n_bad_scalar + n_bad_base + nb1 + nb2,
    }
    return stencils, stats


def eval_surface_fields_mode(
    problem: RobinProblem,
    mesh: LBVH,
    stencils: SurfaceStencils,
    walks_scalar: int,
    walks_tan: int,
    *,
    use_cv: bool,
    spline: BSpline2Layer | None = None,
    robin_grid: np.ndarray | None = None,
    target_value: float = 0.0,
    seed: int = 0,
    stream: int = 0,
    beta_max: float = L4_BETA_MAX,
    backend: str = "metal",
) -> dict[str, object]:
    """Evaluate Robin-pulled-back surface (u, gt1, gt2) with decoupled 2-fold CV or raw walks."""
    n_q = len(stencils.centroids)
    mu = problem.h_cow / problem.k2
    q0 = np.arange(n_q, dtype=np.uint32)
    q1 = q0 + np.uint32(n_q)
    q2 = q0 + np.uint32(2 * n_q)

    t0 = time.perf_counter()
    if use_cv:
        ts = eval_points_cv(
            problem, stencils.p_scalar, walks_scalar, mesh=mesh, robin_grid=robin_grid,
            spline=spline, query_ids=q0, seed=seed, stream=stream, backend=backend,
        )
        tt1 = eval_stencil_cv(
            problem, stencils.stencil_t1, stencils.weights_t1, walks_tan, mesh=mesh, robin_grid=robin_grid,
            spline=spline, query_ids=q1, seed=seed, stream=stream, backend=backend,
        )
        tt2 = eval_stencil_cv(
            problem, stencils.stencil_t2, stencils.weights_t2, walks_tan, mesh=mesh, robin_grid=robin_grid,
            spline=spline, query_ids=q2, seed=seed, stream=stream, backend=backend,
        )
        cs = cross_fit_cv(ts, beta_max=beta_max)
        ct1 = cross_fit_cv(tt1, beta_max=beta_max)
        ct2 = cross_fit_cv(tt2, beta_max=beta_max)
        m_s, se_s = cs["estimate"], cs["stderr"]
        m_t1, se_t1 = ct1["estimate"], ct1["stderr"]
        m_t2, se_t2 = ct2["estimate"], ct2["stderr"]
        cv_info = {
            "beta_s": cs["beta_mean"],
            "vr_s": cs["vr_walk"],
            "beta_t1": ct1["beta_mean"],
            "vr_t1": ct1["vr_walk"],
            "beta_t2": ct2["beta_mean"],
            "vr_t2": ct2["vr_walk"],
        }
    else:
        ts = eval_points(
            problem, stencils.p_scalar, walks_scalar, mesh=mesh, robin_grid=robin_grid,
            query_ids=q0, seed=seed, stream=stream, backend=backend,
        )
        tt1 = eval_stencil(
            problem, stencils.stencil_t1, stencils.weights_t1, walks_tan, mesh=mesh, robin_grid=robin_grid,
            query_ids=q1, seed=seed, stream=stream, backend=backend,
        )
        tt2 = eval_stencil(
            problem, stencils.stencil_t2, stencils.weights_t2, walks_tan, mesh=mesh, robin_grid=robin_grid,
            query_ids=q2, seed=seed, stream=stream, backend=backend,
        )
        m_s, se_s = ts.mean, ts.stderr
        m_t1, se_t1 = tt1.mean, tt1.stderr
        m_t2, se_t2 = tt2.mean, tt2.stderr
        cv_info = {"beta_s": 0.0, "vr_s": 1.0, "beta_t1": 0.0, "vr_t1": 1.0, "beta_t2": 0.0, "vr_t2": 1.0}
    elapsed = time.perf_counter() - t0

    bad = ts.bad_weights + tt1.bad_weights + tt2.bad_weights
    trunc = ts.truncations + tt1.truncations + tt2.truncations
    if bad > 0:
        raise RuntimeError(f"eval_surface_fields_mode encountered {bad} bad walk weights")

    scale_s = 1.0 / (1.0 + stencils.delta_n_s * mu)
    val = (m_s + stencils.delta_n_s * mu * float(target_value)) * scale_s
    val_se = se_s * scale_s
    scale_t = (1.0 + 0.5 * stencils.h_obj_face * stencils.delta_n_t) / (1.0 + stencils.delta_n_t * mu)
    return {
        "val": val,
        "val_se": val_se,
        "gt1": m_t1 * scale_t,
        "gt1_se": se_t1 * scale_t,
        "gt2": m_t2 * scale_t,
        "gt2_se": se_t2 * scale_t,
        "elapsed_s": elapsed,
        "bad_weights": int(bad),
        "truncations": int(trunc),
        "cv": cv_info,
    }


def _project_shape_density(
    areas: np.ndarray,
    n_obj: np.ndarray,
    faces: np.ndarray,
    n_verts: int,
    nc: np.ndarray,
    nc_var: np.ndarray,
    tan: np.ndarray,
    tan_var: np.ndarray,
    mode_velocities: dict[str, np.ndarray] | None,
) -> tuple[np.ndarray, dict[str, dict[str, float]]]:
    """Assemble vertex outward gradient and mode directional derivatives with exact SE."""
    tot = nc + tan
    tot_var = nc_var + tan_var
    f_idx = np.asarray(faces, dtype=np.int64)
    g_vert_out = np.zeros((n_verts, 3), dtype=np.float64)
    contrib = -(areas * tot / 3.0)[:, None] * n_obj
    np.add.at(g_vert_out, f_idx[:, 0], contrib)
    np.add.at(g_vert_out, f_idx[:, 1], contrib)
    np.add.at(g_vert_out, f_idx[:, 2], contrib)

    modes_out: dict[str, dict[str, float]] = {}
    if mode_velocities is not None:
        for name, v_dot in mode_velocities.items():
            vd = np.asarray(v_dot, dtype=np.float64)
            vd_face = (vd[f_idx[:, 0]] + vd[f_idx[:, 1]] + vd[f_idx[:, 2]]) / 3.0
            v_n_omega = -np.einsum("ij,ij->i", vd_face, n_obj)
            w_f = areas * v_n_omega
            w_f2 = w_f * w_f
            nc_part = float(np.sum(w_f * nc))
            tan_part = float(np.sum(w_f * tan))
            total = nc_part + tan_part
            modes_out[name] = {
                "total": total,
                "normal_curv": nc_part,
                "tangential": tan_part,
                "se": float(math.sqrt(np.sum(w_f2 * tot_var))),
                "se_normal_curv": float(math.sqrt(np.sum(w_f2 * nc_var))),
                "se_tangential": float(math.sqrt(np.sum(w_f2 * tan_var))),
            }
    return g_vert_out, modes_out


def evaluate_shape_from_surface(
    scene: RobinCowScene,
    stencils: SurfaceStencils,
    faces: np.ndarray,
    n_verts: int,
    adj_surf: dict[str, object],
    pri_surf: dict[str, object],
    *,
    h_obj_face_override: np.ndarray | None = None,
    mode_velocities: dict[str, np.ndarray] | None = None,
) -> dict[str, object]:
    """Combine pre-evaluated independent surface adjoint and primal samples into shape + h_cow grads."""
    h_obj = stencils.h_obj_face if h_obj_face_override is None else np.asarray(h_obj_face_override, dtype=np.float64)
    h_omega = -h_obj
    k2 = scene.k2
    sig2 = scene.sigma2
    h_cow = scene.h_cow
    u_cow = scene.u_cow

    lam = adj_surf["val"]
    lam_se = adj_surf["val_se"]
    u = pri_surf["val"]
    u_se = pri_surf["val_se"]

    c_hc = (k2 * h_omega - h_cow) * (h_cow / k2)
    alpha = c_hc * u_cow
    beta = -sig2 - c_hc
    rhs_nc = alpha + beta * u
    rhs_nc_se = np.abs(beta) * u_se

    nc = lam * rhs_nc
    nc_var = _indep_product_var(lam, lam_se, rhs_nc, rhs_nc_se)

    t1_prod = adj_surf["gt1"] * pri_surf["gt1"]
    t2_prod = adj_surf["gt2"] * pri_surf["gt2"]
    tan = -k2 * (t1_prod + t2_prod)
    t1_var = _indep_product_var(adj_surf["gt1"], adj_surf["gt1_se"], pri_surf["gt1"], pri_surf["gt1_se"])
    t2_var = _indep_product_var(adj_surf["gt2"], adj_surf["gt2_se"], pri_surf["gt2"], pri_surf["gt2_se"])
    tan_var = (k2 * k2) * (t1_var + t2_var)

    g_vert_out, modes_out = _project_shape_density(
        stencils.areas, stencils.n_obj, faces, n_verts, nc, nc_var, tan, tan_var, mode_velocities,
    )

    # Zero-extra-walk h_cow gradient from the exact same surface (u, lam).
    diff_u = u_cow - u
    hcow_face = lam * diff_u
    hcow_var_face = _indep_product_var(lam, lam_se, diff_u, u_se)
    hcow_grad = float(np.sum(stencils.areas * hcow_face))
    hcow_se = float(math.sqrt(np.sum((stencils.areas**2) * hcow_var_face)))

    return {
        "g_vert_out": g_vert_out,
        "density_total": nc + tan,
        "density_normal_curv": nc,
        "density_tangential": tan,
        "modes": modes_out,
        "hcow_grad": hcow_grad,
        "hcow_se": hcow_se,
        "hcow_face": hcow_face,
    }


# ---------------------------------------------------------------------------
# Locked L4 GT & Initial States, Feasibility Bounds & Log-Space Helpers
# ---------------------------------------------------------------------------


def make_l4_gt_scene() -> RobinCowScene:
    """Return the locked L4 ground-truth scene: RobinCowScene.v3()."""
    return RobinCowScene.v3()


def make_l4_init_scene() -> RobinCowScene:
    """Return the locked 4-way simultaneously mismatched L4 initial scene (t = 0)."""
    return replace(
        RobinCowScene.v3(),
        q_cyl=70.0,
        cyl_cx=-0.02,
        cyl_cy=0.05,
        cyl_r=0.185,
        k1=1.00,
        h_cow=15.0,
    )


def load_l4_init_mesh(path: str | Path = L4_INIT_SPHERE_OBJ) -> tuple[np.ndarray, np.ndarray]:
    """Load the locked L4 volume-matched initial sphere mesh (V=606, F=1208)."""
    return load_obj(path)


def make_l4_problems(
    scene: RobinCowScene,
    *,
    face_res: int = L4_FACE_RES,
    max_steps: int = L4_MAX_STEPS,
    flat_radius_box: float = L4_FLAT_RADIUS_BOX,
    flat_radius_cow: float = L4_FLAT_RADIUS_COW,
    rr_threshold: float = L4_RR_THRESHOLD,
) -> tuple[RobinProblem, RobinProblem]:
    """Construct consistent primal and adjoint RobinProblem objects for any dynamic L4 scene."""
    prob_pri = RobinProblem.from_scene(
        scene,
        face_res=face_res,
        max_steps=max_steps,
        flat_radius_box=flat_radius_box,
        flat_radius_cow=flat_radius_cow,
        rr_threshold=rr_threshold,
    )
    prob_adj = RobinProblem.adjoint_from_scene(
        scene,
        face_res_u=face_res,
        face_res_v=face_res,
        max_steps=max_steps,
        flat_radius_box=flat_radius_box,
        flat_radius_cow=flat_radius_cow,
        rr_threshold=rr_threshold,
    )
    return prob_pri, prob_adj


@dataclass(frozen=True)
class L4Bounds:
    """Feasibility box & coupled cylinder clearance constraints for L4 optimization."""

    q_cyl_lo: float = 10.0
    q_cyl_hi: float = 600.0
    k1_lo: float = 0.05
    k1_hi: float = 5.0
    h_cow_lo: float = 2.0
    h_cow_hi: float = 100.0
    cyl_r_lo: float = 0.08
    cyl_r_hi: float = 0.25
    cyl_x_limit: float = 0.405
    cyl_y_limit: float = 0.245


L4_BOUNDS = L4Bounds()


def project_cylinder_feasible(
    cyl_cx: float,
    cyl_cy: float,
    cyl_r: float,
    *,
    bounds: L4Bounds = L4_BOUNDS,
) -> tuple[float, float, float]:
    """Exact Euclidean projection of (cyl_cx, cyl_cy, cyl_r) onto the convex feasible polytope."""
    cx0, cy0, r0 = float(cyl_cx), float(cyl_cy), float(cyl_r)
    a0, b0 = abs(cx0), abs(cy0)
    x_lim, y_lim = float(bounds.cyl_x_limit), float(bounds.cyl_y_limit)
    r_lo = float(bounds.cyl_r_lo)
    r_hi = min(float(bounds.cyl_r_hi), x_lim, y_lim)
    if r_lo > r_hi:
        raise ValueError(f"Inconsistent cylinder bounds: r_lo={r_lo} > r_hi_eff={r_hi}")
    if r_lo <= r0 <= r_hi and (a0 + r0 <= x_lim) and (b0 + r0 <= y_lim):
        return cx0, cy0, r0

    rx, ry = x_lim - a0, y_lim - b0
    r_knot_lo, r_knot_hi = min(rx, ry), max(rx, ry)
    candidates = (
        r_lo,
        r_hi,
        min(max(r0, r_lo), r_hi),
        min(max(r_knot_lo, r_lo), r_hi),
        min(max(r_knot_hi, r_lo), r_hi),
        min(max(0.5 * (r0 + r_knot_lo), r_lo), r_hi),
        min(max((r0 + rx + ry) / 3.0, r_lo), r_hi),
    )

    def _obj(rv: float) -> float:
        ex = max(0.0, a0 + rv - x_lim)
        ey = max(0.0, b0 + rv - y_lim)
        dr = rv - r0
        return dr * dr + ex * ex + ey * ey

    r_star = min(candidates, key=_obj)
    a_star = max(0.0, min(a0, x_lim - r_star))
    b_star = max(0.0, min(b0, y_lim - r_star))
    if a_star + r_star > x_lim:
        a_star = max(0.0, math.nextafter(x_lim - r_star, -math.inf))
    if b_star + r_star > y_lim:
        b_star = max(0.0, math.nextafter(y_lim - r_star, -math.inf))

    cx_star = math.copysign(a_star, cx0) if a_star > 0.0 else 0.0
    cy_star = math.copysign(b_star, cy0) if b_star > 0.0 else 0.0
    return cx_star, cy_star, r_star


def clamp_l4_params(
    q_cyl: float,
    cyl_cx: float,
    cyl_cy: float,
    cyl_r: float,
    k1: float,
    h_cow: float,
    *,
    bounds: L4Bounds = L4_BOUNDS,
) -> dict[str, float]:
    """Clamp all 6 non-shape L4 physical parameters onto the feasible region."""
    q_c = float(np.clip(float(q_cyl), bounds.q_cyl_lo, bounds.q_cyl_hi))
    k1_c = float(np.clip(float(k1), bounds.k1_lo, bounds.k1_hi))
    h_c = float(np.clip(float(h_cow), bounds.h_cow_lo, bounds.h_cow_hi))
    cx_c, cy_c, r_c = project_cylinder_feasible(cyl_cx, cyl_cy, cyl_r, bounds=bounds)
    return {
        "q_cyl": q_c,
        "cyl_cx": cx_c,
        "cyl_cy": cy_c,
        "cyl_r": r_c,
        "k1": k1_c,
        "h_cow": h_c,
    }


def clamp_l4_scene(scene: RobinCowScene, *, bounds: L4Bounds = L4_BOUNDS) -> RobinCowScene:
    """Return a copy of scene with all L4 physics parameters clamped into bounds."""
    clamped = clamp_l4_params(
        scene.q_cyl, scene.cyl_cx, scene.cyl_cy, scene.cyl_r, scene.k1, scene.h_cow, bounds=bounds
    )
    return replace(scene, **clamped)


def check_l4_feasible(scene: RobinCowScene, *, bounds: L4Bounds = L4_BOUNDS, tol: float = 1e-12) -> bool:
    """Return True iff all L4 scalar/cylinder parameters satisfy bounds."""
    return bool(
        bounds.q_cyl_lo - tol <= scene.q_cyl <= bounds.q_cyl_hi + tol
        and bounds.k1_lo - tol <= scene.k1 <= bounds.k1_hi + tol
        and bounds.h_cow_lo - tol <= scene.h_cow <= bounds.h_cow_hi + tol
        and bounds.cyl_r_lo - tol <= scene.cyl_r <= bounds.cyl_r_hi + tol
        and abs(scene.cyl_cx) + scene.cyl_r <= bounds.cyl_x_limit + tol
        and abs(scene.cyl_cy) + scene.cyl_r <= bounds.cyl_y_limit + tol
    )


def pack_l4_params(scene: RobinCowScene, *, log_space: bool = False) -> np.ndarray:
    """Pack (q_cyl, cyl_cx, cyl_cy, cyl_r, k1, h_cow) into a float64 vector of shape (6,)."""
    if log_space:
        if scene.q_cyl <= 0.0 or scene.k1 <= 0.0 or scene.h_cow <= 0.0:
            raise ValueError("log_space packing requires strictly positive (q_cyl, k1, h_cow)")
        return np.array(
            [math.log(scene.q_cyl), float(scene.cyl_cx), float(scene.cyl_cy),
             float(scene.cyl_r), math.log(scene.k1), math.log(scene.h_cow)],
            dtype=np.float64,
        )
    return np.array(
        [float(scene.q_cyl), float(scene.cyl_cx), float(scene.cyl_cy),
         float(scene.cyl_r), float(scene.k1), float(scene.h_cow)],
        dtype=np.float64,
    )


def unpack_l4_params(
    vec: np.ndarray,
    base_scene: RobinCowScene | None = None,
    *,
    log_space: bool = False,
    clamp: bool = True,
    bounds: L4Bounds = L4_BOUNDS,
) -> RobinCowScene:
    """Unpack a length-6 parameter vector into a RobinCowScene."""
    arr = np.asarray(vec, dtype=np.float64).ravel()
    if arr.shape != (6,) or not np.isfinite(arr).all():
        raise ValueError(f"Expected finite 6-vector of L4 params, got shape {arr.shape}")
    sc = RobinCowScene.v3() if base_scene is None else base_scene
    if log_space:
        q_cyl = math.exp(float(np.clip(arr[0], -20.0, 20.0)))
        k1 = math.exp(float(np.clip(arr[4], -20.0, 20.0)))
        h_cow = math.exp(float(np.clip(arr[5], -20.0, 20.0)))
    else:
        q_cyl, k1, h_cow = float(arr[0]), float(arr[4]), float(arr[5])
    cyl_cx, cyl_cy, cyl_r = float(arr[1]), float(arr[2]), float(arr[3])

    if clamp:
        params = clamp_l4_params(q_cyl, cyl_cx, cyl_cy, cyl_r, k1, h_cow, bounds=bounds)
        return replace(sc, **params)
    return replace(sc, q_cyl=q_cyl, cyl_cx=cyl_cx, cyl_cy=cyl_cy, cyl_r=cyl_r, k1=k1, h_cow=h_cow)


def l4_log_jacobian(scene: RobinCowScene) -> np.ndarray:
    """Exact diagonal chain-rule Jacobian dp/d(theta_opt) = [q_cyl, 1, 1, 1, k1, h_cow]."""
    return np.array(
        [float(scene.q_cyl), 1.0, 1.0, 1.0, float(scene.k1), float(scene.h_cow)],
        dtype=np.float64,
    )


def l4_grad_to_log_space(
    scene: RobinCowScene,
    grad_phys: np.ndarray | dict[str, float],
) -> np.ndarray | dict[str, float]:
    """Convert physical-space gradient dJ/dp to log-space for (q_cyl, k1, h_cow)."""
    if isinstance(grad_phys, dict):
        return {
            "log_q_cyl": float(scene.q_cyl) * float(grad_phys["q_cyl"]),
            "cyl_cx": float(grad_phys["cyl_cx"]),
            "cyl_cy": float(grad_phys["cyl_cy"]),
            "cyl_r": float(grad_phys["cyl_r"]),
            "log_k1": float(scene.k1) * float(grad_phys["k1"]),
            "log_h_cow": float(scene.h_cow) * float(grad_phys["h_cow"]),
        }
    arr = np.asarray(grad_phys, dtype=np.float64)
    if arr.shape != (6,):
        raise ValueError(f"Expected length-6 physical gradient, got shape {arr.shape}")
    return l4_log_jacobian(scene) * arr


# ---------------------------------------------------------------------------
# Block 2: CV-Accelerated Cylinder Source Gradient (q_cyl, cyl_cx, cyl_cy, cyl_r)
# ---------------------------------------------------------------------------


def eval_cylinder_gradient_cv(
    scene: RobinCowScene,
    prob_adj: RobinProblem,
    e_box: np.ndarray,
    *,
    mesh: LBVH | None,
    walks_vol: int,
    walks_lat: int,
    use_cv: bool = True,
    spline_lam: BSpline2Layer | None = None,
    nr: int = L4_DEFAULT_CYL_VOL_QUAD[0],
    nphi: int = L4_DEFAULT_CYL_VOL_QUAD[1],
    nz: int = L4_DEFAULT_CYL_VOL_QUAD[2],
    nphi_lat: int = L4_DEFAULT_CYL_LAT_QUAD[0],
    nz_lat: int = L4_DEFAULT_CYL_LAT_QUAD[1],
    seed_adj: int = 2002,
    stream_adj: int = 1,
    query_id_vol: int = L4_QUERY_ID_CYL_VOL,
    query_id_lat: int = L4_QUERY_ID_CYL_LAT,
    beta_max: float = L4_BETA_MAX,
    backend: str = "metal",
    return_telemetry: bool = False,
) -> dict[str, object]:
    """Compute Block 2 cylinder source gradients on Stream 1 with optional sp_lam CV."""
    if use_cv and spline_lam is None:
        raise ValueError("eval_cylinder_gradient_cv(use_cv=True) requires spline_lam")
    grid = np.asarray(e_box, dtype=np.float32)

    pts_vol, w_vol = _cylinder_volume_quadrature(scene, nr, nphi, nz)
    pts_lat, w_lat, cp, sp = _cylinder_lateral_quadrature(scene, nphi_lat, nz_lat)
    n_vol, n_lat = len(pts_vol), len(pts_lat)
    if not (query_id_vol + n_vol <= query_id_lat or query_id_lat + n_lat <= query_id_vol):
        raise ValueError("Cylinder query_id ranges overlap")
    q_vol = np.arange(n_vol, dtype=np.uint32) + np.uint32(query_id_vol)
    q_lat = np.arange(n_lat, dtype=np.uint32) + np.uint32(query_id_lat)

    t0 = time.perf_counter()
    if use_cv:
        tel_vol = eval_points_cv(
            prob_adj, pts_vol, walks_vol, mesh=mesh, robin_grid=grid, spline=spline_lam,
            query_ids=q_vol, seed=seed_adj, stream=stream_adj, backend=backend,
        )
        t_vol = time.perf_counter() - t0
        tel_lat = eval_points_cv(
            prob_adj, pts_lat, walks_lat, mesh=mesh, robin_grid=grid, spline=spline_lam,
            query_ids=q_lat, seed=seed_adj, stream=stream_adj, backend=backend,
        )
        elapsed = time.perf_counter() - t0
        cf_vol = cross_fit_cv(tel_vol, beta_max=beta_max)
        cf_lat = cross_fit_cv(tel_lat, beta_max=beta_max)
        lam_v, se_v = cf_vol["estimate"], cf_vol["stderr"]
        lam_l, se_l = cf_lat["estimate"], cf_lat["stderr"]
        cv_info = {
            "beta_vol": float(cf_vol["beta_mean"]),
            "vr_vol": float(cf_vol["vr_walk"]),
            "beta_lat": float(cf_lat["beta_mean"]),
            "vr_lat": float(cf_lat["vr_walk"]),
        }
    else:
        tel_vol = eval_points(
            prob_adj, pts_vol, walks_vol, mesh=mesh, robin_grid=grid,
            query_ids=q_vol, seed=seed_adj, stream=stream_adj, backend=backend,
        )
        t_vol = time.perf_counter() - t0
        tel_lat = eval_points(
            prob_adj, pts_lat, walks_lat, mesh=mesh, robin_grid=grid,
            query_ids=q_lat, seed=seed_adj, stream=stream_adj, backend=backend,
        )
        elapsed = time.perf_counter() - t0
        lam_v, se_v = tel_vol.mean, tel_vol.stderr
        lam_l, se_l = tel_lat.mean, tel_lat.stderr
        cv_info = {"beta_vol": 0.0, "vr_vol": 1.0, "beta_lat": 0.0, "vr_lat": 1.0}

    bad = int(tel_vol.bad_weights) + int(tel_lat.bad_weights)
    trunc = int(tel_vol.truncations) + int(tel_lat.truncations)
    if bad > 0:
        raise RuntimeError(f"eval_cylinder_gradient_cv encountered {bad} bad walk weights")

    q = float(scene.q_cyl)
    g_q = float(np.sum(w_vol * lam_v))
    se_q = float(math.sqrt(np.sum((w_vol * se_v) ** 2)))
    w_cx = q * w_lat * cp
    w_cy = q * w_lat * sp
    w_r = q * w_lat

    out: dict[str, object] = {
        "q_cyl": g_q,
        "q_cyl_se": se_q,
        "cyl_cx": float(np.sum(w_cx * lam_l)),
        "cyl_cx_se": float(math.sqrt(np.sum((w_cx * se_l) ** 2))),
        "cyl_cy": float(np.sum(w_cy * lam_l)),
        "cyl_cy_se": float(math.sqrt(np.sum((w_cy * se_l) ** 2))),
        "cyl_r": float(np.sum(w_r * lam_l)),
        "cyl_r_se": float(math.sqrt(np.sum((w_r * se_l) ** 2))),
        "cyl_int": g_q,
        "cyl_int_se": se_q,
        "elapsed_s": float(elapsed),
        "vol_elapsed_s": float(t_vol),
        "lat_elapsed_s": float(elapsed - t_vol),
        "bad_weights": bad,
        "truncations": trunc,
        "cv": cv_info,
    }
    if return_telemetry:
        out["tel_vol"] = tel_vol
        out["tel_lat"] = tel_lat
    return out


# ---------------------------------------------------------------------------
# Block 3: CV-Accelerated Green-Reduced Matched-Manifold k1 Gradient
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class InterfaceStencils:
    """LBVH-safe 2nd-order one-sided upper-side d_z u^+ stencils on Gamma = {z = z_int}."""

    pts_int: np.ndarray
    w_int: np.ndarray
    dz: np.ndarray
    st_pts: np.ndarray
    st_wts: np.ndarray
    min_dz: float
    n_clamped: int
    min_ray_z: float


def build_interface_stencils(
    scene: RobinCowScene,
    mesh: LBVH | None,
    *,
    nxi: int = L4_DEFAULT_INT_QUAD[0],
    nyi: int = L4_DEFAULT_INT_QUAD[1],
    dz: float = L4_DEFAULT_INT_DZ,
    backend: str = "metal",
) -> InterfaceStencils:
    """Build Gauss-Legendre interface points & LBVH-clamped one-sided d_z u^+ stencils."""
    x0, y0, _ = scene.box_lo
    x1, y1, z_hi = scene.box_hi
    z_int = float(scene.z_int)
    max_z_box = float(z_hi) - z_int
    if max_z_box <= 0.0:
        raise ValueError(f"Invalid interface z_int={z_int} >= box_hi[2]={z_hi}")

    xn, xw = _gauss_legendre_interval(nxi, x0, x1)
    yn, yw = _gauss_legendre_interval(nyi, y0, y1)
    xx, yy = np.meshgrid(xn, yn, indexing="ij")
    w_int = (xw[:, None] * yw[None, :]).ravel()
    pts_int = np.column_stack([xx.ravel(), yy.ravel(), np.full(xx.size, z_int, dtype=np.float64)])
    n_q = len(pts_int)

    nom_dz = min(float(dz), 0.45 * max_z_box)
    if mesh is not None:
        ez = np.zeros((n_q, 3), dtype=np.float64)
        ez[:, 2] = 1.0
        ray_z = lbvh_ray_dist(mesh, pts_int, ez, limit=max_z_box, ignore_tri=-1, backend=backend).astype(np.float64)
        clear_z = np.minimum(ray_z, max_z_box)
        dz_i = np.minimum(nom_dz, 0.45 * clear_z)
        min_ray_z = float(np.min(ray_z))
    else:
        dz_i = np.full(n_q, nom_dz, dtype=np.float64)
        min_ray_z = float(max_z_box)

    for _ in range(16):
        p1_f = pts_int.astype(np.float32)
        p2_f = pts_int.astype(np.float32)
        p1_f[:, 2] = (z_int + dz_i).astype(np.float32)
        p2_f[:, 2] = (z_int + 2.0 * dz_i).astype(np.float32)
        bad = (p2_f[:, 2] >= np.float32(z_hi)) | (p1_f[:, 2] <= np.float32(z_int))
        if mesh is not None:
            bad |= mesh_contains(mesh, p1_f, backend=backend) | mesh_contains(mesh, p2_f, backend=backend)
        if not np.any(bad):
            break
        dz_i[bad] *= 0.5

    p0_f = pts_int.astype(np.float32)
    p1_f = pts_int.astype(np.float32)
    p2_f = pts_int.astype(np.float32)
    p1_f[:, 2] = (z_int + dz_i).astype(np.float32)
    p2_f[:, 2] = (z_int + 2.0 * dz_i).astype(np.float32)
    still_bad = (p2_f[:, 2] >= np.float32(z_hi)) | (dz_i <= 1e-10)
    if mesh is not None:
        still_bad |= mesh_contains(mesh, p1_f, backend=backend) | mesh_contains(mesh, p2_f, backend=backend)
    if np.any(still_bad):
        raise RuntimeError(f"{int(still_bad.sum())} interface d_z u^+ stencil points violated mesh/box clearance")

    st_pts = np.stack([p0_f, p1_f, p2_f], axis=1)
    inv_2dz = (0.5 / dz_i).astype(np.float32)
    st_wts = np.column_stack([-3.0 * inv_2dz, 4.0 * inv_2dz, -1.0 * inv_2dz]).astype(np.float32)
    n_clamped = int(np.sum(dz_i < float(dz) * (1.0 - 1e-6)))

    return InterfaceStencils(
        pts_int=pts_int,
        w_int=w_int,
        dz=dz_i,
        st_pts=st_pts,
        st_wts=st_wts,
        min_dz=float(np.min(dz_i)),
        n_clamped=n_clamped,
        min_ray_z=min_ray_z,
    )


def eval_k1_gradient_green_cv(
    scene: RobinCowScene,
    prob_pri: RobinProblem,
    prob_adj: RobinProblem,
    e_box: np.ndarray,
    *,
    mesh: LBVH | None,
    walks_int_lam: int,
    walks_int_duz: int,
    use_cv: bool = True,
    spline_u: BSpline2Layer | None = None,
    spline_lam: BSpline2Layer | None = None,
    precomputed_cyl: tuple[float, float] | None = None,
    walks_cyl: int = 0,
    nr: int = L4_DEFAULT_CYL_VOL_QUAD[0],
    nphi: int = L4_DEFAULT_CYL_VOL_QUAD[1],
    nz: int = L4_DEFAULT_CYL_VOL_QUAD[2],
    nxi: int = L4_DEFAULT_INT_QUAD[0],
    nyi: int = L4_DEFAULT_INT_QUAD[1],
    dz: float = L4_DEFAULT_INT_DZ,
    interface_stencils: InterfaceStencils | None = None,
    seed_adj: int = 2002,
    stream_adj: int = 1,
    seed_pri: int = 3003,
    stream_pri: int = 2,
    query_id_int: int = L4_QUERY_ID_INT,
    query_id_cyl: int = L4_QUERY_ID_CYL_VOL,
    beta_max: float = L4_BETA_MAX,
    backend: str = "metal",
    return_telemetry: bool = False,
) -> dict[str, object]:
    """Compute Block 3 Green-reduced matched-manifold k1 gradient on Streams 1 & 2."""
    if abs(scene.outer_value) > 1e-12:
        raise ValueError(f"Green-reduced k1 formula assumes outer_value=0, got {scene.outer_value}")
    if (int(seed_adj), int(stream_adj)) == (int(seed_pri), int(stream_pri)):
        raise ValueError("eval_k1_gradient_green_cv requires distinct (seed, stream) for adjoint and primal")
    if use_cv and (spline_u is None or spline_lam is None):
        raise ValueError("eval_k1_gradient_green_cv(use_cv=True) requires both spline_u and spline_lam")

    grid = np.asarray(e_box, dtype=np.float32)
    t0 = time.perf_counter()
    bad = 0
    trunc = 0
    tel_cyl = None

    if precomputed_cyl is None:
        if walks_cyl <= 0:
            raise ValueError("Provide either precomputed_cyl or positive walks_cyl")
        pts_cyl, w_cyl = _cylinder_volume_quadrature(scene, nr, nphi, nz)
        q_cyl = np.arange(len(pts_cyl), dtype=np.uint32) + np.uint32(query_id_cyl)
        if use_cv:
            tel_cyl = eval_points_cv(
                prob_adj, pts_cyl, walks_cyl, mesh=mesh, robin_grid=grid, spline=spline_lam,
                query_ids=q_cyl, seed=seed_adj, stream=stream_adj, backend=backend,
            )
            cf_cyl = cross_fit_cv(tel_cyl, beta_max=beta_max)
            lam_c, se_c = cf_cyl["estimate"], cf_cyl["stderr"]
        else:
            tel_cyl = eval_points(
                prob_adj, pts_cyl, walks_cyl, mesh=mesh, robin_grid=grid,
                query_ids=q_cyl, seed=seed_adj, stream=stream_adj, backend=backend,
            )
            lam_c, se_c = tel_cyl.mean, tel_cyl.stderr
        bad += int(tel_cyl.bad_weights)
        trunc += int(tel_cyl.truncations)
        cyl_int = float(np.sum(w_cyl * lam_c))
        cyl_se = float(math.sqrt(np.sum((w_cyl * se_c) ** 2)))
    else:
        cyl_int, cyl_se = float(precomputed_cyl[0]), float(precomputed_cyl[1])

    t_st0 = time.perf_counter()
    st_int = (
        build_interface_stencils(scene, mesh, nxi=nxi, nyi=nyi, dz=dz, backend=backend)
        if interface_stencils is None
        else interface_stencils
    )
    stencil_s = time.perf_counter() - t_st0

    q_int = np.arange(len(st_int.pts_int), dtype=np.uint32) + np.uint32(query_id_int)
    t_lam0 = time.perf_counter()
    if use_cv:
        tel_lam = eval_points_cv(
            prob_adj, st_int.pts_int, walks_int_lam, mesh=mesh, robin_grid=grid, spline=spline_lam,
            query_ids=q_int, seed=seed_adj, stream=stream_adj, backend=backend,
        )
        lam_s = time.perf_counter() - t_lam0
        t_duz0 = time.perf_counter()
        tel_duz = eval_stencil_cv(
            prob_pri, st_int.st_pts, st_int.st_wts, walks_int_duz, mesh=mesh, robin_grid=None,
            spline=spline_u, query_ids=q_int, seed=seed_pri, stream=stream_pri, backend=backend,
        )
        duz_s = time.perf_counter() - t_duz0
        cf_lam = cross_fit_cv(tel_lam, beta_max=beta_max)
        cf_duz = cross_fit_cv(tel_duz, beta_max=beta_max)
        lam_i, se_lam_i = cf_lam["estimate"], cf_lam["stderr"]
        duz_i, se_duz_i = cf_duz["estimate"], cf_duz["stderr"]
        cv_info = {
            "beta_int_lam": float(cf_lam["beta_mean"]),
            "vr_int_lam": float(cf_lam["vr_walk"]),
            "beta_int_duz": float(cf_duz["beta_mean"]),
            "vr_int_duz": float(cf_duz["vr_walk"]),
        }
    else:
        tel_lam = eval_points(
            prob_adj, st_int.pts_int, walks_int_lam, mesh=mesh, robin_grid=grid,
            query_ids=q_int, seed=seed_adj, stream=stream_adj, backend=backend,
        )
        lam_s = time.perf_counter() - t_lam0
        t_duz0 = time.perf_counter()
        tel_duz = eval_stencil(
            prob_pri, st_int.st_pts, st_int.st_wts, walks_int_duz, mesh=mesh, robin_grid=None,
            query_ids=q_int, seed=seed_pri, stream=stream_pri, backend=backend,
        )
        duz_s = time.perf_counter() - t_duz0
        lam_i, se_lam_i = tel_lam.mean, tel_lam.stderr
        duz_i, se_duz_i = tel_duz.mean, tel_duz.stderr
        cv_info = {"beta_int_lam": 0.0, "vr_int_lam": 1.0, "beta_int_duz": 0.0, "vr_int_duz": 1.0}

    elapsed = time.perf_counter() - t0
    bad += int(tel_lam.bad_weights) + int(tel_duz.bad_weights)
    trunc += int(tel_lam.truncations) + int(tel_duz.truncations)
    if bad > 0:
        raise RuntimeError(f"eval_k1_gradient_green_cv encountered {bad} bad walk weights")

    w_int = st_int.w_int
    int_term = float(np.sum(w_int * lam_i * duz_i))
    int_var = float(np.sum((w_int**2) * _indep_product_var(lam_i, se_lam_i, duz_i, se_duz_i)))

    inv_k1 = 1.0 / float(scene.k1)
    cyl_contrib = -float(scene.q_cyl) * cyl_int * inv_k1
    cyl_contrib_var = (float(scene.q_cyl) * inv_k1 * cyl_se) ** 2
    int_contrib = -float(scene.k2) * int_term * inv_k1
    int_contrib_var = ((float(scene.k2) * inv_k1) ** 2) * int_var

    total_matched = cyl_contrib + int_contrib
    total_var = cyl_contrib_var + int_contrib_var

    out: dict[str, object] = {
        "k1": total_matched,
        "total_matched": total_matched,
        "se": float(math.sqrt(total_var)),
        "cyl_contrib": cyl_contrib,
        "cyl_contrib_se": float(math.sqrt(cyl_contrib_var)),
        "int_contrib": int_contrib,
        "int_contrib_se": float(math.sqrt(int_contrib_var)),
        "int_term": int_term,
        "int_term_se": float(math.sqrt(int_var)),
        "elapsed_s": float(elapsed),
        "stencil_s": float(stencil_s),
        "lam_elapsed_s": float(lam_s),
        "duz_elapsed_s": float(duz_s),
        "min_dz": st_int.min_dz,
        "n_dz_clamped": st_int.n_clamped,
        "min_ray_z": st_int.min_ray_z,
        "bad_weights": bad,
        "truncations": trunc,
        "cv": cv_info,
    }
    if return_telemetry:
        out["tel_int_lam"] = tel_lam
        out["tel_int_duz"] = tel_duz
        out["tel_cyl"] = tel_cyl
        out["interface_stencils"] = st_int
    return out


# ---------------------------------------------------------------------------
# Unified 4-Block Simultaneous Joint Gradient Engine
# ---------------------------------------------------------------------------


def compute_l4_step_gradient(
    scene: RobinCowScene,
    vertices: np.ndarray,
    faces: np.ndarray,
    mesh: LBVH,
    u_ref: np.ndarray,
    se_ref: np.ndarray,
    areas_box: np.ndarray,
    *,
    use_cv: bool = True,
    walks_box: int = 64,
    batch_faces: int = 0,
    walks_scalar: int = 8,
    walks_tan: int = 4,
    walks_scalar_adj: int | None = None,
    walks_tan_adj: int | None = None,
    walks_cyl_vol: int = 16,
    walks_cyl_lat: int = 32,
    walks_int_lam: int = 32,
    walks_int_duz: int = 64,
    cyl_vol_quad: tuple[int, int, int] = L4_DEFAULT_CYL_VOL_QUAD,
    cyl_lat_quad: tuple[int, int] = L4_DEFAULT_CYL_LAT_QUAD,
    int_quad: tuple[int, int] = L4_DEFAULT_INT_QUAD,
    int_dz: float = L4_DEFAULT_INT_DZ,
    fvm_grid: tuple[int, int, int, int] = L4_DEFAULT_FVM_GRID,
    x0_primal: np.ndarray | None = None,
    x0_adjoint: np.ndarray | None = None,
    fvm_rtol: float = 1e-6,
    seed_base: int = 10_000,
    seeds: AdjointSeeds | None = None,
    rng_batch: np.random.Generator | None = None,
    box_weights: np.ndarray | None = None,
    e_box_override: np.ndarray | None = None,
    h_obj_face_override: np.ndarray | None = None,
    mode_velocities: dict[str, np.ndarray] | None = None,
    prob_pri: RobinProblem | None = None,
    prob_adj: RobinProblem | None = None,
    face_res: int = L4_FACE_RES,
    flat_radius_box: float = L4_FLAT_RADIUS_BOX,
    flat_radius_cow: float = L4_FLAT_RADIUS_COW,
    delta_n_s: float = L4_DELTA_N_S,
    delta_tan: float = L4_DELTA_TAN,
    min_delta_n_t: float = L4_MIN_DELTA_N_T,
    sagitta_factor: float = L4_SAGITTA_FACTOR,
    beta_max: float = L4_BETA_MAX,
    rr_threshold: float = L4_RR_THRESHOLD,
    max_steps: int = L4_MAX_STEPS,
    backend: str = "metal",
    return_details: bool = False,
) -> dict[str, object]:
    """Compute all 4 simultaneous L4 block gradients in one strictly 3-stream-independent call."""
    t_total0 = time.perf_counter()

    if prob_pri is None or prob_adj is None:
        p_pri_auto, p_adj_auto = make_l4_problems(
            scene,
            face_res=face_res,
            max_steps=max_steps,
            flat_radius_box=flat_radius_box,
            flat_radius_cow=flat_radius_cow,
            rr_threshold=rr_threshold,
        )
        if prob_pri is None:
            prob_pri = p_pri_auto
        if prob_adj is None:
            prob_adj = p_adj_auto

    if seeds is None:
        seeds = AdjointSeeds(
            residual=(int(seed_base) + 1, 0),
            adjoint=(int(seed_base) + 2, 1),
            primal=(int(seed_base) + 3, 2),
        )
    if rng_batch is None:
        rng_batch = np.random.default_rng(int(seed_base) + 777_777)

    # 1. Primal FVM prior
    op: CoarseFVMOperator | None = None
    sp_u: BSpline2Layer | None = None
    sp_lam: BSpline2Layer | None = None
    fvm_s = 0.0
    it_p = 0
    it_a = 0
    xp_new = x0_primal
    xa_new = x0_adjoint
    if use_cv:
        t_fvm0 = time.perf_counter()
        op = CoarseFVMOperator(scene, mesh, fvm_grid, backend=backend)
        sp_u, xp_new, it_p, _ = op.solve_primal(x0=x0_primal, rtol=fvm_rtol)
        fvm_s += time.perf_counter() - t_fvm0

    # 2. Stream 0: Outer-box residual e_box = u_cur - u_ref
    bad_box = 0
    trunc_box = 0
    if e_box_override is not None:
        e_box_f64 = np.asarray(e_box_override, dtype=np.float64)
        e_box = e_box_f64.astype(np.float32)
        box_s = 0.0
        beta_box = 0.0
        vr_box = 1.0
        loss_info = {
            "unbiased": 0.5 * float(np.sum(areas_box * (e_box_f64 * e_box_f64))),
            "raw": 0.5 * float(np.sum(areas_box * (e_box_f64 * e_box_f64))),
            "bias_corr": 0.0,
            "se": 0.0,
        }
    else:
        t_box0 = time.perf_counter()
        if use_cv:
            tel_box = eval_box_faces_cv(
                prob_pri, walks_box, mesh=mesh, spline=sp_u,
                seed=seeds.residual[0], stream=seeds.residual[1], backend=backend,
            )
            if tel_box.bad_weights > 0:
                raise RuntimeError(f"eval_box_faces_cv encountered {tel_box.bad_weights} bad walk weights")
            cf_box = cross_fit_cv(tel_box, beta_max=beta_max)
            u_cur, se_cur = cf_box["estimate"], cf_box["stderr"]
            beta_box, vr_box = float(cf_box["beta_mean"]), float(cf_box["vr_walk"])
        else:
            tel_box = eval_box_faces(
                prob_pri, walks_box, mesh=mesh,
                seed=seeds.residual[0], stream=seeds.residual[1], backend=backend,
            )
            if tel_box.bad_weights > 0:
                raise RuntimeError(f"eval_box_faces encountered {tel_box.bad_weights} bad walk weights")
            u_cur, se_cur = tel_box.mean, tel_box.stderr
            beta_box, vr_box = 0.0, 1.0
        box_s = time.perf_counter() - t_box0
        bad_box = int(tel_box.bad_weights)
        trunc_box = int(tel_box.truncations)
        e_box_f64 = apply_box_weights(u_cur - u_ref, box_weights)
        e_box = e_box_f64.astype(np.float32)
        loss_info = compute_unbiased_loss(u_cur, se_cur, u_ref, se_ref, areas_box)

    # 3. Adjoint FVM prior reusing exact same CSR matrix A from Stream 0
    if use_cv:
        assert op is not None
        t_fvm_a0 = time.perf_counter()
        sp_lam, xa_new, it_a, _ = op.solve_adjoint(e_box, x0=x0_adjoint, rtol=fvm_rtol)
        fvm_s += time.perf_counter() - t_fvm_a0

    # 4. Block 1 (shape) & Block 4 (h_cow, ZERO extra walks)
    t_surf0 = time.perf_counter()
    t_st0 = time.perf_counter()
    va, vb, vc = vertices[faces[:, 0]], vertices[faces[:, 1]], vertices[faces[:, 2]]
    areas_all = 0.5 * np.linalg.norm(np.cross(vb - va, vc - va), axis=1)
    face_idx, ht_areas, subsampled = sample_stratified_faces(areas_all, batch_faces, rng_batch)
    if h_obj_face_override is None:
        h_obj_full = face_mean_curvature(cotangent_mean_curvature(vertices, faces, dual="mixed"), faces)
    else:
        h_obj_full = np.asarray(h_obj_face_override, dtype=np.float64)
        if h_obj_full.shape != (len(faces),):
            raise ValueError(f"Expected h_obj_face_override shape {(len(faces),)}, got {h_obj_full.shape}")

    stencils, st_stats = build_subset_stencils(
        scene, mesh, vertices, faces, face_idx, ht_areas, h_obj_full,
        delta_n_s=delta_n_s, delta_tan=delta_tan, min_delta_n_t=min_delta_n_t,
        sagitta_factor=sagitta_factor, backend=backend,
    )
    stencil_s = time.perf_counter() - t_st0

    n_q_surf = len(face_idx)
    qid_cyl_vol = max(L4_QUERY_ID_CYL_VOL, 3 * n_q_surf)
    n_vol_pts = int(cyl_vol_quad[0]) * int(cyl_vol_quad[1]) * int(cyl_vol_quad[2])
    qid_cyl_lat = max(L4_QUERY_ID_CYL_LAT, qid_cyl_vol + n_vol_pts)
    n_lat_pts = int(cyl_lat_quad[0]) * int(cyl_lat_quad[1])
    qid_int = max(L4_QUERY_ID_INT, qid_cyl_lat + n_lat_pts)

    ws_adj = int(walks_scalar if walks_scalar_adj is None else walks_scalar_adj)
    wt_adj = int(walks_tan if walks_tan_adj is None else walks_tan_adj)

    adj_surf = eval_surface_fields_mode(
        prob_adj, mesh, stencils, ws_adj, wt_adj,
        use_cv=use_cv, spline=sp_lam, robin_grid=e_box, target_value=0.0,
        seed=seeds.adjoint[0], stream=seeds.adjoint[1], beta_max=beta_max, backend=backend,
    )
    pri_surf = eval_surface_fields_mode(
        prob_pri, mesh, stencils, walks_scalar, walks_tan,
        use_cv=use_cv, spline=sp_u, robin_grid=None, target_value=scene.u_cow,
        seed=seeds.primal[0], stream=seeds.primal[1], beta_max=beta_max, backend=backend,
    )
    shape_out = evaluate_shape_from_surface(
        scene, stencils, faces[face_idx], len(vertices), adj_surf, pri_surf, mode_velocities=mode_velocities,
    )
    surf_s = time.perf_counter() - t_surf0

    g_vert_out = shape_out["g_vert_out"]
    g_hcow = float(shape_out["hcow_grad"])
    se_hcow = float(shape_out["hcow_se"])

    # 5. Block 2 (cyl: q_cyl, cyl_cx, cyl_cy, cyl_r) on Stream 1
    cyl_out = eval_cylinder_gradient_cv(
        scene, prob_adj, e_box, mesh=mesh,
        walks_vol=walks_cyl_vol, walks_lat=walks_cyl_lat,
        use_cv=use_cv, spline_lam=sp_lam,
        nr=cyl_vol_quad[0], nphi=cyl_vol_quad[1], nz=cyl_vol_quad[2],
        nphi_lat=cyl_lat_quad[0], nz_lat=cyl_lat_quad[1],
        seed_adj=seeds.adjoint[0], stream_adj=seeds.adjoint[1],
        query_id_vol=qid_cyl_vol, query_id_lat=qid_cyl_lat,
        beta_max=beta_max, backend=backend, return_telemetry=return_details,
    )
    g_cyl = (float(cyl_out["q_cyl"]), float(cyl_out["cyl_cx"]), float(cyl_out["cyl_cy"]), float(cyl_out["cyl_r"]))
    se_cyl = (float(cyl_out["q_cyl_se"]), float(cyl_out["cyl_cx_se"]), float(cyl_out["cyl_cy_se"]), float(cyl_out["cyl_r_se"]))

    # 6. Block 3 (k1 Green-reduced matched-manifold) reusing cyl_int
    k1_out = eval_k1_gradient_green_cv(
        scene, prob_pri, prob_adj, e_box, mesh=mesh,
        walks_int_lam=walks_int_lam, walks_int_duz=walks_int_duz,
        use_cv=use_cv, spline_u=sp_u, spline_lam=sp_lam,
        precomputed_cyl=(float(cyl_out["cyl_int"]), float(cyl_out["cyl_int_se"])),
        nxi=int_quad[0], nyi=int_quad[1], dz=int_dz,
        seed_adj=seeds.adjoint[0], stream_adj=seeds.adjoint[1],
        seed_pri=seeds.primal[0], stream_pri=seeds.primal[1],
        query_id_int=qid_int, beta_max=beta_max, backend=backend, return_telemetry=return_details,
    )
    g_k1 = float(k1_out["total_matched"])
    se_k1 = float(k1_out["se"])

    total_s = time.perf_counter() - t_total0
    g_phys_vec = np.array([g_cyl[0], g_cyl[1], g_cyl[2], g_cyl[3], g_k1, g_hcow], dtype=np.float64)
    se_phys_vec = np.array([se_cyl[0], se_cyl[1], se_cyl[2], se_cyl[3], se_k1, se_hcow], dtype=np.float64)
    jac = l4_log_jacobian(scene)
    g_opt_vec = jac * g_phys_vec
    se_opt_vec = jac * se_phys_vec

    bad_total = (
        bad_box + int(adj_surf["bad_weights"]) + int(pri_surf["bad_weights"])
        + int(cyl_out["bad_weights"]) + int(k1_out["bad_weights"])
    )
    trunc_total = (
        trunc_box + int(adj_surf["truncations"]) + int(pri_surf["truncations"])
        + int(cyl_out["truncations"]) + int(k1_out["truncations"])
    )
    assert bad_total == 0, f"compute_l4_step_gradient encountered {bad_total} bad walk weights"
    if not (np.isfinite(g_vert_out).all() and np.isfinite(g_phys_vec).all()):
        raise RuntimeError("compute_l4_step_gradient encountered non-finite gradient entries")

    g_phys_dict = {name: float(g_phys_vec[i]) for i, name in enumerate(L4_PARAM_NAMES)}
    se_phys_dict = {name: float(se_phys_vec[i]) for i, name in enumerate(L4_PARAM_NAMES)}

    result: dict[str, object] = {
        "g_vert_out": g_vert_out,
        "g_hcow": g_hcow,
        "se_hcow": se_hcow,
        "g_cyl": g_cyl,
        "se_cyl": se_cyl,
        "g_k1": g_k1,
        "se_k1": se_k1,
        "g_phys": g_phys_dict,
        "se_phys": se_phys_dict,
        "g_phys_vec": g_phys_vec,
        "se_phys_vec": se_phys_vec,
        "g_opt_vec": g_opt_vec,
        "se_opt_vec": se_opt_vec,
        "modes": shape_out["modes"],
        "x_primal_cells": xp_new,
        "x_adjoint_cells": xa_new,
        "loss_unbiased": float(loss_info["unbiased"]),
        "loss_raw": float(loss_info["raw"]),
        "loss_se": float(loss_info["se"]),
        "e_box_rms": float(np.sqrt(np.mean(e_box_f64 * e_box_f64))),
        "bad_weights": bad_total,
        "truncations": trunc_total,
        "fvm_s": float(fvm_s),
        "box_s": float(box_s),
        "surf_s": float(surf_s),
        "stencil_s": float(stencil_s),
        "adj_surf_s": float(adj_surf["elapsed_s"]),
        "pri_surf_s": float(pri_surf["elapsed_s"]),
        "cyl_s": float(cyl_out["elapsed_s"]),
        "k1_s": float(k1_out["elapsed_s"]),
        "total_s": float(total_s),
        "it_primal": int(it_p),
        "it_adjoint": int(it_a),
        "subsampled": bool(subsampled),
        "batch_used": int(n_q_surf),
        "nc_rms": float(np.sqrt(np.mean(shape_out["density_normal_curv"] ** 2))),
        "tan_rms": float(np.sqrt(np.mean(shape_out["density_tangential"] ** 2))),
        "stencil_stats": st_stats,
        "k1_min_dz": float(k1_out["min_dz"]),
        "k1_n_dz_clamped": int(k1_out["n_dz_clamped"]),
        "cv": {
            "beta_box": float(beta_box),
            "vr_box": float(vr_box),
            "beta_adj_s": float(adj_surf["cv"]["beta_s"]),
            "vr_adj_s": float(adj_surf["cv"]["vr_s"]),
            "beta_adj_t": 0.5 * (float(adj_surf["cv"]["beta_t1"]) + float(adj_surf["cv"]["beta_t2"])),
            "vr_adj_t": 0.5 * (float(adj_surf["cv"]["vr_t1"]) + float(adj_surf["cv"]["vr_t2"])),
            "beta_pri_s": float(pri_surf["cv"]["beta_s"]),
            "vr_pri_s": float(pri_surf["cv"]["vr_s"]),
            "beta_pri_t": 0.5 * (float(pri_surf["cv"]["beta_t1"]) + float(pri_surf["cv"]["beta_t2"])),
            "vr_pri_t": 0.5 * (float(pri_surf["cv"]["vr_t1"]) + float(pri_surf["cv"]["vr_t2"])),
            "beta_cyl_vol": float(cyl_out["cv"]["beta_vol"]),
            "vr_cyl_vol": float(cyl_out["cv"]["vr_vol"]),
            "beta_cyl_lat": float(cyl_out["cv"]["beta_lat"]),
            "vr_cyl_lat": float(cyl_out["cv"]["vr_lat"]),
            "beta_int_lam": float(k1_out["cv"]["beta_int_lam"]),
            "vr_int_lam": float(k1_out["cv"]["vr_int_lam"]),
            "beta_int_duz": float(k1_out["cv"]["beta_int_duz"]),
            "vr_int_duz": float(k1_out["cv"]["vr_int_duz"]),
        },
    }
    if return_details:
        result["sp_u"] = sp_u
        result["sp_lam"] = sp_lam
        result["e_box"] = e_box
        result["stencils"] = stencils
        result["adj_surf"] = adj_surf
        result["pri_surf"] = pri_surf
        result["shape_out"] = shape_out
        result["cyl_out"] = cyl_out
        result["k1_out"] = k1_out
    return result
