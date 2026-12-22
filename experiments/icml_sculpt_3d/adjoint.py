"""Simultaneous 4-Physics Three-Stream Adjoint Gradient Engine (Source I, Robin C, Dirichlet M, Neumann L).

All four objects share ONE source-free adjoint field lambda satisfying:
    -Delta lambda + sigma * lambda = 0             in Omega = B \\ (C_bar U M_bar U L_bar)
     d_{n_Omega} lambda + beta_box * lambda = e_box(y)  on dB
     d_{n_Omega} lambda + h_C * lambda = 0         on dC (Robin)
     lambda = 0                                    on dM (Dirichlet)
     d_{n_Omega} lambda = 0                        on dL (Pure Neumann)
with strict 3-stream statistical isolation (matching App. C.1; Philox 0-indexed stream IDs):
  - Residual stream (Philox stream 0): outer-box residual e_box = w * (u_hat - u_ref)
  - Adjoint stream  (Philox stream 1): all lambda evaluations (disjoint query_id blocks for I, C, M, L)
  - Primal stream   (Philox stream 2): all surface u evaluations (disjoint query_id blocks for C, M, L)
(Note: App. C.1 denotes these three independent streams conceptually as outer-box residual,
surface primal, and surface adjoint; Philox stream IDs 0/1/2 enforce mutual independence
between all three channels.)
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import time
import warnings

import numpy as np

from drwalk.metal import (
    BSpline3D,
    CVWalkTelemetry,
    I3_BC_DIRICHLET,
    I3_BC_NEUMANN,
    I3_BC_ROBIN,
    ICMLProblem,
    LBVH,
    WalkTelemetry,
    cross_fit_cv,
    eval_box_faces,
    eval_box_faces_cv,
    eval_points,
    eval_points_cv,
    eval_spline3,
    eval_stencil,
    eval_stencil_cv,
    lbvh_ray_dist,
    mesh_contains,
)

from .scene import FourPhysicsScene, LETTER_NAMES, face_cell_areas


# ---------------------------------------------------------------------------
# Control-Variate Policy, Three-Stream Seeds, and Unbiased Loss Helpers
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CVPolicy:
    """Control-variate and Dirichlet normal-derivative policy for DR.Walk.

    Defaults enable all three zero-bias estimator settings:
      - ``center_shell=True``: closes the Dirichlet shell CV at the stopped point ``x``.
      - ``taylor=False``: disables any deterministic spline Taylor offset on boundary diffs.
      - ``analytic_neumann=True``: pairs the analytic constant-flux reward pathwise.

    Setting ``curvature_correction=True`` applies the zero-extra-walk PDE curvature
    correction (Eq. 19 in App. B.2) to Dirichlet normal derivatives, guarded by
    ``|ell * H_o / 2| <= curvature_guard``.
    """

    box: bool = True
    primal: bool = True
    adjoint: bool = True
    fixed_beta: float | None = None
    taylor: bool = False
    center_shell: bool = True
    paired_taylor: bool = False
    analytic_neumann: bool = True
    curvature_correction: bool = False
    curvature_guard: float = 0.25
    paired_curvature: bool = False

    def __post_init__(self) -> None:
        if self.fixed_beta is not None and not math.isfinite(self.fixed_beta):
            raise ValueError("fixed_beta must be finite or None")
        if not math.isfinite(self.curvature_guard) or not (0.0 < self.curvature_guard < 1.0):
            raise ValueError(f"curvature_guard must lie in (0, 1), got {self.curvature_guard}")

    @classmethod
    def clean(cls, *, curvature_correction: bool = True) -> "CVPolicy":
        """Canonical clean policy (zero-bias kernel hygiene + optional Eq. 19 correction)."""
        return cls(
            taylor=False,
            center_shell=True,
            analytic_neumann=True,
            curvature_correction=curvature_correction,
        )


DEFAULT_POLICY = CVPolicy.clean(curvature_correction=True)


def _problem_options(options: dict[str, object] | None, policy: CVPolicy | None) -> dict[str, object]:
    out = dict(options or {})
    if policy is not None:
        for name in ("center_shell", "analytic_neumann"):
            value = getattr(policy, name)
            if name in out and out[name] != value:
                raise ValueError(f"Conflicting {name} settings in policy and problem_kwargs")
            out[name] = value
    return out


def apply_dirichlet_curvature_correction(
    dn: np.ndarray,
    ell: np.ndarray | float,
    mean_curvature_obj: np.ndarray,
    *,
    sigma: float,
    trace_val: float = 0.0,
    max_guard: float = 0.25,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Zero-extra-walk O(ell^2) PDE curvature correction for Dirichlet normal derivatives (Eq. 19).

    For a constant-Dirichlet boundary away from volumetric sources (k = 1),
    ``-Delta z + sigma z = 0`` yields ``d_{nn} z = sigma g_z - H_o d_n z`` where
    ``H_o = div_Gamma n_obj`` (+2/R on a convex sphere). Expanding the one-sided
    difference ``D_ell z = (z(s + ell n_obj) - g_z) / ell`` yields:

        D_ell^curv z = (D_ell z - ell * sigma * g_z / 2) / (1 - ell * H_o / 2).

    Samples with non-finite curvature or ``|ell * H_o / 2| > max_guard`` fall back
    safely to ``D_ell z``.
    """
    dn_arr = np.asarray(dn, dtype=np.float64)
    ell_arr = np.broadcast_to(np.asarray(ell, dtype=np.float64), dn_arr.shape)
    h_arr = np.broadcast_to(np.asarray(mean_curvature_obj, dtype=np.float64), dn_arr.shape)
    half_h_ell = 0.5 * ell_arr * h_arr
    safe = np.isfinite(half_h_ell) & (np.abs(half_h_ell) <= float(max_guard))
    denom = 1.0 - np.where(safe, half_h_ell, 0.0)
    shift = 0.5 * float(sigma) * float(trace_val) * np.where(safe, ell_arr, 0.0)
    dn_corr = (dn_arr - shift) / denom
    inv_scale = 1.0 / denom
    return dn_corr, inv_scale, int(np.count_nonzero(~safe))


@dataclass(frozen=True)
class AdjointSeeds:
    """Three mutually disjoint (seed, stream) pairs enforcing strict 3-stream isolation."""

    residual: tuple[int, int] = (1001, 0)
    adjoint: tuple[int, int] = (2002, 1)
    primal: tuple[int, int] = (3003, 2)

    def __post_init__(self) -> None:
        pairs = (self.residual, self.adjoint, self.primal)
        if len(set(pairs)) != 3:
            raise ValueError(f"AdjointSeeds must use three distinct (seed, stream) pairs, got {pairs}")


def _indep_product_var(
    mean_x: np.ndarray,
    se_x: np.ndarray,
    mean_y: np.ndarray,
    se_y: np.ndarray,
) -> np.ndarray:
    vx = se_x * se_x
    vy = se_y * se_y
    return np.maximum(0.0, mean_x * mean_x * vy + mean_y * mean_y * vx + vx * vy)


def eval_box_faces_cv_chunked(
    prob: ICMLProblem,
    walks: int,
    *,
    solid_mesh: LBVH,
    src_mesh: LBVH,
    spline: BSpline3D,
    seed: int,
    stream: int = 0,
    slot_src_mult: int = 3,
    slot_x_range: tuple[float, float] | None = None,
    chunk_size: int = 1024,
    backend: str = "metal",
) -> CVWalkTelemetry:
    """Chunked FP64 moment-merged CV box-face evaluation with disjoint walk offsets."""
    n_total = int(walks)
    mult = int(slot_src_mult)
    chunk_w = max(1, min(int(chunk_size), n_total))
    moments_sum: np.ndarray | None = None
    wpq_sum: np.ndarray | None = None
    total_s = 0.0
    done_w = 0
    while done_w < n_total:
        w_this = min(chunk_w, n_total - done_w)
        w_off = done_w * mult
        tel = eval_box_faces_cv(
            prob,
            w_this,
            solid_mesh=solid_mesh,
            src_mesh=src_mesh,
            spline=spline,
            seed=seed,
            stream=stream,
            walk_offset=w_off,
            slot_src_mult=mult,
            slot_x_range=slot_x_range,
            backend=backend,
        )
        wpq = (
            np.full(prob.total_cells, w_this, dtype=np.int64)
            if tel.walks_per_query is None
            else tel.walks_per_query.astype(np.int64)
        )
        if moments_sum is None:
            moments_sum = tel.moments.copy()
            wpq_sum = wpq.copy()
        else:
            moments_sum += tel.moments
            wpq_sum += wpq
        total_s += float(tel.elapsed_s)
        done_w += w_this
    assert moments_sum is not None and wpq_sum is not None
    return CVWalkTelemetry(
        walks=n_total,
        moments=moments_sum,
        elapsed_s=total_s,
        walks_per_query=wpq_sum,
    )


def eval_box_faces_raw_chunked(
    prob: ICMLProblem,
    walks: int,
    *,
    solid_mesh: LBVH,
    src_mesh: LBVH,
    seed: int,
    stream: int = 3,
    slot_src_mult: int = 1,
    slot_x_range: tuple[float, float] | None = None,
    chunk_size: int = 1024,
    backend: str = "metal",
) -> WalkTelemetry:
    """Chunked FP64 moment-merged raw (no-CV) box-face evaluation with disjoint walk offsets."""
    n_total = int(walks)
    mult = int(slot_src_mult)
    chunk_w = max(1, min(int(chunk_size), n_total))
    moments_sum: np.ndarray | None = None
    wpq_sum: np.ndarray | None = None
    total_s = 0.0
    done_w = 0
    while done_w < n_total:
        w_this = min(chunk_w, n_total - done_w)
        w_off = done_w * mult
        tel = eval_box_faces(
            prob,
            w_this,
            solid_mesh=solid_mesh,
            src_mesh=src_mesh,
            seed=seed,
            stream=stream,
            walk_offset=w_off,
            slot_src_mult=mult,
            slot_x_range=slot_x_range,
            backend=backend,
        )
        wpq = (
            np.full(prob.total_cells, w_this, dtype=np.int64)
            if tel.walks_per_query is None
            else tel.walks_per_query.astype(np.int64)
        )
        if moments_sum is None:
            moments_sum = tel.moments.copy()
            wpq_sum = wpq.copy()
        else:
            moments_sum += tel.moments
            wpq_sum += wpq
        total_s += float(tel.elapsed_s)
        done_w += w_this
    assert moments_sum is not None and wpq_sum is not None
    return WalkTelemetry(
        walks=n_total,
        moments=moments_sum,
        elapsed_s=total_s,
        walks_per_query=wpq_sum,
    )


def compute_debiased_loss_stats(
    u_hat: np.ndarray,
    u_se: np.ndarray,
    u_ref: np.ndarray,
    u_ref_se: np.ndarray,
    areas: np.ndarray,
) -> dict[str, float]:
    """Compute area-weighted MSE and surface-integral J (both raw and debiased U-statistic)."""
    diff = np.asarray(u_hat, dtype=np.float64).ravel() - np.asarray(u_ref, dtype=np.float64).ravel()
    var_tot = np.asarray(u_se, dtype=np.float64).ravel() ** 2 + np.asarray(u_ref_se, dtype=np.float64).ravel() ** 2
    a = np.asarray(areas, dtype=np.float64).ravel()
    a_tot = float(np.sum(a))

    d2 = diff * diff
    unbiased_cell = d2 - var_tot
    j_raw = float(0.5 * np.sum(a * d2))
    j_unb = float(0.5 * np.sum(a * unbiased_cell))
    mse_raw = float(np.sum(a * d2) / a_tot)
    mse_unb = float(np.sum(a * unbiased_cell) / a_tot)

    cell_var = 4.0 * np.maximum(unbiased_cell, 0.0) * var_tot + 2.0 * (var_tot * var_tot)
    j_se = float(0.5 * math.sqrt(float(np.sum((a * a) * cell_var))))
    mse_se = float(math.sqrt(float(np.sum((a * a) * cell_var))) / a_tot)
    return {
        "J_unbiased": j_unb,
        "J_raw": j_raw,
        "J_se": j_se,
        "mse_unbiased": mse_unb,
        "mse_raw": mse_raw,
        "mse_se": mse_se,
        "total_box_area": a_tot,
    }


def compute_unbiased_box_loss(
    scene: FourPhysicsScene,
    u_ref: np.ndarray,
    *,
    solid_mesh: LBVH | None,
    src_mesh: LBVH | None,
    walks_box: int,
    slot_src_mult: int = 3,
    use_cv: bool = True,
    sp_u: BSpline3D | None = None,
    weights: np.ndarray | None = None,
    seeds: AdjointSeeds = AdjointSeeds(),
    beta_max: float = 1.25,
    problem_kwargs: dict[str, object] | None = None,
    policy: CVPolicy | None = None,
    backend: str = "metal",
) -> dict[str, object]:
    """Evaluate Stream-0 outer-box observation field, debiased loss, and adjoint forcing e_box."""
    cfg = DEFAULT_POLICY if policy is None else policy
    prob = ICMLProblem.from_scene(scene, **_problem_options(problem_kwargs, cfg))
    ref = np.asarray(u_ref, dtype=np.float64).ravel()
    if len(ref) != scene.total_box_cells:
        raise ValueError(f"Expected u_ref of length {scene.total_box_cells}, got {len(ref)}")
    areas = face_cell_areas(scene)
    w = np.ones_like(areas) if weights is None else np.broadcast_to(np.asarray(weights, dtype=np.float64).ravel(), areas.shape)
    mult = int(slot_src_mult)

    seed_r, stream_r = seeds.residual
    if use_cv and cfg.box and sp_u is not None:
        tel = eval_box_faces_cv(
            prob, walks_box, solid_mesh=solid_mesh, src_mesh=src_mesh, spline=sp_u,
            seed=seed_r, stream=stream_r, slot_src_mult=mult,
            slot_x_range=scene.source_slot_x_range, backend=backend,
        )
        cf = cross_fit_cv(tel, beta_max=beta_max, fixed_beta=cfg.fixed_beta)
        u_hat = cf["estimate"]
        u_se = cf["stderr"]
        vr_walk = float(cf["vr_walk"])
        beta_mean = float(cf["beta_mean"])
    else:
        tel = eval_box_faces(
            prob, walks_box, solid_mesh=solid_mesh, src_mesh=src_mesh,
            seed=seed_r, stream=stream_r, slot_src_mult=mult,
            slot_x_range=scene.source_slot_x_range, backend=backend,
        )
        u_hat = tel.mean
        u_se = tel.stderr
        vr_walk = 1.0
        beta_mean = 0.0

    if tel.bad_weights > 0:
        raise RuntimeError(f"Stream-0 box evaluation encountered {tel.bad_weights} bad walk weights")
    if tel.truncations > 0:
        warnings.warn(
            f"Stream-0 box evaluation had {tel.truncations} truncated walks (max_steps reached)",
            RuntimeWarning,
            stacklevel=2,
        )

    diff = u_hat - ref
    loss_u = float(0.5 * np.sum(areas * w * (diff * diff - u_se * u_se)))
    loss_raw = float(0.5 * np.sum(areas * w * (diff * diff)))
    e_box = (w * diff).astype(np.float64)
    return {
        "loss": loss_u,
        "loss_raw": loss_raw,
        "u_hat": u_hat,
        "u_se": u_se,
        "e_box": e_box,
        "vr_walk": vr_walk,
        "beta_mean": beta_mean,
        "elapsed_s": tel.elapsed_s,
        "truncations": tel.truncations,
        "bad_weights": tel.bad_weights,
    }


# ---------------------------------------------------------------------------
# Surface Geometry, Mean Curvature, & Clamped Stencil Construction
# ---------------------------------------------------------------------------


def _ray_box_clearance(origins: np.ndarray, directions: np.ndarray, scene: FourPhysicsScene) -> np.ndarray:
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
    """Discrete vertex outward additive mean curvature H_obj = kappa_1 + kappa_2 (+2/R on sphere)."""
    if dual not in ("mixed", "barycentric"):
        raise ValueError(f"Unsupported dual area type {dual!r}")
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
    return np.asarray(vertex_h_obj, dtype=np.float64)[np.asarray(faces, dtype=np.int64)].mean(axis=1)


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


@dataclass(frozen=True)
class SurfaceStencils:
    """Clamped exterior surface scalar and tangential difference stencils."""

    face_idx: np.ndarray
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
    n_bad_total: int


def build_surface_stencils(
    scene: FourPhysicsScene,
    solid_mesh: LBVH,
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    tri_offset: int = 0,
    face_idx: np.ndarray | None = None,
    face_weights: np.ndarray | None = None,
    h_obj_face: np.ndarray | None = None,
    delta_n_s: float = 1e-4,
    delta_tan: float = 0.006,
    min_delta_n_t: float = 4e-4,
    sagitta_factor: float = 0.75,
    backend: str = "metal",
) -> SurfaceStencils:
    """Construct LBVH-clamped exterior scalar points and symmetric central-difference tangent stencils."""
    n_all = len(faces)
    if h_obj_face is None:
        h_all = face_mean_curvature(cotangent_mean_curvature(vertices, faces), faces)
    else:
        h_all = np.asarray(h_obj_face, dtype=np.float64)
        if h_all.shape != (n_all,):
            raise ValueError(f"Expected h_obj_face shape {(n_all,)}, got {h_all.shape}")

    f_idx = np.arange(n_all, dtype=np.int64) if face_idx is None else np.asarray(face_idx, dtype=np.int64)
    sub_faces = faces[f_idx]
    centroids, areas_raw, n_obj, t1, t2 = triangle_geometry(vertices, sub_faces)
    weights_eff = areas_raw.copy() if face_weights is None else np.asarray(face_weights, dtype=np.float64).copy()
    h_obj_f = h_all[f_idx]
    ign = (f_idx + int(tri_offset)).astype(np.int32)

    lo = np.asarray(scene.box_lo, dtype=np.float64)
    hi = np.asarray(scene.box_hi, dtype=np.float64)

    def _out_of_box(pts: np.ndarray) -> np.ndarray:
        return np.any(pts <= lo, axis=1) | np.any(pts >= hi, axis=1)

    clear_n = _ray_box_clearance(centroids, n_obj, scene)
    ray_n = lbvh_ray_dist(
        solid_mesh, centroids, n_obj, limit=clear_n, ignore_tri=ign, backend=backend
    ).astype(np.float64)
    lim_n = np.minimum(ray_n, clear_n)
    max_n = 0.4 * lim_n

    dn_s = np.minimum(float(delta_n_s), max_n)
    p_scalar = centroids + dn_s[:, None] * n_obj
    ins_s = mesh_contains(solid_mesh, p_scalar, backend=backend) | _out_of_box(p_scalar)
    for _ in range(12):
        if not np.any(ins_s):
            break
        dn_s[ins_s] = np.minimum(dn_s[ins_s] * 1.5 + 1e-5, 0.85 * lim_n[ins_s])
        p_scalar[ins_s] = centroids[ins_s] + dn_s[ins_s, None] * n_obj[ins_s]
        ins_s = mesh_contains(solid_mesh, p_scalar, backend=backend) | _out_of_box(p_scalar)

    sagitta = float(sagitta_factor) * (delta_tan**2) * np.abs(h_obj_f)
    curv_cap = 0.35 / np.maximum(np.abs(h_obj_f), 1.0)
    nom_dn_t = np.maximum(float(min_delta_n_t), np.minimum(sagitta, curv_cap))
    dn_t = np.minimum(nom_dn_t, max_n)
    p0 = centroids + dn_t[:, None] * n_obj
    ins_0 = mesh_contains(solid_mesh, p0, backend=backend) | _out_of_box(p0)
    for _ in range(12):
        if not np.any(ins_0):
            break
        dn_t[ins_0] = np.minimum(dn_t[ins_0] * 1.5 + 1e-5, 0.85 * lim_n[ins_0])
        p0[ins_0] = centroids[ins_0] + dn_t[ins_0, None] * n_obj[ins_0]
        ins_0 = mesh_contains(solid_mesh, p0, backend=backend) | _out_of_box(p0)

    n_bad_scalar = int(np.sum(ins_s))
    n_bad_base = int(np.sum(ins_0))
    safe_fallback = np.array([scene.box_hi[0] - 0.01, scene.box_hi[1] - 0.01, scene.box_hi[2] - 0.01], dtype=np.float64)
    if n_bad_scalar > 0:
        p_scalar[ins_s] = safe_fallback
        weights_eff[ins_s] = 0.0
    if n_bad_base > 0:
        p0[ins_0] = safe_fallback

    def _build_axis(t_dir: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, int]:
        c_pos = _ray_box_clearance(p0, t_dir, scene)
        c_neg = _ray_box_clearance(p0, -t_dir, scene)
        r_pos = lbvh_ray_dist(solid_mesh, p0, t_dir, limit=c_pos, ignore_tri=-1, backend=backend).astype(np.float64)
        r_neg = lbvh_ray_dist(solid_mesh, p0, -t_dir, limit=c_neg, ignore_tri=-1, backend=backend).astype(np.float64)
        h_pos = np.minimum(float(delta_tan), 0.45 * np.minimum(r_pos, c_pos))
        h_neg = np.minimum(float(delta_tan), 0.45 * np.minimum(r_neg, c_neg))
        for _ in range(24):
            p_pos = (p0 + h_pos[:, None] * t_dir).astype(np.float32)
            p_neg = (p0 - h_neg[:, None] * t_dir).astype(np.float32)
            bad_pos = mesh_contains(solid_mesh, p_pos, backend=backend) | _out_of_box(p_pos)
            bad_neg = mesh_contains(solid_mesh, p_neg, backend=backend) | _out_of_box(p_neg)
            if not np.any(bad_pos) and not np.any(bad_neg):
                break
            if np.any(bad_pos):
                h_pos[bad_pos] *= 0.5
            if np.any(bad_neg):
                h_neg[bad_neg] *= 0.5
        p_pos_f = (p0 + h_pos[:, None] * t_dir).astype(np.float32)
        p_neg_f = (p0 - h_neg[:, None] * t_dir).astype(np.float32)
        span = h_pos + h_neg
        still_bad = (
            ins_0
            | mesh_contains(solid_mesh, p_pos_f, backend=backend)
            | mesh_contains(solid_mesh, p_neg_f, backend=backend)
            | _out_of_box(p_pos_f)
            | _out_of_box(p_neg_f)
            | (span <= 1e-12)
        )
        n_bad = int(np.sum(still_bad))
        if n_bad > 0:
            p_pos_f[still_bad] = p0[still_bad].astype(np.float32)
            p_neg_f[still_bad] = p0[still_bad].astype(np.float32)
        h_eff = 0.5 * span
        n_clamped = int(np.sum((~still_bad) & (h_eff < float(delta_tan) * (1.0 - 1e-6))))
        inv_span = np.where(still_bad, 0.0, 1.0 / np.maximum(span, 1e-12)).astype(np.float32)
        st_pts = np.stack([p_pos_f, p_neg_f], axis=1)
        st_wts = np.stack([inv_span, -inv_span], axis=1)
        return h_eff, st_pts, st_wts, n_clamped, n_bad

    h_t1, st_t1, wt_t1, nc1, nb1 = _build_axis(t1)
    h_t2, st_t2, wt_t2, nc2, nb2 = _build_axis(t2)

    return SurfaceStencils(
        face_idx=f_idx,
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
        n_bad_total=n_bad_scalar + n_bad_base + nb1 + nb2,
    )


def _project_vn_omega_density(
    areas: np.ndarray,
    n_obj: np.ndarray,
    sub_faces: np.ndarray,
    n_verts: int,
    density: np.ndarray,
    density_var: np.ndarray,
    mode_velocities: dict[str, np.ndarray] | None,
) -> tuple[np.ndarray, dict[str, dict[str, float]]]:
    f_idx = np.asarray(sub_faces, dtype=np.int64)
    g_vert = np.zeros((n_verts, 3), dtype=np.float64)
    contrib = -(areas * density / 3.0)[:, None] * n_obj
    np.add.at(g_vert, f_idx[:, 0], contrib)
    np.add.at(g_vert, f_idx[:, 1], contrib)
    np.add.at(g_vert, f_idx[:, 2], contrib)

    modes_out: dict[str, dict[str, float]] = {}
    if mode_velocities is not None:
        for name, v_dot in mode_velocities.items():
            vd = np.asarray(v_dot, dtype=np.float64)
            vd_face = (vd[f_idx[:, 0]] + vd[f_idx[:, 1]] + vd[f_idx[:, 2]]) / 3.0
            v_n_omega = -np.einsum("ij,ij->i", vd_face, n_obj)
            w_f = areas * v_n_omega
            modes_out[name] = {
                "total": float(np.sum(w_f * density)),
                "se": float(math.sqrt(np.sum((w_f * w_f) * density_var))),
            }
    return g_vert, modes_out


def _triangle_quadrature_rule(order: int) -> tuple[np.ndarray, np.ndarray]:
    order = int(order)
    if order == 1:
        return np.full((1, 3), 1.0 / 3.0, dtype=np.float64), np.ones(1, dtype=np.float64)
    if order == 2:
        rule = np.full((3, 3), 1.0 / 6.0, dtype=np.float64) + 0.5 * np.eye(3, dtype=np.float64)
        return rule, np.full(3, 1.0 / 3.0, dtype=np.float64)
    if order < 3 or order > 12:
        raise ValueError(f"quad_order must be in 1..12, got {order}")
    t, wt = np.polynomial.legendre.leggauss(order)
    s, ws = np.polynomial.legendre.leggauss(max(2, (order + 1) // 2))
    t = 0.5 * (1.0 + t)
    s = 0.5 * (1.0 + s)
    r = np.repeat(t * t, len(s))[:, None]
    s_col = np.tile(s, len(t))[:, None]
    eye = np.eye(3, dtype=np.float64)
    segment = (1.0 - s_col) * eye[0] + s_col * eye[1]
    wedge = (1.0 - r) * segment + r / 3.0
    rule = np.concatenate([np.roll(wedge, i, axis=1) for i in range(3)], axis=0)
    weight = (t * (1.0 - t * t) * wt)[:, None] * ws[None, :] / 3.0
    probs = np.tile(weight.ravel(), 3)
    return rule, probs


# ---------------------------------------------------------------------------
# Per-Physics Unbatched Estimators (Reference & Tab. 3 Channel Ablation)
# ---------------------------------------------------------------------------


def _eval_surface_channel(
    problem: ICMLProblem,
    solid_mesh: LBVH,
    src_mesh: LBVH | None,
    stencils: SurfaceStencils,
    walks_scalar: int,
    walks_tan: int,
    *,
    bc_type: int,
    target_or_flux: float,
    robin_grid: np.ndarray | None,
    use_cv: bool,
    spline: BSpline3D | None,
    fixed_beta: float | None,
    query_id_offset: int,
    seed: int,
    stream: int,
    beta_max: float = 1.25,
    backend: str = "metal",
) -> dict[str, object]:
    n_q = len(stencils.centroids)
    q0 = np.arange(n_q, dtype=np.uint32) + np.uint32(query_id_offset)
    q1 = q0 + np.uint32(n_q)
    q2 = q0 + np.uint32(2 * n_q)

    t0 = time.perf_counter()
    if use_cv and spline is not None:
        ts = eval_points_cv(
            problem, stencils.p_scalar, walks_scalar, solid_mesh=solid_mesh, src_mesh=src_mesh,
            robin_grid=robin_grid, spline=spline, query_ids=q0, seed=seed, stream=stream, backend=backend,
        )
        tt1 = eval_stencil_cv(
            problem, stencils.stencil_t1, stencils.weights_t1, walks_tan, solid_mesh=solid_mesh, src_mesh=src_mesh,
            robin_grid=robin_grid, spline=spline, query_ids=q1, seed=seed, stream=stream, backend=backend,
        )
        tt2 = eval_stencil_cv(
            problem, stencils.stencil_t2, stencils.weights_t2, walks_tan, solid_mesh=solid_mesh, src_mesh=src_mesh,
            robin_grid=robin_grid, spline=spline, query_ids=q2, seed=seed, stream=stream, backend=backend,
        )
        cs = cross_fit_cv(ts, beta_max=beta_max, fixed_beta=fixed_beta)
        ct1 = cross_fit_cv(tt1, beta_max=beta_max, fixed_beta=fixed_beta)
        ct2 = cross_fit_cv(tt2, beta_max=beta_max, fixed_beta=fixed_beta)
        m_s, se_s = cs["estimate"], cs["stderr"]
        m_t1, se_t1 = ct1["estimate"], ct1["stderr"]
        m_t2, se_t2 = ct2["estimate"], ct2["stderr"]
        vr = {"s": float(cs["vr_walk"]), "t1": float(ct1["vr_walk"]), "t2": float(ct2["vr_walk"])}
    else:
        ts = eval_points(
            problem, stencils.p_scalar, walks_scalar, solid_mesh=solid_mesh, src_mesh=src_mesh,
            robin_grid=robin_grid, query_ids=q0, seed=seed, stream=stream, backend=backend,
        )
        tt1 = eval_stencil(
            problem, stencils.stencil_t1, stencils.weights_t1, walks_tan, solid_mesh=solid_mesh, src_mesh=src_mesh,
            robin_grid=robin_grid, query_ids=q1, seed=seed, stream=stream, backend=backend,
        )
        tt2 = eval_stencil(
            problem, stencils.stencil_t2, stencils.weights_t2, walks_tan, solid_mesh=solid_mesh, src_mesh=src_mesh,
            robin_grid=robin_grid, query_ids=q2, seed=seed, stream=stream, backend=backend,
        )
        m_s, se_s = ts.mean, ts.stderr
        m_t1, se_t1 = tt1.mean, tt1.stderr
        m_t2, se_t2 = tt2.mean, tt2.stderr
        vr = {"s": 1.0, "t1": 1.0, "t2": 1.0}
    elapsed = time.perf_counter() - t0

    bad = ts.bad_weights + tt1.bad_weights + tt2.bad_weights
    trunc = ts.truncations + tt1.truncations + tt2.truncations
    if bad > 0:
        raise RuntimeError(f"_eval_surface_channel encountered {bad} bad walk weights")

    if bc_type == I3_BC_ROBIN:
        mu = float(problem.h_C)
        scale_s = 1.0 / (1.0 + stencils.delta_n_s * mu)
        val = (m_s + stencils.delta_n_s * mu * float(target_or_flux)) * scale_s
        val_se = se_s * scale_s
        scale_t = (1.0 + 0.5 * stencils.h_obj_face * stencils.delta_n_t) / (1.0 + stencils.delta_n_t * mu)
    elif bc_type == I3_BC_NEUMANN:
        val = m_s + stencils.delta_n_s * float(target_or_flux)
        val_se = se_s
        scale_t = 1.0 + 0.5 * stencils.h_obj_face * stencils.delta_n_t
    else:
        raise ValueError(f"Unsupported surface stencil bc_type {bc_type}")

    return {
        "val": val,
        "val_se": val_se,
        "gt1": m_t1 * scale_t,
        "gt1_se": se_t1 * np.abs(scale_t),
        "gt2": m_t2 * scale_t,
        "gt2_se": se_t2 * np.abs(scale_t),
        "vr": vr,
        "elapsed_s": elapsed,
        "bad_weights": bad,
        "truncations": trunc,
    }


def compute_vol_source_gradient(
    scene: FourPhysicsScene,
    e_box: np.ndarray,
    *,
    vertices_src: np.ndarray,
    faces_src: np.ndarray,
    solid_mesh: LBVH | None,
    src_mesh: LBVH | None,
    walks_lam: int,
    face_idx: np.ndarray | None = None,
    face_weights: np.ndarray | None = None,
    use_cv: bool = True,
    sp_lam: BSpline3D | None = None,
    mode_velocities: dict[str, np.ndarray] | None = None,
    seeds: AdjointSeeds = AdjointSeeds(),
    query_id_offset: int = 0,
    beta_max: float = 1.25,
    problem_kwargs: dict[str, object] | None = None,
    policy: CVPolicy | None = None,
    backend: str = "metal",
) -> dict[str, object]:
    """Compute shape gradient for permeable volumetric source: dJ = +int q_I * lam * (v . n_obj) dS."""
    cfg = DEFAULT_POLICY if policy is None else policy
    prob_adj = ICMLProblem.adjoint_from_scene(scene, **_problem_options(problem_kwargs, cfg))
    f_idx = np.arange(len(faces_src), dtype=np.int64) if face_idx is None else np.asarray(face_idx, dtype=np.int64)
    sub_faces = np.asarray(faces_src, dtype=np.int64)[f_idx]
    centroids, areas_raw, n_obj, _, _ = triangle_geometry(vertices_src, sub_faces)
    areas = areas_raw if face_weights is None else np.asarray(face_weights, dtype=np.float64)

    q_ids = np.arange(len(f_idx), dtype=np.uint32) + np.uint32(query_id_offset)
    grid = np.asarray(e_box, dtype=np.float32).ravel()
    seed_a, stream_a = seeds.adjoint

    t0 = time.perf_counter()
    if use_cv and cfg.adjoint and sp_lam is not None:
        tel = eval_points_cv(
            prob_adj, centroids, walks_lam, solid_mesh=solid_mesh, src_mesh=src_mesh,
            robin_grid=grid, spline=sp_lam, query_ids=q_ids, seed=seed_a, stream=stream_a, backend=backend,
        )
        cf = cross_fit_cv(tel, beta_max=beta_max, fixed_beta=cfg.fixed_beta)
        lam, lam_se = cf["estimate"], cf["stderr"]
        vr_walk = float(cf["vr_walk"])
    else:
        tel = eval_points(
            prob_adj, centroids, walks_lam, solid_mesh=solid_mesh, src_mesh=src_mesh,
            robin_grid=grid, query_ids=q_ids, seed=seed_a, stream=stream_a, backend=backend,
        )
        lam, lam_se = tel.mean, tel.stderr
        vr_walk = 1.0
    elapsed = time.perf_counter() - t0
    if tel.bad_weights > 0:
        raise RuntimeError(f"compute_vol_source_gradient encountered {tel.bad_weights} bad walk weights")

    density_vn_omega = -float(scene.q_I) * lam
    density_var = (float(scene.q_I) * lam_se) ** 2
    g_vert, modes_out = _project_vn_omega_density(
        areas, n_obj, sub_faces, len(vertices_src), density_vn_omega, density_var, mode_velocities,
    )
    return {
        "g_vert": g_vert,
        "modes": modes_out,
        "lam": lam,
        "lam_se": lam_se,
        "vr_walk": vr_walk,
        "elapsed_s": elapsed,
        "truncations": tel.truncations,
        "bad_weights": tel.bad_weights,
    }


def compute_robin_or_neumann_gradient(
    scene: FourPhysicsScene,
    e_box: np.ndarray,
    *,
    bc_type: int,
    vertices: np.ndarray,
    faces: np.ndarray,
    solid_mesh: LBVH,
    src_mesh: LBVH | None,
    tri_offset: int,
    walks_scalar_adj: int,
    walks_tan_adj: int,
    walks_scalar_pri: int,
    walks_tan_pri: int,
    face_idx: np.ndarray | None = None,
    face_weights: np.ndarray | None = None,
    h_obj_face: np.ndarray | None = None,
    use_cv: bool = True,
    sp_u: BSpline3D | None = None,
    sp_lam: BSpline3D | None = None,
    mode_velocities: dict[str, np.ndarray] | None = None,
    delta_n_s: float = 1e-4,
    delta_tan: float = 0.006,
    seeds: AdjointSeeds = AdjointSeeds(),
    query_id_offset: int = 100_000,
    beta_max: float = 1.25,
    problem_kwargs: dict[str, object] | None = None,
    policy: CVPolicy | None = None,
    backend: str = "metal",
) -> dict[str, object]:
    """Compute moving-surface Hadamard shape gradient for Robin (Eq. 12) or Neumann (Tab. 1) walls."""
    if bc_type not in (I3_BC_ROBIN, I3_BC_NEUMANN):
        raise ValueError(f"Expected I3_BC_ROBIN or I3_BC_NEUMANN, got {bc_type}")

    cfg = DEFAULT_POLICY if policy is None else policy
    stencils = build_surface_stencils(
        scene, solid_mesh, vertices, faces, tri_offset=tri_offset,
        face_idx=face_idx, face_weights=face_weights, h_obj_face=h_obj_face,
        delta_n_s=delta_n_s, delta_tan=delta_tan, backend=backend,
    )
    prob_adj = ICMLProblem.adjoint_from_scene(scene, **_problem_options(problem_kwargs, cfg))
    prob_pri = ICMLProblem.from_scene(scene, **_problem_options(problem_kwargs, cfg))
    grid = np.asarray(e_box, dtype=np.float32).ravel()

    adj_s = _eval_surface_channel(
        prob_adj, solid_mesh, src_mesh, stencils, walks_scalar_adj, walks_tan_adj,
        bc_type=bc_type, target_or_flux=0.0, robin_grid=grid,
        use_cv=use_cv and cfg.adjoint, spline=sp_lam, fixed_beta=cfg.fixed_beta,
        query_id_offset=query_id_offset,
        seed=seeds.adjoint[0], stream=seeds.adjoint[1], beta_max=beta_max, backend=backend,
    )
    pri_target = scene.u_C if bc_type == I3_BC_ROBIN else scene.g_N
    pri_s = _eval_surface_channel(
        prob_pri, solid_mesh, src_mesh, stencils, walks_scalar_pri, walks_tan_pri,
        bc_type=bc_type, target_or_flux=pri_target, robin_grid=None,
        use_cv=use_cv and cfg.primal, spline=sp_u, fixed_beta=cfg.fixed_beta,
        query_id_offset=query_id_offset,
        seed=seeds.primal[0], stream=seeds.primal[1], beta_max=beta_max, backend=backend,
    )

    h_omega = -stencils.h_obj_face
    sig = float(scene.sigma)
    lam, lam_se = adj_s["val"], adj_s["val_se"]
    u, u_se = pri_s["val"], pri_s["val_se"]

    if bc_type == I3_BC_ROBIN:
        h_c, u_c = float(scene.h_C), float(scene.u_C)
        c_hc = (h_omega - h_c) * h_c
        rhs_nc = c_hc * u_c + (-sig - c_hc) * u
        rhs_nc_se = np.abs(-sig - c_hc) * u_se
    else:
        g_n = float(scene.g_N)
        rhs_nc = h_omega * g_n - sig * u
        rhs_nc_se = sig * u_se

    nc = lam * rhs_nc
    nc_var = _indep_product_var(lam, lam_se, rhs_nc, rhs_nc_se)

    tan = -(adj_s["gt1"] * pri_s["gt1"] + adj_s["gt2"] * pri_s["gt2"])
    t1_var = _indep_product_var(adj_s["gt1"], adj_s["gt1_se"], pri_s["gt1"], pri_s["gt1_se"])
    t2_var = _indep_product_var(adj_s["gt2"], adj_s["gt2_se"], pri_s["gt2"], pri_s["gt2_se"])
    tan_var = t1_var + t2_var

    sub_faces = np.asarray(faces, dtype=np.int64)[stencils.face_idx]
    g_vert, modes_out = _project_vn_omega_density(
        stencils.areas, stencils.n_obj, sub_faces, len(vertices), nc + tan, nc_var + tan_var, mode_velocities,
    )
    return {
        "g_vert": g_vert,
        "modes": modes_out,
        "density_nc": nc,
        "density_tan": tan,
        "adj_vr": adj_s["vr"],
        "pri_vr": pri_s["vr"],
        "elapsed_s": float(adj_s["elapsed_s"]) + float(pri_s["elapsed_s"]),
        "truncations": int(adj_s["truncations"]) + int(pri_s["truncations"]),
        "bad_weights": int(adj_s["bad_weights"]) + int(pri_s["bad_weights"]),
        "stencils": stencils,
    }


def compute_dirichlet_gradient(
    scene: FourPhysicsScene,
    e_box: np.ndarray,
    *,
    vertices_dir: np.ndarray,
    faces_dir: np.ndarray,
    solid_mesh: LBVH,
    src_mesh: LBVH | None,
    tri_offset: int,
    walks_lam: int,
    walks_u: int,
    face_idx: np.ndarray | None = None,
    face_weights: np.ndarray | None = None,
    ell: float = 0.002,
    quad_order: int = 2,
    use_cv: bool = True,
    sp_u: BSpline3D | None = None,
    sp_lam: BSpline3D | None = None,
    mode_velocities: dict[str, np.ndarray] | None = None,
    seeds: AdjointSeeds = AdjointSeeds(),
    query_id_offset: int = 300_000,
    beta_max: float = 1.0,
    problem_kwargs: dict[str, object] | None = None,
    policy: CVPolicy | None = None,
    backend: str = "metal",
) -> dict[str, object]:
    """Compute Dirichlet Hadamard shape gradient via matched-offset or Eq. (19) curvature correction."""
    cfg = DEFAULT_POLICY if policy is None else policy
    v_arr = np.asarray(vertices_dir, dtype=np.float64)
    f_all = np.asarray(faces_dir, dtype=np.int64)
    f_idx = np.arange(len(f_all), dtype=np.int64) if face_idx is None else np.asarray(face_idx, dtype=np.int64)
    sub_faces = f_all[f_idx]
    _, areas_raw, n_tri, _, _ = triangle_geometry(v_arr, sub_faces)
    tri_weights = areas_raw.copy() if face_weights is None else np.asarray(face_weights, dtype=np.float64).copy()

    rule, probs = _triangle_quadrature_rule(quad_order)
    n_q_tri = len(rule)
    tris = v_arr[sub_faces]
    pts_q = np.einsum("qk,tkd->tqd", rule, tris).reshape(-1, 3)
    n_q = np.repeat(n_tri, n_q_tri, axis=0)
    bary_q = np.tile(rule, (len(sub_faces), 1))
    w_q = (tri_weights[:, None] * probs[None, :]).ravel()
    tri_local_q = np.repeat(np.arange(len(sub_faces), dtype=np.int64), n_q_tri)
    ign_q = np.repeat((f_idx + int(tri_offset)).astype(np.int32), n_q_tri)

    clear_n = _ray_box_clearance(pts_q, n_q, scene)
    ray_n = lbvh_ray_dist(
        solid_mesh, pts_q, n_q, limit=clear_n, ignore_tri=ign_q, backend=backend
    ).astype(np.float64)
    lim_n = np.minimum(ray_n, clear_n)
    ell_eff = np.minimum(float(ell), 0.4 * lim_n)
    s_plus = pts_q + ell_eff[:, None] * n_q

    lo = np.asarray(scene.box_lo, dtype=np.float64)
    hi = np.asarray(scene.box_hi, dtype=np.float64)
    bad_p = mesh_contains(solid_mesh, s_plus, backend=backend) | np.any(s_plus <= lo, axis=1) | np.any(s_plus >= hi, axis=1)
    for _ in range(10):
        if not np.any(bad_p):
            break
        ell_eff[bad_p] *= 0.5
        s_plus[bad_p] = pts_q[bad_p] + ell_eff[bad_p, None] * n_q[bad_p]
        bad_p = mesh_contains(solid_mesh, s_plus, backend=backend) | np.any(s_plus <= lo, axis=1) | np.any(s_plus >= hi, axis=1)
    if np.any(bad_p):
        safe = np.array([scene.box_hi[0] - 0.01, scene.box_hi[1] - 0.01, scene.box_hi[2] - 0.01], dtype=np.float64)
        s_plus[bad_p] = safe
        w_q[bad_p] = 0.0

    prob_adj = ICMLProblem.adjoint_from_scene(scene, **_problem_options(problem_kwargs, cfg))
    prob_pri = ICMLProblem.from_scene(scene, **_problem_options(problem_kwargs, cfg))
    grid = np.asarray(e_box, dtype=np.float32).ravel()
    q_ids = np.arange(len(pts_q), dtype=np.uint32) + np.uint32(query_id_offset)

    h_q: np.ndarray | None = None
    if cfg.curvature_correction or cfg.paired_curvature:
        h_v = cotangent_mean_curvature(v_arr, f_all)
        h_q = (h_v[sub_faces] @ rule.T).ravel()

    def _eval_dn(prob, walks, robin_g, trace_val, sp, seed_pair, enabled):
        t0 = time.perf_counter()
        correction = 0.0
        if use_cv and enabled and sp is not None:
            tel = eval_points_cv(
                prob, s_plus, walks, solid_mesh=solid_mesh, src_mesh=src_mesh,
                robin_grid=robin_g, spline=sp, query_ids=q_ids,
                seed=seed_pair[0], stream=seed_pair[1], backend=backend,
            )
            cf = cross_fit_cv(tel, beta_max=beta_max, fixed_beta=cfg.fixed_beta)
            val_plus = cf["estimate"]
            se_plus = cf["stderr"]
            dn = (val_plus - float(trace_val)) / ell_eff
            vr = float(cf["vr_walk"])
            if cfg.taylor or cfg.paired_taylor:
                betas_taylor = np.clip(cf["betas"], 0.0, 1.0)
                both = eval_spline3(sp, np.vstack([pts_q, s_plus]), backend=backend).astype(np.float64)
                surf_sp, plus_sp = np.split(both, 2)
                dn_tilde_s = np.einsum("ij,ij->i", surf_sp[:, 1:4], n_q)
                fd_tilde = (plus_sp[:, 0] - surf_sp[:, 0]) / ell_eff
                correction = betas_taylor * (dn_tilde_s - fd_tilde)
            dn_se = se_plus / ell_eff
        else:
            tel = eval_points(
                prob, s_plus, walks, solid_mesh=solid_mesh, src_mesh=src_mesh,
                robin_grid=robin_g, query_ids=q_ids,
                seed=seed_pair[0], stream=seed_pair[1], backend=backend,
            )
            dn = (tel.mean - float(trace_val)) / ell_eff
            dn_se = tel.stderr / ell_eff
            vr = 1.0
        elapsed = time.perf_counter() - t0
        if tel.bad_weights > 0:
            raise RuntimeError(f"Dirichlet normal-deriv walk encountered {tel.bad_weights} bad weights")
        return dn, correction, dn_se, vr, elapsed, tel.truncations, tel.bad_weights

    fd_lam, corr_lam, dn_lam_se, vr_lam, dt_lam, tr_lam, bw_lam = _eval_dn(
        prob_adj, walks_lam, grid, 0.0, sp_lam, seeds.adjoint, cfg.adjoint
    )
    fd_u, corr_u, dn_u_se, vr_u, dt_u, tr_u, bw_u = _eval_dn(
        prob_pri, walks_u, None, scene.g_D, sp_u, seeds.primal, cfg.primal
    )

    def _project(*, taylor: bool, curvature: bool) -> dict[str, object]:
        dn_u_cur = fd_u + corr_u if taylor else fd_u
        dn_lam_cur = fd_lam + corr_lam if taylor else fd_lam
        se_u_cur = dn_u_se
        se_lam_cur = dn_lam_se
        curv_guarded = 0
        if curvature:
            assert h_q is not None
            dn_u_cur, sc_u, gu = apply_dirichlet_curvature_correction(
                dn_u_cur, ell_eff, h_q, sigma=scene.sigma, trace_val=scene.g_D, max_guard=cfg.curvature_guard,
            )
            dn_lam_cur, sc_l, gl = apply_dirichlet_curvature_correction(
                dn_lam_cur, ell_eff, h_q, sigma=scene.sigma, trace_val=0.0, max_guard=cfg.curvature_guard,
            )
            se_u_cur = se_u_cur * np.abs(sc_u)
            se_lam_cur = se_lam_cur * np.abs(sc_l)
            curv_guarded = max(gu, gl)

        density = dn_u_cur * dn_lam_cur
        density_var = _indep_product_var(dn_u_cur, se_u_cur, dn_lam_cur, se_lam_cur)

        g_vert = np.zeros((len(v_arr), 3), dtype=np.float64)
        contrib = -(w_q * density)[:, None, None] * bary_q[:, :, None] * n_q[:, None, :]
        np.add.at(g_vert, sub_faces[tri_local_q].ravel(), contrib.reshape(-1, 3))

        modes_out: dict[str, dict[str, float]] = {}
        if mode_velocities is not None:
            for name, v_dot in mode_velocities.items():
                vd = np.asarray(v_dot, dtype=np.float64)
                vd_q = np.einsum("qk,tkd->tqd", rule, vd[sub_faces]).reshape(-1, 3)
                v_n_omega = -np.einsum("ij,ij->i", vd_q, n_q)
                wf = w_q * v_n_omega
                modes_out[name] = {
                    "total": float(np.sum(wf * density)),
                    "se": float(math.sqrt(np.sum((wf * wf) * density_var))),
                }

        return {
            "g_vert": g_vert,
            "modes": modes_out,
            "dn_u": dn_u_cur,
            "dn_lam": dn_lam_cur,
            "taylor": taylor,
            "curvature_correction": curvature,
            "curvature_guarded": int(curv_guarded),
        }

    result = _project(taylor=cfg.taylor, curvature=cfg.curvature_correction)
    if cfg.paired_taylor:
        result["alternate"] = _project(taylor=not cfg.taylor, curvature=cfg.curvature_correction)
    if cfg.paired_curvature:
        result["alternate_curvature"] = _project(taylor=cfg.taylor, curvature=not cfg.curvature_correction)

    return {
        **result,
        "ell_eff": ell_eff,
        "invalid_samples": int(np.count_nonzero(bad_p)),
        "vr_u": vr_u,
        "vr_lam": vr_lam,
        "elapsed_s": dt_lam + dt_u,
        "truncations": tr_lam + tr_u,
        "bad_weights": bw_lam + bw_u,
    }


def compute_four_physics_gradients(
    scene: FourPhysicsScene,
    e_box: np.ndarray,
    *,
    meshes: dict[str, tuple[np.ndarray, np.ndarray]],
    solid_mesh: LBVH | None = None,
    src_mesh: LBVH | None = None,
    walks_src: int = 24,
    walks_robin_scalar: int = 8,
    walks_robin_tan: int = 4,
    walks_neumann_scalar: int = 6,
    walks_neumann_tan: int = 4,
    walks_dirichlet: int = 16,
    batch_faces: dict[str, int] | None = None,
    rng: np.random.Generator | None = None,
    use_cv: bool = True,
    sp_u: BSpline3D | None = None,
    sp_lam: BSpline3D | None = None,
    mode_velocities: dict[str, dict[str, np.ndarray]] | None = None,
    ell_dir: float = 0.002,
    quad_order_dir: int = 2,
    delta_n_s: float = 1e-4,
    delta_tan: float = 0.006,
    seeds: AdjointSeeds = AdjointSeeds(),
    beta_max: float = 1.25,
    problem_kwargs: dict[str, object] | None = None,
    policy: CVPolicy | None = None,
    backend: str = "metal",
) -> dict[str, object]:
    """Simultaneous unbatched 4-physics vertex gradients from ONE shared adjoint field."""
    l_src = scene.letter_for("source")
    l_rob = scene.letter_for("robin")
    l_neu = scene.letter_for("neumann")
    l_dir = scene.letter_for("dirichlet")

    v_src, f_src = meshes[l_src]
    v_rob, f_rob = meshes[l_rob]
    v_neu, f_neu = meshes[l_neu]
    v_dir, f_dir = meshes[l_dir]

    if src_mesh is None:
        src_mesh = LBVH.build(v_src, f_src, bc_type=I3_BC_ROBIN)
    if solid_mesh is None:
        solid_mesh = LBVH.build_scene([
            (v_rob, f_rob, I3_BC_ROBIN),
            (v_neu, f_neu, I3_BC_NEUMANN),
            (v_dir, f_dir, I3_BC_DIRICHLET),
        ])

    off_rob, off_neu, off_dir = solid_mesh.part_offsets

    def _maybe_subsample(letter: str, verts: np.ndarray, faces: np.ndarray):
        if batch_faces is None or batch_faces.get(letter, 0) <= 0 or rng is None:
            return None, None
        _, areas, _, _, _ = triangle_geometry(verts, faces)
        idx, wts, _ = sample_stratified_faces(areas, int(batch_faces[letter]), rng)
        return idx, wts

    idx_src, wt_src = _maybe_subsample(l_src, v_src, f_src)
    idx_rob, wt_rob = _maybe_subsample(l_rob, v_rob, f_rob)
    idx_neu, wt_neu = _maybe_subsample(l_neu, v_neu, f_neu)
    idx_dir, wt_dir = _maybe_subsample(l_dir, v_dir, f_dir)

    mv = mode_velocities or {}

    res_src = compute_vol_source_gradient(
        scene, e_box, vertices_src=v_src, faces_src=f_src, solid_mesh=solid_mesh, src_mesh=src_mesh,
        walks_lam=walks_src, face_idx=idx_src, face_weights=wt_src,
        use_cv=use_cv, sp_lam=sp_lam, mode_velocities=mv.get(l_src),
        seeds=seeds, query_id_offset=0, beta_max=beta_max, problem_kwargs=problem_kwargs, policy=policy, backend=backend,
    )
    res_rob = compute_robin_or_neumann_gradient(
        scene, e_box, bc_type=I3_BC_ROBIN, vertices=v_rob, faces=f_rob,
        solid_mesh=solid_mesh, src_mesh=src_mesh, tri_offset=off_rob,
        walks_scalar_adj=walks_robin_scalar, walks_tan_adj=walks_robin_tan,
        walks_scalar_pri=walks_robin_scalar, walks_tan_pri=walks_robin_tan,
        face_idx=idx_rob, face_weights=wt_rob, use_cv=use_cv, sp_u=sp_u, sp_lam=sp_lam,
        mode_velocities=mv.get(l_rob), delta_n_s=delta_n_s, delta_tan=delta_tan,
        seeds=seeds, query_id_offset=100_000, beta_max=beta_max, problem_kwargs=problem_kwargs, policy=policy, backend=backend,
    )
    res_neu = compute_robin_or_neumann_gradient(
        scene, e_box, bc_type=I3_BC_NEUMANN, vertices=v_neu, faces=f_neu,
        solid_mesh=solid_mesh, src_mesh=src_mesh, tri_offset=off_neu,
        walks_scalar_adj=walks_neumann_scalar, walks_tan_adj=walks_neumann_tan,
        walks_scalar_pri=walks_neumann_scalar, walks_tan_pri=walks_neumann_tan,
        face_idx=idx_neu, face_weights=wt_neu, use_cv=use_cv, sp_u=sp_u, sp_lam=sp_lam,
        mode_velocities=mv.get(l_neu), delta_n_s=delta_n_s, delta_tan=delta_tan,
        seeds=seeds, query_id_offset=200_000, beta_max=beta_max, problem_kwargs=problem_kwargs, policy=policy, backend=backend,
    )
    res_dir = compute_dirichlet_gradient(
        scene, e_box, vertices_dir=v_dir, faces_dir=f_dir,
        solid_mesh=solid_mesh, src_mesh=src_mesh, tri_offset=off_dir,
        walks_lam=walks_dirichlet, walks_u=walks_dirichlet, face_idx=idx_dir, face_weights=wt_dir,
        ell=ell_dir, quad_order=quad_order_dir, use_cv=use_cv, sp_u=sp_u, sp_lam=sp_lam,
        mode_velocities=mv.get(l_dir), seeds=seeds, query_id_offset=300_000,
        beta_max=min(beta_max, 1.0), problem_kwargs=problem_kwargs, policy=policy, backend=backend,
    )

    res_by_letter = {l_src: res_src, l_rob: res_rob, l_neu: res_neu, l_dir: res_dir}
    total_trunc = int(
        res_src["truncations"] + res_rob["truncations"] + res_neu["truncations"] + res_dir["truncations"]
    )
    total_invalid = int(res_dir["invalid_samples"])
    if total_trunc > 0 or total_invalid > 0:
        warnings.warn(
            f"compute_four_physics_gradients encountered truncations={total_trunc}, "
            f"invalid_dirichlet_samples={total_invalid}",
            RuntimeWarning,
            stacklevel=2,
        )
    return {
        "I": res_by_letter["I"],
        "C": res_by_letter["C"],
        "M": res_by_letter["M"],
        "L": res_by_letter["L"],
        "grads": {letter: res_by_letter[letter]["g_vert"] for letter in LETTER_NAMES},
        "elapsed_s": res_src["elapsed_s"] + res_rob["elapsed_s"] + res_neu["elapsed_s"] + res_dir["elapsed_s"],
        "truncations": total_trunc,
        "bad_weights": res_src["bad_weights"] + res_rob["bad_weights"] + res_neu["bad_weights"] + res_dir["bad_weights"],
        "invalid_samples": total_invalid,
    }


# ---------------------------------------------------------------------------
# Bit-Exact Batched Metal Dispatch + Zero-Bias Surface-Quadrature Control
# ---------------------------------------------------------------------------


def _slice_cv_tel(tel: CVWalkTelemetry, start: int, end: int) -> CVWalkTelemetry:
    wpq = None if tel.walks_per_query is None else tel.walks_per_query[start:end]
    return CVWalkTelemetry(walks=tel.walks, moments=tel.moments[start:end], elapsed_s=tel.elapsed_s, walks_per_query=wpq)


def _slice_raw_tel(tel: WalkTelemetry, start: int, end: int) -> WalkTelemetry:
    wpq = None if tel.walks_per_query is None else tel.walks_per_query[start:end]
    return WalkTelemetry(walks=tel.walks, moments=tel.moments[start:end], elapsed_s=tel.elapsed_s, walks_per_query=wpq)


def _eval_point_groups(
    prob: ICMLProblem,
    blocks: list[dict[str, object]],
    *,
    solid_mesh: LBVH,
    src_mesh: LBVH | None,
    robin_grid: np.ndarray | None,
    use_cv: bool,
    spline: BSpline3D | None,
    fixed_beta: float | None,
    seed: int,
    stream: int,
    backend: str,
) -> dict[str, dict[str, object]]:
    groups: dict[int, list[dict[str, object]]] = {}
    for blk in blocks:
        groups.setdefault(int(blk["walks"]), []).append(blk)

    results: dict[str, dict[str, object]] = {}
    for walks, grp in groups.items():
        pts_all = np.vstack([np.asarray(b["pts"], dtype=np.float64) for b in grp])
        qids_all = np.concatenate([np.asarray(b["qids"], dtype=np.uint32) for b in grp])
        t0 = time.perf_counter()
        if use_cv and spline is not None:
            tel = eval_points_cv(
                prob, pts_all, walks, solid_mesh=solid_mesh, src_mesh=src_mesh,
                robin_grid=robin_grid, spline=spline, query_ids=qids_all,
                seed=seed, stream=stream, backend=backend,
            )
        else:
            tel = eval_points(
                prob, pts_all, walks, solid_mesh=solid_mesh, src_mesh=src_mesh,
                robin_grid=robin_grid, query_ids=qids_all,
                seed=seed, stream=stream, backend=backend,
            )
        dt_grp = time.perf_counter() - t0
        if tel.bad_weights > 0:
            raise RuntimeError(f"Batched eval_points encountered {tel.bad_weights} bad walk weights")

        n_tot = max(1, len(pts_all))
        off = 0
        for b in grp:
            n_b = len(b["pts"])
            frac_b = float(n_b) / float(n_tot)
            if use_cv and spline is not None:
                sub_tel = _slice_cv_tel(tel, off, off + n_b)
                cf = cross_fit_cv(sub_tel, beta_max=float(b["beta_max"]), fixed_beta=fixed_beta)
                est, se, vr = cf["estimate"], cf["stderr"], float(cf["vr_walk"])
            else:
                sub_tel = _slice_raw_tel(tel, off, off + n_b)
                est, se, vr = sub_tel.mean, sub_tel.stderr, 1.0
            results[str(b["key"])] = {
                "mean": est,
                "stderr": se,
                "vr_walk": vr,
                "elapsed_s": dt_grp * frac_b,
                "truncations": int(sub_tel.truncations),
                "bad_weights": int(sub_tel.bad_weights),
            }
            off += n_b
    return results


def _eval_stencil_groups(
    prob: ICMLProblem,
    blocks: list[dict[str, object]],
    *,
    solid_mesh: LBVH,
    src_mesh: LBVH | None,
    robin_grid: np.ndarray | None,
    use_cv: bool,
    spline: BSpline3D | None,
    fixed_beta: float | None,
    seed: int,
    stream: int,
    backend: str,
) -> dict[str, dict[str, object]]:
    groups: dict[int, list[dict[str, object]]] = {}
    for blk in blocks:
        groups.setdefault(int(blk["walks"]), []).append(blk)

    results: dict[str, dict[str, object]] = {}
    for walks, grp in groups.items():
        pts_all = np.concatenate([np.asarray(b["pts"], dtype=np.float32) for b in grp], axis=0)
        wts_all = np.concatenate([np.asarray(b["wts"], dtype=np.float32) for b in grp], axis=0)
        qids_all = np.concatenate([np.asarray(b["qids"], dtype=np.uint32) for b in grp], axis=0)
        t0 = time.perf_counter()
        if use_cv and spline is not None:
            tel = eval_stencil_cv(
                prob, pts_all, wts_all, walks, solid_mesh=solid_mesh, src_mesh=src_mesh,
                robin_grid=robin_grid, spline=spline, query_ids=qids_all,
                seed=seed, stream=stream, backend=backend,
            )
        else:
            tel = eval_stencil(
                prob, pts_all, wts_all, walks, solid_mesh=solid_mesh, src_mesh=src_mesh,
                robin_grid=robin_grid, query_ids=qids_all,
                seed=seed, stream=stream, backend=backend,
            )
        dt_grp = time.perf_counter() - t0
        if tel.bad_weights > 0:
            raise RuntimeError(f"Batched eval_stencil encountered {tel.bad_weights} bad walk weights")

        n_tot = max(1, len(pts_all))
        off = 0
        for b in grp:
            n_b = len(b["pts"])
            frac_b = float(n_b) / float(n_tot)
            if use_cv and spline is not None:
                sub_tel = _slice_cv_tel(tel, off, off + n_b)
                cf = cross_fit_cv(sub_tel, beta_max=float(b["beta_max"]), fixed_beta=fixed_beta)
                est, se, vr = cf["estimate"], cf["stderr"], float(cf["vr_walk"])
            else:
                sub_tel = _slice_raw_tel(tel, off, off + n_b)
                est, se, vr = sub_tel.mean, sub_tel.stderr, 1.0
            results[str(b["key"])] = {
                "mean": est,
                "stderr": se,
                "vr_walk": vr,
                "elapsed_s": dt_grp * frac_b,
                "truncations": int(sub_tel.truncations),
                "bad_weights": int(sub_tel.bad_weights),
            }
            off += n_b
    return results


def _spline_surface_proxy_robin_or_neumann(
    scene: FourPhysicsScene,
    bc_type: int,
    centroids_all: np.ndarray,
    t1_all: np.ndarray,
    t2_all: np.ndarray,
    h_obj_all: np.ndarray,
    sp_u: BSpline3D,
    sp_lam: BSpline3D,
    *,
    backend: str = "metal",
) -> np.ndarray:
    su = eval_spline3(sp_u, centroids_all, backend=backend).astype(np.float64)
    sl = eval_spline3(sp_lam, centroids_all, backend=backend).astype(np.float64)
    u_sp, gu_sp = su[:, 0], su[:, 1:4]
    l_sp, gl_sp = sl[:, 0], sl[:, 1:4]
    tan_sp = -(
        np.einsum("ij,ij->i", gl_sp, t1_all) * np.einsum("ij,ij->i", gu_sp, t1_all)
        + np.einsum("ij,ij->i", gl_sp, t2_all) * np.einsum("ij,ij->i", gu_sp, t2_all)
    )
    h_omega = -h_obj_all
    sig = float(scene.sigma)
    if bc_type == I3_BC_ROBIN:
        h_c, u_c = float(scene.h_C), float(scene.u_C)
        c_hc = (h_omega - h_c) * h_c
        nc_sp = l_sp * (c_hc * u_c + (-sig - c_hc) * u_sp)
    elif bc_type == I3_BC_NEUMANN:
        g_n = float(scene.g_N)
        nc_sp = l_sp * (h_omega * g_n - sig * u_sp)
    else:
        raise ValueError(f"Unsupported bc_type {bc_type}")
    return nc_sp + tan_sp


def compute_four_physics_gradients_batched(
    scene: FourPhysicsScene,
    e_box: np.ndarray,
    *,
    meshes: dict[str, tuple[np.ndarray, np.ndarray]],
    solid_mesh: LBVH,
    src_mesh: LBVH,
    walks_src: int,
    walks_robin_scalar: int,
    walks_robin_tan: int,
    walks_neumann_scalar: int,
    walks_neumann_tan: int,
    walks_dirichlet: int,
    batch_faces: dict[str, int] | None = None,
    rng: np.random.Generator | None = None,
    use_cv: bool = True,
    surface_control: bool = True,
    sp_u: BSpline3D | None = None,
    sp_lam: BSpline3D | None = None,
    ell_dir: float = 0.002,
    quad_order_dir: int = 2,
    delta_n_s: float = 1e-4,
    delta_tan: float = 0.006,
    seeds: AdjointSeeds = AdjointSeeds(),
    beta_max: float = 1.25,
    policy: CVPolicy = DEFAULT_POLICY,
    backend: str = "metal",
) -> dict[str, object]:
    """Batched, strictly 3-stream isolated 4-physics Hadamard gradient engine.

    Matches ``compute_four_physics_gradients`` identically when ``surface_control=False``
    and ``batch_faces=None``. When subsampling Robin/Neumann faces with ``surface_control=True``
    and ``use_cv=True``, adds an exact zero-bias full-mesh analytic spline surface-quadrature CV.
    """
    t_total0 = time.perf_counter()

    l_src = scene.letter_for("source")
    l_rob = scene.letter_for("robin")
    l_neu = scene.letter_for("neumann")
    l_dir = scene.letter_for("dirichlet")

    v_src, f_src = meshes[l_src]
    v_rob, f_rob = meshes[l_rob]
    v_neu, f_neu = meshes[l_neu]
    v_dir, f_dir = meshes[l_dir]
    off_rob, off_neu, off_dir = solid_mesh.part_offsets

    def _subsample(letter: str, verts: np.ndarray, faces: np.ndarray):
        c_all, a_all, n_all, t1_all, t2_all = triangle_geometry(verts, faces)
        b_cnt = 0 if batch_faces is None else int(batch_faces.get(letter, 0))
        if b_cnt > 0 and rng is not None and len(faces) > b_cnt:
            f_idx, f_wts, is_sub = sample_stratified_faces(a_all, b_cnt, rng)
        else:
            f_idx = None
            f_wts = None
            is_sub = False
        return (c_all, a_all, n_all, t1_all, t2_all), f_idx, f_wts, is_sub

    geom_src, idx_src, wt_src, _ = _subsample(l_src, v_src, f_src)
    geom_rob, idx_rob, wt_rob, sub_rob = _subsample(l_rob, v_rob, f_rob)
    geom_neu, idx_neu, wt_neu, sub_neu = _subsample(l_neu, v_neu, f_neu)
    geom_dir, idx_dir, wt_dir, _ = _subsample(l_dir, v_dir, f_dir)

    h_rob_all = face_mean_curvature(cotangent_mean_curvature(v_rob, f_rob), f_rob)
    st_rob = build_surface_stencils(
        scene, solid_mesh, v_rob, f_rob, tri_offset=off_rob,
        face_idx=idx_rob, face_weights=wt_rob, h_obj_face=h_rob_all,
        delta_n_s=delta_n_s, delta_tan=delta_tan, backend=backend,
    )
    h_neu_all = face_mean_curvature(cotangent_mean_curvature(v_neu, f_neu), f_neu)
    st_neu = build_surface_stencils(
        scene, solid_mesh, v_neu, f_neu, tri_offset=off_neu,
        face_idx=idx_neu, face_weights=wt_neu, h_obj_face=h_neu_all,
        delta_n_s=delta_n_s, delta_tan=delta_tan, backend=backend,
    )

    f_idx_src = np.arange(len(f_src), dtype=np.int64) if idx_src is None else idx_src
    sub_faces_src = np.asarray(f_src, dtype=np.int64)[f_idx_src]
    c_src = geom_src[0][f_idx_src]
    a_src = geom_src[1][f_idx_src] if wt_src is None else wt_src
    n_src = geom_src[2][f_idx_src]

    v_dir_a = np.asarray(v_dir, dtype=np.float64)
    f_dir_all = np.asarray(f_dir, dtype=np.int64)
    f_idx_dir = np.arange(len(f_dir_all), dtype=np.int64) if idx_dir is None else idx_dir
    sub_faces_dir = f_dir_all[f_idx_dir]
    tri_wts_dir = (geom_dir[1][f_idx_dir] if wt_dir is None else wt_dir).copy()
    n_tri_dir = geom_dir[2][f_idx_dir]

    rule, probs = _triangle_quadrature_rule(quad_order_dir)
    n_q_tri = len(rule)
    tris_dir = v_dir_a[sub_faces_dir]
    pts_q = np.einsum("qk,tkd->tqd", rule, tris_dir).reshape(-1, 3)
    n_q = np.repeat(n_tri_dir, n_q_tri, axis=0)
    bary_q = np.tile(rule, (len(sub_faces_dir), 1))
    w_q = (tri_wts_dir[:, None] * probs[None, :]).ravel()
    tri_local_q = np.repeat(np.arange(len(sub_faces_dir), dtype=np.int64), n_q_tri)
    ign_q = np.repeat((f_idx_dir + int(off_dir)).astype(np.int32), n_q_tri)

    clear_n = _ray_box_clearance(pts_q, n_q, scene)
    ray_n = lbvh_ray_dist(
        solid_mesh, pts_q, n_q, limit=clear_n, ignore_tri=ign_q, backend=backend
    ).astype(np.float64)
    lim_n = np.minimum(ray_n, clear_n)
    ell_eff = np.minimum(float(ell_dir), 0.4 * lim_n)
    s_plus = pts_q + ell_eff[:, None] * n_q
    lo = np.asarray(scene.box_lo, dtype=np.float64)
    hi = np.asarray(scene.box_hi, dtype=np.float64)
    bad_p = (
        mesh_contains(solid_mesh, s_plus, backend=backend)
        | np.any(s_plus <= lo, axis=1)
        | np.any(s_plus >= hi, axis=1)
    )
    for _ in range(10):
        if not np.any(bad_p):
            break
        ell_eff[bad_p] *= 0.5
        s_plus[bad_p] = pts_q[bad_p] + ell_eff[bad_p, None] * n_q[bad_p]
        bad_p = (
            mesh_contains(solid_mesh, s_plus, backend=backend)
            | np.any(s_plus <= lo, axis=1)
            | np.any(s_plus >= hi, axis=1)
        )
    if np.any(bad_p):
        safe = np.array([scene.box_hi[0] - 0.01, scene.box_hi[1] - 0.01, scene.box_hi[2] - 0.01], dtype=np.float64)
        s_plus[bad_p] = safe
        w_q[bad_p] = 0.0

    h_q = None
    if policy.curvature_correction:
        h_v_dir = cotangent_mean_curvature(v_dir_a, f_dir_all)
        h_q = (h_v_dir[sub_faces_dir] @ rule.T).ravel()

    n_pts_src = len(c_src)
    n_rob = len(st_rob.centroids)
    n_neu = len(st_neu.centroids)
    n_dir = len(s_plus)

    q_src = np.arange(n_pts_src, dtype=np.uint32)
    q_rob_s = np.arange(n_rob, dtype=np.uint32) + np.uint32(100_000)
    q_rob_t1 = q_rob_s + np.uint32(n_rob)
    q_rob_t2 = q_rob_s + np.uint32(2 * n_rob)
    q_neu_s = np.arange(n_neu, dtype=np.uint32) + np.uint32(200_000)
    q_neu_t1 = q_neu_s + np.uint32(n_neu)
    q_neu_t2 = q_neu_s + np.uint32(2 * n_neu)
    q_dir = np.arange(n_dir, dtype=np.uint32) + np.uint32(300_000)

    prob_adj = ICMLProblem.adjoint_from_scene(scene, **_problem_options(None, policy))
    prob_pri = ICMLProblem.from_scene(scene, **_problem_options(None, policy))
    grid = np.asarray(e_box, dtype=np.float32).ravel()
    beta_dir = min(float(beta_max), 1.0)

    adj_pts_res = _eval_point_groups(
        prob_adj,
        [
            {"key": "src", "pts": c_src, "qids": q_src, "walks": walks_src, "beta_max": beta_max},
            {"key": "rob_s", "pts": st_rob.p_scalar, "qids": q_rob_s, "walks": walks_robin_scalar, "beta_max": beta_max},
            {"key": "neu_s", "pts": st_neu.p_scalar, "qids": q_neu_s, "walks": walks_neumann_scalar, "beta_max": beta_max},
            {"key": "dir", "pts": s_plus, "qids": q_dir, "walks": walks_dirichlet, "beta_max": beta_dir},
        ],
        solid_mesh=solid_mesh, src_mesh=src_mesh, robin_grid=grid,
        use_cv=use_cv and policy.adjoint, spline=sp_lam, fixed_beta=policy.fixed_beta,
        seed=seeds.adjoint[0], stream=seeds.adjoint[1], backend=backend,
    )
    adj_tan_res = _eval_stencil_groups(
        prob_adj,
        [
            {"key": "rob_t1", "pts": st_rob.stencil_t1, "wts": st_rob.weights_t1, "qids": q_rob_t1, "walks": walks_robin_tan, "beta_max": beta_max},
            {"key": "rob_t2", "pts": st_rob.stencil_t2, "wts": st_rob.weights_t2, "qids": q_rob_t2, "walks": walks_robin_tan, "beta_max": beta_max},
            {"key": "neu_t1", "pts": st_neu.stencil_t1, "wts": st_neu.weights_t1, "qids": q_neu_t1, "walks": walks_neumann_tan, "beta_max": beta_max},
            {"key": "neu_t2", "pts": st_neu.stencil_t2, "wts": st_neu.weights_t2, "qids": q_neu_t2, "walks": walks_neumann_tan, "beta_max": beta_max},
        ],
        solid_mesh=solid_mesh, src_mesh=src_mesh, robin_grid=grid,
        use_cv=use_cv and policy.adjoint, spline=sp_lam, fixed_beta=policy.fixed_beta,
        seed=seeds.adjoint[0], stream=seeds.adjoint[1], backend=backend,
    )
    pri_pts_res = _eval_point_groups(
        prob_pri,
        [
            {"key": "rob_s", "pts": st_rob.p_scalar, "qids": q_rob_s, "walks": walks_robin_scalar, "beta_max": beta_max},
            {"key": "neu_s", "pts": st_neu.p_scalar, "qids": q_neu_s, "walks": walks_neumann_scalar, "beta_max": beta_max},
            {"key": "dir", "pts": s_plus, "qids": q_dir, "walks": walks_dirichlet, "beta_max": beta_dir},
        ],
        solid_mesh=solid_mesh, src_mesh=src_mesh, robin_grid=None,
        use_cv=use_cv and policy.primal, spline=sp_u, fixed_beta=policy.fixed_beta,
        seed=seeds.primal[0], stream=seeds.primal[1], backend=backend,
    )
    pri_tan_res = _eval_stencil_groups(
        prob_pri,
        [
            {"key": "rob_t1", "pts": st_rob.stencil_t1, "wts": st_rob.weights_t1, "qids": q_rob_t1, "walks": walks_robin_tan, "beta_max": beta_max},
            {"key": "rob_t2", "pts": st_rob.stencil_t2, "wts": st_rob.weights_t2, "qids": q_rob_t2, "walks": walks_robin_tan, "beta_max": beta_max},
            {"key": "neu_t1", "pts": st_neu.stencil_t1, "wts": st_neu.weights_t1, "qids": q_neu_t1, "walks": walks_neumann_tan, "beta_max": beta_max},
            {"key": "neu_t2", "pts": st_neu.stencil_t2, "wts": st_neu.weights_t2, "qids": q_neu_t2, "walks": walks_neumann_tan, "beta_max": beta_max},
        ],
        solid_mesh=solid_mesh, src_mesh=src_mesh, robin_grid=None,
        use_cv=use_cv and policy.primal, spline=sp_u, fixed_beta=policy.fixed_beta,
        seed=seeds.primal[0], stream=seeds.primal[1], backend=backend,
    )

    lam_src = adj_pts_res["src"]["mean"]
    lam_src_se = adj_pts_res["src"]["stderr"]
    g_src, _ = _project_vn_omega_density(
        a_src, n_src, sub_faces_src, len(v_src),
        -float(scene.q_I) * lam_src, (float(scene.q_I) * lam_src_se) ** 2, None,
    )
    res_src = {
        "g_vert": g_src,
        "vr_walk": float(adj_pts_res["src"]["vr_walk"]),
        "elapsed_s": float(adj_pts_res["src"]["elapsed_s"]),
        "truncations": int(adj_pts_res["src"]["truncations"]),
        "bad_weights": int(adj_pts_res["src"]["bad_weights"]),
    }

    def _assemble_surf(
        prefix: str,
        bc_type: int,
        verts: np.ndarray,
        faces: np.ndarray,
        geom_all: tuple[np.ndarray, ...],
        h_obj_all: np.ndarray,
        st: SurfaceStencils,
        is_sub: bool,
    ) -> dict[str, object]:
        as_ = adj_pts_res[f"{prefix}_s"]
        at1 = adj_tan_res[f"{prefix}_t1"]
        at2 = adj_tan_res[f"{prefix}_t2"]
        ps_ = pri_pts_res[f"{prefix}_s"]
        pt1 = pri_tan_res[f"{prefix}_t1"]
        pt2 = pri_tan_res[f"{prefix}_t2"]

        if bc_type == I3_BC_ROBIN:
            mu = float(scene.h_C)
            sc_s = 1.0 / (1.0 + st.delta_n_s * mu)
            lam_v = as_["mean"] * sc_s
            lam_se = as_["stderr"] * sc_s
            u_v = (ps_["mean"] + st.delta_n_s * mu * float(scene.u_C)) * sc_s
            u_se = ps_["stderr"] * sc_s
            sc_t = (1.0 + 0.5 * st.h_obj_face * st.delta_n_t) / (1.0 + st.delta_n_t * mu)
        else:
            lam_v, lam_se = as_["mean"], as_["stderr"]
            u_v = ps_["mean"] + st.delta_n_s * float(scene.g_N)
            u_se = ps_["stderr"]
            sc_t = 1.0 + 0.5 * st.h_obj_face * st.delta_n_t

        a_gt1, a_gt1_se = at1["mean"] * sc_t, at1["stderr"] * np.abs(sc_t)
        a_gt2, a_gt2_se = at2["mean"] * sc_t, at2["stderr"] * np.abs(sc_t)
        p_gt1, p_gt1_se = pt1["mean"] * sc_t, pt1["stderr"] * np.abs(sc_t)
        p_gt2, p_gt2_se = pt2["mean"] * sc_t, pt2["stderr"] * np.abs(sc_t)

        h_omega = -st.h_obj_face
        sig = float(scene.sigma)
        if bc_type == I3_BC_ROBIN:
            h_c, u_c = float(scene.h_C), float(scene.u_C)
            c_hc = (h_omega - h_c) * h_c
            rhs_nc = c_hc * u_c + (-sig - c_hc) * u_v
            rhs_nc_se = np.abs(-sig - c_hc) * u_se
        else:
            rhs_nc = h_omega * float(scene.g_N) - sig * u_v
            rhs_nc_se = sig * u_se

        nc = lam_v * rhs_nc
        nc_var = _indep_product_var(lam_v, lam_se, rhs_nc, rhs_nc_se)
        tan = -(a_gt1 * p_gt1 + a_gt2 * p_gt2)
        tan_var = (
            _indep_product_var(a_gt1, a_gt1_se, p_gt1, p_gt1_se)
            + _indep_product_var(a_gt2, a_gt2_se, p_gt2, p_gt2_se)
        )
        density = nc + tan

        f_all = np.asarray(faces, dtype=np.int64)
        sub_f = f_all[st.face_idx]
        if is_sub and surface_control and use_cv and sp_u is not None and sp_lam is not None:
            c_all, a_all, n_all, t1_all, t2_all = geom_all
            proxy_all = _spline_surface_proxy_robin_or_neumann(
                scene, bc_type, c_all, t1_all, t2_all, h_obj_all, sp_u, sp_lam, backend=backend
            )
            g_det = np.zeros((len(verts), 3), dtype=np.float64)
            c_det = -(a_all * proxy_all / 3.0)[:, None] * n_all
            np.add.at(g_det, f_all[:, 0], c_det)
            np.add.at(g_det, f_all[:, 1], c_det)
            np.add.at(g_det, f_all[:, 2], c_det)

            resid_den = density - proxy_all[st.face_idx]
            g_res, _ = _project_vn_omega_density(
                st.areas, st.n_obj, sub_f, len(verts), resid_den, nc_var + tan_var, None
            )
            g_vert = g_det + g_res
        else:
            g_vert, _ = _project_vn_omega_density(
                st.areas, st.n_obj, sub_f, len(verts), density, nc_var + tan_var, None
            )

        return {
            "g_vert": g_vert,
            "adj_vr": {"s": float(as_["vr_walk"]), "t1": float(at1["vr_walk"]), "t2": float(at2["vr_walk"])},
            "pri_vr": {"s": float(ps_["vr_walk"]), "t1": float(pt1["vr_walk"]), "t2": float(pt2["vr_walk"])},
            "elapsed_s": float(
                as_["elapsed_s"] + at1["elapsed_s"] + at2["elapsed_s"]
                + ps_["elapsed_s"] + pt1["elapsed_s"] + pt2["elapsed_s"]
            ),
            "truncations": int(
                as_["truncations"] + at1["truncations"] + at2["truncations"]
                + ps_["truncations"] + pt1["truncations"] + pt2["truncations"]
            ),
            "bad_weights": int(
                as_["bad_weights"] + at1["bad_weights"] + at2["bad_weights"]
                + ps_["bad_weights"] + pt1["bad_weights"] + pt2["bad_weights"]
            ),
        }

    res_rob = _assemble_surf("rob", I3_BC_ROBIN, v_rob, f_rob, geom_rob, h_rob_all, st_rob, sub_rob)
    res_neu = _assemble_surf("neu", I3_BC_NEUMANN, v_neu, f_neu, geom_neu, h_neu_all, st_neu, sub_neu)

    dn_lam = adj_pts_res["dir"]["mean"] / ell_eff
    dn_u = (pri_pts_res["dir"]["mean"] - float(scene.g_D)) / ell_eff
    curv_guarded = 0
    if policy.curvature_correction:
        assert h_q is not None
        dn_u, _, g_u = apply_dirichlet_curvature_correction(
            dn_u, ell_eff, h_q, sigma=scene.sigma, trace_val=scene.g_D, max_guard=policy.curvature_guard
        )
        dn_lam, _, g_l = apply_dirichlet_curvature_correction(
            dn_lam, ell_eff, h_q, sigma=scene.sigma, trace_val=0.0, max_guard=policy.curvature_guard
        )
        curv_guarded = max(g_u, g_l)

    density_dir = dn_u * dn_lam
    g_dir = np.zeros((len(v_dir_a), 3), dtype=np.float64)
    contrib_dir = -(w_q * density_dir)[:, None, None] * bary_q[:, :, None] * n_q[:, None, :]
    np.add.at(g_dir, sub_faces_dir[tri_local_q].ravel(), contrib_dir.reshape(-1, 3))
    invalid_dir = int(np.count_nonzero(bad_p))
    res_dir = {
        "g_vert": g_dir,
        "vr_u": float(pri_pts_res["dir"]["vr_walk"]),
        "vr_lam": float(adj_pts_res["dir"]["vr_walk"]),
        "curvature_guarded": int(curv_guarded),
        "invalid_samples": invalid_dir,
        "elapsed_s": float(adj_pts_res["dir"]["elapsed_s"] + pri_pts_res["dir"]["elapsed_s"]),
        "truncations": int(adj_pts_res["dir"]["truncations"] + pri_pts_res["dir"]["truncations"]),
        "bad_weights": int(adj_pts_res["dir"]["bad_weights"] + pri_pts_res["dir"]["bad_weights"]),
    }

    res_by_letter = {l_src: res_src, l_rob: res_rob, l_neu: res_neu, l_dir: res_dir}
    total_trunc = int(
        res_src["truncations"] + res_rob["truncations"] + res_neu["truncations"] + res_dir["truncations"]
    )
    if total_trunc > 0 or invalid_dir > 0:
        warnings.warn(
            f"compute_four_physics_gradients_batched encountered truncations={total_trunc}, "
            f"invalid_dirichlet_samples={invalid_dir}",
            RuntimeWarning,
            stacklevel=2,
        )
    return {
        "I": res_by_letter["I"],
        "C": res_by_letter["C"],
        "M": res_by_letter["M"],
        "L": res_by_letter["L"],
        "grads": {letter: res_by_letter[letter]["g_vert"] for letter in LETTER_NAMES},
        "elapsed_s": float(time.perf_counter() - t_total0),
        "truncations": total_trunc,
        "bad_weights": int(res_src["bad_weights"] + res_rob["bad_weights"] + res_neu["bad_weights"] + res_dir["bad_weights"]),
        "invalid_samples": invalid_dir,
    }
