"""Track 1 (Tight Anisotropic Box Moving Dirichlet Spot Cow): DiffWoS vs. DR.Walk.

Setting:
  - Tight anisotropic sensor box: [-0.325, 0.325] x [-0.195, 0.195] x [-0.320, 0.320]
  - PDE: -div(k grad u) + sigma u = 0 with k = 1, sigma = 4, outer Robin h = 4, u_R = 0,
    moving interior Dirichlet Spot Cow g_D = 1 (6 x 24 x 24 = 3,456 cells).

Methods:
  1. DiffWoS (Miller et al., 2024): Faithful anisotropic-box Metal DiffWoS
  2. DR.Walk w/o prior: Unbiased 3-stream continuous adjoint + zero-extra-walk curvature correction
  3. DR.Walk + FVM prior: Coarse aspect-matched cut-cell FVM operator lifted via 3D cubic B-spline
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np

from .dirichlet_fvm_prior import DirichletFVMOperator
from .metal import (
    AnisoDirichletProblem,
    DirichletLBVH,
    cross_fit_dirichlet_cv,
    sd_box_primal_cv,
    sd_box_primal_walks,
    sd_diffwos_splat,
    sd_lbvh_offset,
    sd_spline_eval,
    sd_surface_nd_cv,
    sd_surface_nd_walks,
)

TRACK1_BOX_HALF: tuple[float, float, float] = (0.325, 0.195, 0.320)
TRACK1_SAFE_HALF: tuple[float, float, float] = (0.312, 0.183, 0.308)


def apply_dirichlet_curvature_correction(
    dn: np.ndarray,
    ell: np.ndarray | float,
    mean_curvature_obj: np.ndarray,
    *,
    sigma: float,
    trace_val: float = 0.0,
    max_guard: float = 0.25,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Zero-extra-walk O(ell^2) PDE curvature correction for Dirichlet normal derivatives."""
    dn_arr = np.asarray(dn, dtype=np.float64)
    ell_arr = np.broadcast_to(np.asarray(ell, dtype=np.float64), dn_arr.shape)
    h_arr = np.broadcast_to(np.asarray(mean_curvature_obj, dtype=np.float64), dn_arr.shape)
    half_h_ell = 0.5 * ell_arr * h_arr
    safe = np.isfinite(half_h_ell) & (np.abs(half_h_ell) <= float(max_guard))
    denom = 1.0 - np.where(safe, half_h_ell, 0.0)
    shift = 0.5 * float(sigma) * float(trace_val) * np.where(safe, ell_arr, 0.0)
    return (dn_arr - shift) / denom, 1.0 / denom, int(np.count_nonzero(~safe))


def cotangent_mean_curvature(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Discrete vertex outward additive mean curvature H_obj = kappa_1 + kappa_2."""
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
    l01, l12, l20 = np.maximum(np.sqrt(d01), 1e-30), np.maximum(np.sqrt(d12), 1e-30), np.maximum(np.sqrt(d20), 1e-30)
    ang0 = np.arccos(np.clip(np.einsum("ij,ij->i", e01, e02) / (l01 * l20), -1.0, 1.0))
    ang1 = np.arccos(np.clip(np.einsum("ij,ij->i", e12, e10) / (l12 * l01), -1.0, 1.0))
    ang2 = np.arccos(np.clip(np.einsum("ij,ij->i", e20, e21) / (l20 * l12), -1.0, 1.0))

    v_norm = np.zeros((n_verts, 3), dtype=np.float64)
    np.add.at(v_norm, i0, ang0[:, None] * tri_n)
    np.add.at(v_norm, i1, ang1[:, None] * tri_n)
    np.add.at(v_norm, i2, ang2[:, None] * tri_n)
    v_norm /= np.maximum(np.linalg.norm(v_norm, axis=1, keepdims=True), 1e-30)

    a0 = 0.125 * (d01 * cot2 + d20 * cot1)
    a1 = 0.125 * (d12 * cot0 + d01 * cot2)
    a2 = 0.125 * (d20 * cot1 + d12 * cot0)
    obt0, obt1, obt2 = cot0 < 0.0, cot1 < 0.0, cot2 < 0.0
    obt = obt0 | obt1 | obt2
    a0 = np.where(obt, np.where(obt0, 0.5 * tri_area, 0.25 * tri_area), a0)
    a1 = np.where(obt, np.where(obt1, 0.5 * tri_area, 0.25 * tri_area), a1)
    a2 = np.where(obt, np.where(obt2, 0.5 * tri_area, 0.25 * tri_area), a2)
    dual_area = np.zeros(n_verts, dtype=np.float64)
    np.add.at(dual_area, i0, a0)
    np.add.at(dual_area, i1, a1)
    np.add.at(dual_area, i2, a2)

    hn = np.zeros((n_verts, 3), dtype=np.float64)
    np.add.at(hn, i0, 0.5 * (cot2[:, None] * (v0 - v1) + cot1[:, None] * (v0 - v2)))
    np.add.at(hn, i1, 0.5 * (cot0[:, None] * (v1 - v2) + cot2[:, None] * (v1 - v0)))
    np.add.at(hn, i2, 0.5 * (cot1[:, None] * (v2 - v0) + cot0[:, None] * (v2 - v1)))
    return np.einsum("ij,ij->i", hn, v_norm) / np.maximum(dual_area, 1e-30)


def dirichlet_problem(*, ell: float = 0.002, epsilon: float = 2e-6, resolution: int = 24) -> AnisoDirichletProblem:
    """Locked Track 1 tight-anisotropic-box physics: k=1, sigma=4, h=4, M=24, g_D=1."""
    return AnisoDirichletProblem(
        box_half=TRACK1_BOX_HALF,
        k=1.0,
        sigma=4.0,
        h=4.0,
        epsilon=epsilon,
        flat_radius=0.04,
        ell=ell,
        inner_value=1.0,
        resolution=resolution,
        max_steps=4096,
    )


def load_track1_target(
    cache_path: Path,
    gt_verts: np.ndarray,
    gt_faces: np.ndarray,
    *,
    walks_per_cell: int = 32_768,
    seed: int = 768_754_362,
    backend: str = "metal",
) -> np.ndarray:
    """Load or generate high-walk reference observations on the 6x24x24 tight Robin box."""
    if cache_path.exists():
        with np.load(cache_path) as d:
            return np.asarray(d["faces"], dtype=np.float32)
    prob = dirichlet_problem()
    mesh = DirichletLBVH.build(gt_verts, gt_faces)
    op = DirichletFVMOperator(prob, gt_verts, gt_faces, grid_shape=(36, 22, 36), backend=backend)
    sp_u, _, _ = op.solve_primal(rtol=1e-7)
    n_cv = max(2048, walks_per_cell // 8)
    fa, fb = sd_box_primal_cv(prob, mesh, n_cv, sp_u, seed=seed, stream=1, backend=backend)
    if fa.failures or fb.failures:
        raise RuntimeError(f"Track 1 target CV had failures: {fa.failures + fb.failures}")
    cf = cross_fit_dirichlet_cv(fa, fb, beta_max=1.25)
    raw = sd_box_primal_walks(prob, mesh, 2048, seed=seed + 77, stream=2, backend=backend)
    se_comb = np.sqrt(cf["var_mean"] + raw.var_y / raw.walks)
    z_pool = float(np.sum((cf["estimate"] - raw.mean_y) / np.maximum(se_comb, 1e-12)) / np.sqrt(len(se_comb)))
    if abs(z_pool) > 3.0:
        raise RuntimeError(f"Track 1 target CV failed zero-bias check vs raw: z_pool={z_pool:.2f}")
    faces = cf["estimate"].reshape(6, prob.resolution, prob.resolution).astype(np.float32)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache_path, faces=faces, se=cf["stderr"].reshape(faces.shape),
        walks_cv=n_cv, vr_walk=cf["vr_walk"], z_pool_vs_raw=z_pool, seed=seed,
    )
    return faces


def eval_track1_blind_pde_mse(
    vertices: np.ndarray,
    faces: np.ndarray,
    u_ref_faces: np.ndarray,
    *,
    walks_per_cell: int = 32_768,
    seed: int = 991_001,
    backend: str = "metal",
) -> dict[str, float]:
    """100% raw (zero-prior) independent blind area-weighted PDE MSE evaluator on tight Robin box."""
    prob = dirichlet_problem()
    mesh = DirichletLBVH.build(vertices, faces)
    stats = sd_box_primal_walks(prob, mesh, walks_per_cell, seed=seed, stream=9, backend=backend)
    if stats.failures:
        raise RuntimeError(f"Track 1 blind eval had {stats.failures} failed walks")
    w = prob.cell_weights
    ref = np.asarray(u_ref_faces, dtype=np.float64).ravel()
    diff = stats.mean_y - ref
    var_m = stats.var_y / float(stats.walks)
    mse_raw = float(np.sum(w * (diff * diff)))
    mse_unbiased = float(np.sum(w * (diff * diff - var_m)))
    mc_se_mse = float(np.sqrt(np.sum((w * 2.0 * diff) ** 2 * var_m)))
    return {
        "blind_pde_mse": max(0.0, mse_unbiased),
        "blind_pde_mse_raw": mse_raw,
        "blind_loss_J": max(0.0, 0.5 * mse_unbiased),
        "blind_mse_se": mc_se_mse,
        "walks_per_cell": int(walks_per_cell),
    }


@dataclass(frozen=True)
class Track1GradResult:
    grad_vertices: np.ndarray
    loss_est: float
    elapsed_s: float
    timings_ms: dict[str, float]
    extra: dict[str, object]


def _sample_surface_quadrature(
    prob: AnisoDirichletProblem,
    mesh: DirichletLBVH,
    vertices: np.ndarray,
    faces: np.ndarray,
    Q_surface: int,
    seed_seq: np.random.SeedSequence,
    *,
    backend: str = "metal",
) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed_seq)
    va, vb, vc = vertices[faces[:, 0]], vertices[faces[:, 1]], vertices[faces[:, 2]]
    cr = np.cross(vb - va, vc - va)
    len_cr = np.linalg.norm(cr, axis=1)
    areas = 0.5 * len_cr
    normals = cr / np.maximum(len_cr[:, None], 1e-30)
    total_area = float(np.sum(areas))
    cdf = np.cumsum(areas) / total_area
    cdf[-1] = 1.0
    u0 = float(rng.random())
    u = (u0 + np.arange(Q_surface, dtype=np.float64)) / float(Q_surface)
    tids = np.clip(np.searchsorted(cdf, u, side="right"), 0, len(faces) - 1).astype(np.int32)

    r1 = np.sqrt(rng.random(Q_surface))
    r2 = rng.random(Q_surface)
    b0, b1, b2 = 1.0 - r1, r1 * (1.0 - r2), r1 * r2
    bary = np.column_stack([b0, b1, b2])
    pts = b0[:, None] * va[tids] + b1[:, None] * vb[tids] + b2[:, None] * vc[tids]
    nrm_q = normals[tids]
    off_pts, ell_eff = sd_lbvh_offset(prob, mesh, pts, nrm_q, tids, prob.ell, backend=backend)
    wts = np.full(Q_surface, total_area / float(Q_surface), dtype=np.float64)
    return {
        "triangle_ids": tids,
        "barycentric": bary,
        "points": off_pts,
        "ell_eff": ell_eff,
        "normals": nrm_q,
        "weights": wts,
        "face_centers": (va + vb + vc) / 3.0,
        "face_normals": normals,
        "face_areas": areas,
    }


def estimate_diffwos(
    vertices: np.ndarray,
    faces: np.ndarray,
    u_ref_faces: np.ndarray,
    *,
    N_wos: int = 512,
    ell: float = 0.002,
    seed: int = 0,
    backend: str = "metal",
) -> Track1GradResult:
    """Faithful anisotropic-box Metal DiffWoS (Miller et al., 2024)."""
    t0 = perf_counter()
    prob = dirichlet_problem(ell=ell)
    v_arr = np.asarray(vertices, dtype=np.float64)
    f_arr = np.asarray(faces, dtype=np.int32)
    mesh = DirichletLBVH.build(v_arr, f_arr)
    grad, counts, dt_kern = sd_diffwos_splat(prob, mesh, u_ref_faces, N_wos, seed=seed, stream=1, backend=backend)
    mean_u = counts.astype(np.float64) / float(N_wos)
    var_u = mean_u * (1.0 - mean_u) / max(1, N_wos - 1)
    ref = np.asarray(u_ref_faces, dtype=np.float64).ravel()
    diff = mean_u - ref
    loss_est = float(0.5 * np.sum(prob.cell_weights * (diff * diff - var_u)))
    elapsed = perf_counter() - t0
    return Track1GradResult(
        grad_vertices=grad,
        loss_est=loss_est,
        elapsed_s=elapsed,
        timings_ms={"total_ms": 1e3 * elapsed, "kernel_ms": 1e3 * dt_kern},
        extra={"N_wos": int(N_wos), "ell": float(ell)},
    )


def estimate_drwalk_dirichlet(
    vertices: np.ndarray,
    faces: np.ndarray,
    u_ref_faces: np.ndarray,
    *,
    walks_box: int = 512,
    walks_pri: int = 384,
    walks_adj: int = 512,
    Q_surface: int = 1024,
    use_fvm_prior: bool = False,
    fvm_grid_shape: tuple[int, int, int] = (36, 22, 36),
    curvature_correction: bool = True,
    surface_control: bool = True,
    ell: float = 0.002,
    seed: int = 0,
    warm_state: dict[str, np.ndarray] | None = None,
    backend: str = "metal",
) -> Track1GradResult:
    """DR.Walk 3-stream continuous adjoint for tight-box moving Dirichlet + curvature fix."""
    t0 = perf_counter()
    prob = dirichlet_problem(ell=ell)
    v_arr = np.asarray(vertices, dtype=np.float64)
    f_arr = np.asarray(faces, dtype=np.int32)
    mesh = DirichletLBVH.build(v_arr, f_arr)

    ss = np.random.SeedSequence(seed).spawn(4)
    s_box, s_adj, s_pri = [int(c.generate_state(1, dtype=np.uint64)[0]) for c in ss[:3]]

    tq0 = perf_counter()
    q = _sample_surface_quadrature(prob, mesh, v_arr, f_arr, Q_surface, ss[3], backend=backend)
    timings: dict[str, float] = {"quad_ms": 1e3 * (perf_counter() - tq0)}

    fvm_op = None
    sp_u = sp_lam = None
    vr_info: dict[str, float] = {}
    if use_fvm_prior:
        tf0 = perf_counter()
        fvm_op = DirichletFVMOperator(prob, v_arr, f_arr, grid_shape=fvm_grid_shape, backend=backend)
        x0_p = None if warm_state is None else warm_state.get("x0_p")
        if x0_p is not None and x0_p.shape != (fvm_op.mat.shape[0],):
            x0_p = None
        sp_u, sol_p, _ = fvm_op.solve_primal(x0=x0_p, rtol=1e-6)
        if warm_state is not None:
            warm_state["x0_p"] = sol_p
        timings["fvm_pri_ms"] = 1e3 * (perf_counter() - tf0)

    tb0 = perf_counter()
    if use_fvm_prior and sp_u is not None:
        fa, fb = sd_box_primal_cv(prob, mesh, walks_box, sp_u, seed=s_box, stream=1, backend=backend)
        if fa.failures or fb.failures:
            raise RuntimeError(f"Track 1 box CV failures: {fa.failures + fb.failures}")
        cf_b = cross_fit_dirichlet_cv(fa, fb, beta_max=1.25)
        mean_box, var_box_m = cf_b["estimate"], cf_b["var_mean"]
        vr_info["box"] = float(cf_b["vr_walk"])
    else:
        st_b = sd_box_primal_walks(prob, mesh, walks_box, seed=s_box, stream=1, backend=backend)
        if st_b.failures:
            raise RuntimeError(f"Track 1 box failures: {st_b.failures}")
        mean_box = st_b.mean_y
        var_box_m = st_b.var_y / float(st_b.walks)
        vr_info["box"] = 1.0

    ref_flat = np.asarray(u_ref_faces, dtype=np.float64).ravel()
    diff = mean_box - ref_flat
    loss_est = float(0.5 * np.sum(prob.cell_weights * (diff * diff - var_box_m)))
    e_box = (diff / prob.total_box_area).reshape(u_ref_faces.shape).astype(np.float32)
    timings["box_ms"] = 1e3 * (perf_counter() - tb0)

    if use_fvm_prior and fvm_op is not None:
        tf1 = perf_counter()
        x0_a = None if warm_state is None else warm_state.get("x0_a")
        if x0_a is not None and x0_a.shape != (fvm_op.mat.shape[0],):
            x0_a = None
        sp_lam, sol_a, _ = fvm_op.solve_adjoint(e_box, x0=x0_a, rtol=1e-6)
        if warm_state is not None:
            warm_state["x0_a"] = sol_a
        timings["fvm_adj_ms"] = 1e3 * (perf_counter() - tf1)

    qids = np.arange(len(q["points"]), dtype=np.uint32)
    valid = q["ell_eff"] > 1e-8
    inv_ell = np.where(valid, 1.0 / np.maximum(q["ell_eff"], 1e-8), 0.0)

    ta0 = perf_counter()
    if use_fvm_prior and sp_lam is not None:
        aa, ab = sd_surface_nd_cv(
            prob, mesh, q["points"], walks_adj, sp_lam,
            mode="adjoint", e_box_grid=e_box, query_ids=qids, seed=s_adj, stream=2, backend=backend,
        )
        cf_a = cross_fit_dirichlet_cv(aa, ab, beta_max=1.25)
        dn_lam = cf_a["estimate"] * inv_ell
        vr_info["adj_nd"] = float(cf_a["vr_walk"])
    else:
        sa = sd_surface_nd_walks(
            prob, mesh, q["points"], walks_adj,
            mode="adjoint", e_box_grid=e_box, query_ids=qids, seed=s_adj, stream=2, backend=backend,
        )
        dn_lam = sa.mean_y * inv_ell
        vr_info["adj_nd"] = 1.0
    timings["adj_walk_ms"] = 1e3 * (perf_counter() - ta0)

    tp0 = perf_counter()
    if use_fvm_prior and sp_u is not None:
        pa, pb = sd_surface_nd_cv(
            prob, mesh, q["points"], walks_pri, sp_u,
            mode="primal", query_ids=qids, seed=s_pri, stream=3, backend=backend,
        )
        cf_p = cross_fit_dirichlet_cv(pa, pb, beta_max=1.25)
        dn_u = (cf_p["estimate"] - float(prob.inner_value)) * inv_ell
        vr_info["pri_nd"] = float(cf_p["vr_walk"])
    else:
        sp_w = sd_surface_nd_walks(
            prob, mesh, q["points"], walks_pri,
            mode="primal", query_ids=qids, seed=s_pri, stream=3, backend=backend,
        )
        dn_u = (sp_w.mean_y - float(prob.inner_value)) * inv_ell
        vr_info["pri_nd"] = 1.0
    timings["pri_walk_ms"] = 1e3 * (perf_counter() - tp0)

    curv_guarded = 0
    if curvature_correction:
        h_v = cotangent_mean_curvature(v_arr, f_arr)
        h_q = np.einsum("qk,qk->q", q["barycentric"], h_v[f_arr[q["triangle_ids"]]])
        dn_u, _, g_u = apply_dirichlet_curvature_correction(
            dn_u, q["ell_eff"], h_q, sigma=prob.sigma / prob.k, trace_val=float(prob.inner_value), max_guard=0.25,
        )
        dn_lam, _, g_l = apply_dirichlet_curvature_correction(
            dn_lam, q["ell_eff"], h_q, sigma=prob.sigma / prob.k, trace_val=0.0, max_guard=0.25,
        )
        curv_guarded = max(g_u, g_l)

    tasm = perf_counter()
    density = -float(prob.k) * dn_u * dn_lam
    gradient = np.zeros_like(v_arr)
    if use_fvm_prior and surface_control and sp_u is not None and sp_lam is not None:
        u_sp = sd_spline_eval(sp_u, q["face_centers"], backend=backend)[:, 0, 1:4].astype(np.float64)
        l_sp = sd_spline_eval(sp_lam, q["face_centers"], backend=backend)[:, 0, 1:4].astype(np.float64)
        n_f = q["face_normals"]
        proxy = -float(prob.k) * np.einsum("ij,ij->i", u_sp, n_f) * np.einsum("ij,ij->i", l_sp, n_f)
        density = density - proxy[q["triangle_ids"]]
        det_c = (proxy * q["face_areas"] / 3.0)[:, None] * n_f
        np.add.at(gradient, f_arr[:, 0], det_c)
        np.add.at(gradient, f_arr[:, 1], det_c)
        np.add.at(gradient, f_arr[:, 2], det_c)

    contrib = (density * q["weights"])[:, None, None] * q["barycentric"][:, :, None] * q["normals"][:, None, :]
    np.add.at(gradient, f_arr[q["triangle_ids"]].ravel(), contrib.reshape(-1, 3))
    timings["asm_ms"] = 1e3 * (perf_counter() - tasm)
    elapsed = perf_counter() - t0
    timings["total_ms"] = 1e3 * elapsed
    return Track1GradResult(
        grad_vertices=gradient,
        loss_est=loss_est,
        elapsed_s=elapsed,
        timings_ms=timings,
        extra={
            "vr": vr_info,
            "use_fvm_prior": bool(use_fvm_prior),
            "curvature_correction": bool(curvature_correction),
            "curvature_guarded": int(curv_guarded),
            "Q_surface": int(Q_surface),
        },
    )
