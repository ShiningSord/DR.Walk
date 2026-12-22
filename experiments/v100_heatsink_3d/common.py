"""Shared utilities for 3D Moving-Robin DR.Walk V100 15-fin & 15x15-pin optimization and audit.

Provides:
  1. Unbiased 2-half walk-split cross-fit control-variate estimator (``eval_cv_crossfit``).
  2. Exact 4-way bilateral (x, y) symmetry operators for obs24, FinParams, and PinParams.
  3. Zero-duplicate-mesh 3-stream-isolated Mode B Moving-Robin shape gradient evaluators.
  4. COMSOL 6.2 P2-FEM log parser with exact tau=2.0 K active-chiplet LSE aggregation.
"""

from __future__ import annotations

from dataclasses import dataclass
import time

import numpy as np

from .fem_oracle import HeatsinkSpec
from .heatsink_adjoint import BottomObsGrid
from .metal import (
    BSpline3D,
    HeatsinkProblem,
    TopSurfaceLBVH,
    eval_cv_points,
    pack_macros,
)
from .parametric_fins import (
    FinDesignConfig,
    FinParams,
    assemble_general_mesh_shape_grad,
    build_fin_lbvh,
    build_fin_surface_probes,
    build_homogenized_fin_spline,
    compute_fin_geometry,
    pullback_vertex_grad_to_params,
)
from .parametric_pins import (
    PinDesignConfig,
    PinParams,
    build_homogenized_pin_spline,
    build_pin_lbvh,
    build_pin_surface_probes,
    compute_pin_geometry,
    pullback_pin_vertex_grad,
)
from .v100_floorplan import active_region_mask


# ---------------------------------------------------------------------------
# 1. Strictly Unbiased 2-Half Walk-Split Cross-Fit Control-Variate Estimator
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CrossFitCVResult:
    mean: np.ndarray
    stderr: np.ndarray
    var_reduction: float
    beta_mean: float
    mean_steps: float
    truncations: int
    bad_weights: int
    elapsed_s: float


def eval_cv_crossfit(
    problem: HeatsinkProblem,
    mesh: TopSurfaceLBVH,
    points: np.ndarray,
    walks: int,
    *,
    spline: BSpline3D,
    macros: np.ndarray | None = None,
    bot_grid: np.ndarray | None = None,
    seed: int = 0,
    stream: int = 0,
    walk_offset: int = 0,
    beta_clip: tuple[float, float] = (0.0, 2.0),
    backend: str = "metal",
) -> CrossFitCVResult:
    """Strictly unbiased 2-half cross-fit CV estimator: beta_A scores Half B and beta_B scores Half A.

    Because E[C] = 0 and beta_A is strictly independent of Half B (disjoint walk indices in Philox),
    E[Y_B - beta_A * C_B] = E[Y_B] - E[beta_A] * E[C_B] = E[Y] with zero bias.
    """
    w_tot = int(walks)
    if w_tot < 4:
        r = eval_cv_points(
            problem, mesh, points, w_tot, spline=spline,
            macros=macros, bot_grid=bot_grid, seed=seed, stream=stream,
            walk_offset=walk_offset, backend=backend,
        )
        return CrossFitCVResult(
            mean=r.mean_cv, stderr=r.stderr_cv, var_reduction=float(r.var_reduction),
            beta_mean=1.0, mean_steps=r.mean_steps, truncations=r.truncations,
            bad_weights=r.bad_weights, elapsed_s=r.elapsed_s,
        )

    w_a = w_tot // 2
    w_b = w_tot - w_a
    t0 = time.perf_counter()
    r_a = eval_cv_points(
        problem, mesh, points, w_a, spline=spline,
        macros=macros, bot_grid=bot_grid, seed=seed, stream=stream,
        walk_offset=walk_offset, backend=backend,
    )
    r_b = eval_cv_points(
        problem, mesh, points, w_b, spline=spline,
        macros=macros, bot_grid=bot_grid, seed=seed, stream=stream,
        walk_offset=walk_offset + w_a, backend=backend,
    )
    dt = time.perf_counter() - t0
    bad = int(r_a.bad_weights) + int(r_b.bad_weights)
    if bad > 0:
        raise RuntimeError(f"eval_cv_crossfit encountered {bad} bad weights (stream={stream})")

    lo, hi = float(beta_clip[0]), float(beta_clip[1])
    b_a = float(np.clip(np.sum(r_a.cov_yc) / max(float(np.sum(r_a.var_c)), 1e-30), lo, hi))
    b_b = float(np.clip(np.sum(r_b.cov_yc) / max(float(np.sum(r_b.var_c)), 1e-30), lo, hi))

    est_a = r_a.mean_y - b_b * r_a.mean_c
    est_b = r_b.mean_y - b_a * r_b.mean_c
    mean_cf = (w_a * est_a + w_b * est_b) / w_tot

    var_a = np.maximum(0.0, r_a.var_y + (b_b * b_b) * r_a.var_c - 2.0 * b_b * r_a.cov_yc)
    var_b = np.maximum(0.0, r_b.var_y + (b_a * b_a) * r_b.var_c - 2.0 * b_a * r_b.cov_yc)
    var_mean = ((w_a / w_tot) ** 2) * (var_a / w_a) + ((w_b / w_tot) ** 2) * (var_b / w_b)
    stderr_cf = np.sqrt(np.maximum(0.0, var_mean))

    var_y_mean = ((w_a / w_tot) ** 2) * (r_a.var_y / w_a) + ((w_b / w_tot) ** 2) * (r_b.var_y / w_b)
    vr = float(np.mean(var_y_mean)) / max(float(np.mean(var_mean)), 1e-30)

    mean_steps = (w_a * r_a.mean_steps + w_b * r_b.mean_steps) / w_tot
    return CrossFitCVResult(
        mean=mean_cf,
        stderr=stderr_cf,
        var_reduction=vr,
        beta_mean=0.5 * (b_a + b_b),
        mean_steps=mean_steps,
        truncations=int(r_a.truncations) + int(r_b.truncations),
        bad_weights=bad,
        elapsed_s=dt,
    )


# ---------------------------------------------------------------------------
# 2. Exact 4-Way Bilateral (x, y) Symmetry Operators
# ---------------------------------------------------------------------------


def build_obs_symmetry_maps(obs: BottomObsGrid) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return index permutations (m_x, m_y, m_xy) mapping each active obs cell to its 3 mirrors."""
    rx, ry = obs.res_x, obs.res_y
    idx_map = {(int(i), int(j)): k for k, (i, j) in enumerate(obs.active_ij)}
    m_x = np.array([idx_map[(rx - 1 - int(i), int(j))] for i, j in obs.active_ij], dtype=np.int64)
    m_y = np.array([idx_map[(int(i), ry - 1 - int(j))] for i, j in obs.active_ij], dtype=np.int64)
    m_xy = np.array([idx_map[(rx - 1 - int(i), ry - 1 - int(j))] for i, j in obs.active_ij], dtype=np.int64)
    return m_x, m_y, m_xy


def build_obs_quadrant_map(obs: BottomObsGrid) -> tuple[np.ndarray, np.ndarray]:
    """Return (q_indices, unfold_idx) for canonical 1st-quadrant active cells (i < rx//2, j < ry//2)."""
    rx, ry = obs.res_x, obs.res_y
    assert rx % 2 == 0 and ry % 2 == 0
    q_mask = (obs.active_ij[:, 0] < rx // 2) & (obs.active_ij[:, 1] < ry // 2)
    q_indices = np.nonzero(q_mask)[0].astype(np.int64)
    q_lookup = {(int(obs.active_ij[k, 0]), int(obs.active_ij[k, 1])): qi for qi, k in enumerate(q_indices)}
    unfold = np.empty(len(obs.active_ij), dtype=np.int64)
    for k, (i, j) in enumerate(obs.active_ij):
        ci = min(int(i), rx - 1 - int(i))
        cj = min(int(j), ry - 1 - int(j))
        unfold[k] = q_lookup[(ci, cj)]
    return q_indices, unfold


def build_fin_quadrant_indices(nu: int, ny1: int) -> np.ndarray:
    """Flat vertex indices for canonical 1st quadrant (i < ceil(nu/2), j < ceil(ny1/2)) on (nu, ny1)."""
    hi_i = (nu + 1) // 2
    hi_j = (ny1 + 1) // 2
    ii, jj = np.meshgrid(np.arange(hi_i, dtype=np.int64), np.arange(hi_j, dtype=np.int64), indexing="ij")
    return (ii * ny1 + jj).ravel()


def unfold_fin_quadrant_scalar(q_vals: np.ndarray, nu: int, ny1: int) -> np.ndarray:
    """Unfold canonical 1st-quadrant scalar field back to full (nu * ny1,) symmetric vertex array."""
    hi_i = (nu + 1) // 2
    hi_j = (ny1 + 1) // 2
    vq = q_vals.reshape(hi_i, hi_j)
    full = np.empty((nu, ny1), dtype=np.float64)
    full[:hi_i, :hi_j] = vq
    rem_j = ny1 - hi_j
    if rem_j > 0:
        full[:hi_i, hi_j:] = full[:hi_i, rem_j - 1 :: -1]
    rem_i = nu - hi_i
    if rem_i > 0:
        full[hi_i:, :] = full[rem_i - 1 :: -1, :]
    return full.ravel()


def build_pin_quadrant_indices(cfg: PinDesignConfig) -> tuple[np.ndarray, int, int]:
    """Flat vertex indices for canonical 1st quadrant of PinSurfaceGeometry."""
    nx, ny, nz = cfg.nx_pin, cfg.ny_pin, cfg.nz_wall
    hi_ti = (nx + 2) // 2
    hi_tj = (ny + 2) // 2
    ti, tj = np.meshgrid(np.arange(hi_ti, dtype=np.int64), np.arange(hi_tj, dtype=np.int64), indexing="ij")
    tile_q = (ti * (ny + 1) + tj).ravel()

    n_tile = (nx + 1) * (ny + 1)
    v_per_pin = 4 * (nz + 1)
    hi_pi = (nx + 1) // 2
    hi_pj = (ny + 1) // 2
    pin_ids = []
    for i in range(hi_pi):
        for j in range(hi_pj):
            base = n_tile + (i * ny + j) * v_per_pin
            pin_ids.append(np.arange(base, base + v_per_pin, dtype=np.int64))
    pin_q = np.concatenate(pin_ids)
    return np.concatenate([tile_q, pin_q]), len(tile_q), len(pin_q)


def unfold_pin_quadrant_scalar(q_vals: np.ndarray, cfg: PinDesignConfig) -> np.ndarray:
    """Unfold canonical 1st-quadrant scalar field back to full PinSurfaceGeometry vertex array."""
    nx, ny, nz = cfg.nx_pin, cfg.ny_pin, cfg.nz_wall
    hi_ti = (nx + 2) // 2
    hi_tj = (ny + 2) // 2
    n_tq = hi_ti * hi_tj

    vt_q = q_vals[:n_tq].reshape(hi_ti, hi_tj)
    vt = np.empty((nx + 1, ny + 1), dtype=np.float64)
    vt[:hi_ti, :hi_tj] = vt_q
    rem_tj = (ny + 1) - hi_tj
    if rem_tj > 0:
        vt[:hi_ti, hi_tj:] = vt[:hi_ti, rem_tj - 1 :: -1]
    rem_ti = (nx + 1) - hi_ti
    if rem_ti > 0:
        vt[hi_ti:, :] = vt[rem_ti - 1 :: -1, :]

    hi_pi = (nx + 1) // 2
    hi_pj = (ny + 1) // 2
    vp_q = q_vals[n_tq:].reshape(hi_pi, hi_pj, nz + 1, 4).copy()
    xm = np.array([1, 0, 3, 2], dtype=np.int64)
    ym = np.array([3, 2, 1, 0], dtype=np.int64)

    if nx % 2 == 1:
        mid_i = nx // 2
        vp_q[mid_i] = 0.5 * (vp_q[mid_i] + np.take(vp_q[mid_i], xm, axis=2))
    if ny % 2 == 1:
        mid_j = ny // 2
        vp_q[:, mid_j] = 0.5 * (vp_q[:, mid_j] + np.take(vp_q[:, mid_j], ym, axis=2))

    vp = np.empty((nx, ny, nz + 1, 4), dtype=np.float64)
    vp[:hi_pi, :hi_pj] = vp_q
    rem_pj = ny - hi_pj
    if rem_pj > 0:
        vp[:hi_pi, hi_pj:] = np.take(vp[:hi_pi, rem_pj - 1 :: -1], ym, axis=3)
    rem_pi = nx - hi_pi
    if rem_pi > 0:
        vp[hi_pi:, :] = np.take(vp[rem_pi - 1 :: -1, :], xm, axis=3)

    return np.concatenate([vt.ravel(), vp.ravel()])


def symmetrize_obs_field(
    vals: np.ndarray,
    maps: tuple[np.ndarray, np.ndarray, np.ndarray],
) -> np.ndarray:
    """Exact 4-way bilateral mirror average on symmetric V100 active observation cells."""
    m_x, m_y, m_xy = maps
    return 0.25 * (vals + vals[m_x] + vals[m_y] + vals[m_xy])


def symmetrize_fin_params(params: FinParams, cfg: FinDesignConfig) -> FinParams:
    """Project FinParams onto exact bilateral x -> Lx - x and y -> Ly - y symmetry."""
    c = params.c_modes.copy()
    c[:, 1::2] = 0.0
    c[:, 0] = 0.5 * (c[:, 0] + (cfg.lx - c[::-1, 0]))
    if c.shape[1] > 2:
        c[:, 2::2] = 0.5 * (c[:, 2::2] - c[::-1, 2::2])

    w = params.w_modes.copy()
    w[:, 1::2] = 0.0
    w[:, 0::2] = 0.5 * (w[:, 0::2] + w[::-1, 0::2])

    hb = params.hb_modes.copy()
    hb[1::2, :] = 0.0
    hb[:, 1::2] = 0.0

    ht = params.ht_modes.copy()
    ht[1::2, :] = 0.0
    ht[:, 1::2] = 0.0
    return FinParams(c_modes=c, w_modes=w, hb_modes=hb, ht_modes=ht)


def symmetrize_fin_grad(g: FinParams, cfg: FinDesignConfig) -> FinParams:
    """Project gradient FinParams onto the symmetric tangent space."""
    del cfg
    gc = g.c_modes.copy()
    gc[:, 1::2] = 0.0
    gc[:, 0::2] = 0.5 * (gc[:, 0::2] - gc[::-1, 0::2])

    gw = g.w_modes.copy()
    gw[:, 1::2] = 0.0
    gw[:, 0::2] = 0.5 * (gw[:, 0::2] + gw[::-1, 0::2])

    ghb = g.hb_modes.copy()
    ghb[1::2, :] = 0.0
    ghb[:, 1::2] = 0.0

    ght = g.ht_modes.copy()
    ght[1::2, :] = 0.0
    ght[:, 1::2] = 0.0
    return FinParams(c_modes=gc, w_modes=gw, hb_modes=ghb, ht_modes=ght)


def symmetrize_fin_vertex_scalar(vals_flat: np.ndarray, nu: int, ny1: int) -> np.ndarray:
    """4-way mirror average of a scalar field on FinSurfaceGeometry's (nu, ny1) vertex grid."""
    v = vals_flat.reshape(nu, ny1)
    vs = 0.25 * (v + v[::-1, :] + v[:, ::-1] + v[::-1, ::-1])
    return vs.ravel()


def symmetrize_pin_params(params: PinParams, cfg: PinDesignConfig) -> PinParams:
    """Project PinParams onto exact bilateral x -> Lx - x and y -> Ly - y symmetry."""
    cx = 0.5 * (params.cx + (cfg.lx - params.cx[::-1]))
    cy = 0.5 * (params.cy + (cfg.ly - params.cy[::-1]))
    wm = params.w_modes.copy()
    wm[1::2, :] = 0.0
    wm[:, 1::2] = 0.0
    hm = params.h_modes.copy()
    hm[1::2, :] = 0.0
    hm[:, 1::2] = 0.0
    return PinParams(cx=cx, cy=cy, w_modes=wm, h_modes=hm)


def symmetrize_pin_grad(g: PinParams, cfg: PinDesignConfig) -> PinParams:
    """Project gradient PinParams onto the symmetric tangent space."""
    del cfg
    gcx = 0.5 * (g.cx - g.cx[::-1])
    gcy = 0.5 * (g.cy - g.cy[::-1])
    gwm = g.w_modes.copy()
    gwm[1::2, :] = 0.0
    gwm[:, 1::2] = 0.0
    ghm = g.h_modes.copy()
    ghm[1::2, :] = 0.0
    ghm[:, 1::2] = 0.0
    return PinParams(cx=gcx, cy=gcy, w_modes=gwm, h_modes=ghm)


def symmetrize_pin_vertex_scalar(vals_flat: np.ndarray, cfg: PinDesignConfig) -> np.ndarray:
    """4-way mirror average of a scalar field on PinSurfaceGeometry's vertices."""
    nx, ny, nz = cfg.nx_pin, cfg.ny_pin, cfg.nz_wall
    n_tile = (nx + 1) * (ny + 1)
    vt = vals_flat[:n_tile].reshape(nx + 1, ny + 1)
    vt_s = 0.25 * (vt + vt[::-1, :] + vt[:, ::-1] + vt[::-1, ::-1])

    vp = vals_flat[n_tile:].reshape(nx, ny, nz + 1, 4)
    xm = np.array([1, 0, 3, 2], dtype=np.int64)
    ym = np.array([3, 2, 1, 0], dtype=np.int64)
    xym = xm[ym]
    vp_s = 0.25 * (
        vp
        + np.take(vp[::-1, :, :, :], xm, axis=3)
        + np.take(vp[:, ::-1, :, :], ym, axis=3)
        + np.take(vp[::-1, ::-1, :, :], xym, axis=3)
    )
    return np.concatenate([vt_s.ravel(), vp_s.ravel()])


# ---------------------------------------------------------------------------
# 3. Zero-Duplicate-Mesh 3-Stream Moving-Robin Shape Gradient Evaluators
# ---------------------------------------------------------------------------


def compute_fin_step(
    params: FinParams,
    cfg: FinDesignConfig,
    spec: HeatsinkSpec,
    obs: BottomObsGrid,
    obs_sym_maps: tuple[np.ndarray, np.ndarray, np.ndarray],
    *,
    tau_opt: float,
    walks_bot: int = 512,
    walks_top_adj: int = 160,
    walks_top_pri: int = 160,
    use_symmetry: bool = True,
    quadrant_eval: bool = True,
    use_crossfit: bool = True,
    seeds: tuple[int, int, int] = (1001, 2002, 3003),
    problem_kwargs: dict | None = None,
    backend: str = "metal",
) -> dict[str, object]:
    """Single-mesh-build 3-stream-isolated Mode B Moving-Robin gradient for 15-fin heatsink."""
    t0 = time.perf_counter()
    geom = compute_fin_geometry(params, cfg)
    mesh = build_fin_lbvh(geom)
    prob = HeatsinkProblem.from_spec(spec, **(problem_kwargs or {}))
    macros_buf = pack_macros(spec.macros(), spec)

    sp_pri = build_homogenized_fin_spline(params, cfg, spec)

    if use_symmetry and quadrant_eval:
        q_obs_idx, q_obs_unfold = build_obs_quadrant_map(obs)
        obs_pts = obs.points_3d_dimless[q_obs_idx]
        w_bot_eff = walks_bot * 2
    else:
        obs_pts = obs.points_3d_dimless
        w_bot_eff = walks_bot

    if use_crossfit:
        rb = eval_cv_crossfit(
            prob, mesh, obs_pts, w_bot_eff,
            spline=sp_pri, macros=macros_buf, seed=seeds[0], stream=0, backend=backend,
        )
        th_bot_raw = rb.mean
        bot_se = float(np.mean(rb.stderr))
        vr_bot, beta_bot = rb.var_reduction, rb.beta_mean
    else:
        rb0 = eval_cv_points(
            prob, mesh, obs_pts, w_bot_eff,
            spline=sp_pri, macros=macros_buf, seed=seeds[0], stream=0, backend=backend,
        )
        if rb0.bad_weights > 0:
            raise RuntimeError(f"Bottom WoSt had {rb0.bad_weights} bad weights")
        th_bot_raw = rb0.mean_cv
        bot_se = float(np.mean(rb0.stderr_cv))
        vr_bot, beta_bot = float(rb0.var_reduction), 1.0

    if use_symmetry and quadrant_eval:
        th_bot_eval = th_bot_raw[q_obs_unfold]
        bot_se_eff = bot_se
    elif use_symmetry:
        th_bot_eval = symmetrize_obs_field(th_bot_raw, obs_sym_maps)
        bot_se_eff = bot_se * 0.5
    else:
        th_bot_eval = th_bot_raw
        bot_se_eff = bot_se

    lse_opt_k, tmax_k, bot_adj = obs.lse_and_adjoint_grid(th_bot_eval, tau_opt)
    lse_std_k, _, _ = obs.lse_and_adjoint_grid(th_bot_eval, 2.0)
    sp_adj = build_homogenized_fin_spline(params, cfg, spec, bot_flux_grid=bot_adj)

    probes_3d, delta_eff = build_fin_surface_probes(geom, mesh, backend=backend)
    pull_scale = (1.0 / (1.0 + delta_eff * prob.mu_top)).ravel()
    nu, ny1, _ = geom.verts_grid.shape

    if use_symmetry and quadrant_eval:
        q_v_idx = build_fin_quadrant_indices(nu, ny1)
        probes_eval = probes_3d[q_v_idx]
        pull_eval = pull_scale[q_v_idx]
    else:
        probes_eval = probes_3d
        pull_eval = pull_scale

    if use_crossfit:
        ra = eval_cv_crossfit(
            prob, mesh, probes_eval, walks_top_adj,
            spline=sp_adj, macros=None, bot_grid=bot_adj, seed=seeds[1], stream=1, backend=backend,
        )
        rp = eval_cv_crossfit(
            prob, mesh, probes_eval, walks_top_pri,
            spline=sp_pri, macros=macros_buf, bot_grid=None, seed=seeds[2], stream=2, backend=backend,
        )
        la_raw = ra.mean * pull_eval
        th_raw = rp.mean * pull_eval
        vr_adj, vr_pri = ra.var_reduction, rp.var_reduction
        beta_adj, beta_pri = ra.beta_mean, rp.beta_mean
        mean_steps = rp.mean_steps
        truncations = ra.truncations + rp.truncations
    else:
        ra0 = eval_cv_points(
            prob, mesh, probes_eval, walks_top_adj,
            spline=sp_adj, macros=None, bot_grid=bot_adj, seed=seeds[1], stream=1, backend=backend,
        )
        rp0 = eval_cv_points(
            prob, mesh, probes_eval, walks_top_pri,
            spline=sp_pri, macros=macros_buf, bot_grid=None, seed=seeds[2], stream=2, backend=backend,
        )
        if ra0.bad_weights > 0 or rp0.bad_weights > 0:
            raise RuntimeError("Bad weights on top fin probes")
        la_raw = ra0.mean_cv * pull_eval
        th_raw = rp0.mean_cv * pull_eval
        vr_adj, vr_pri = float(ra0.var_reduction), float(rp0.var_reduction)
        beta_adj, beta_pri = 1.0, 1.0
        mean_steps = rp0.mean_steps
        truncations = int(ra0.truncations) + int(rp0.truncations)

    if use_symmetry and quadrant_eval:
        la_v = unfold_fin_quadrant_scalar(la_raw, nu, ny1)
        th_v = unfold_fin_quadrant_scalar(th_raw, nu, ny1)
    elif use_symmetry:
        la_v = symmetrize_fin_vertex_scalar(la_raw, nu, ny1)
        th_v = symmetrize_fin_vertex_scalar(th_raw, nu, ny1)
    else:
        la_v = la_raw
        th_v = th_raw

    gv_tot, _, _ = assemble_general_mesh_shape_grad(
        geom.verts_flat, geom.faces_int, th_v, la_v, prob.mu_top, mesh.scale_l
    )
    grad_params = pullback_vertex_grad_to_params(geom, gv_tot.reshape(nu, ny1, 3))
    if use_symmetry:
        grad_params = symmetrize_fin_grad(grad_params, cfg)

    return {
        "grad_params": grad_params,
        "geom": geom,
        "mesh": mesh,
        "lse_opt_k": lse_opt_k,
        "lse_std_k": lse_std_k,
        "tmax_k": tmax_k,
        "bot_se_k": bot_se_eff,
        "vr_bot": vr_bot,
        "vr_pri": vr_pri,
        "vr_adj": vr_adj,
        "beta_bot": beta_bot,
        "beta_pri": beta_pri,
        "beta_adj": beta_adj,
        "mean_steps": mean_steps,
        "truncations": truncations,
        "elapsed_s": time.perf_counter() - t0,
    }


def compute_pin_step(
    params: PinParams,
    cfg: PinDesignConfig,
    spec: HeatsinkSpec,
    obs: BottomObsGrid,
    obs_sym_maps: tuple[np.ndarray, np.ndarray, np.ndarray],
    *,
    tau_opt: float,
    walks_bot: int = 512,
    walks_top_adj: int = 128,
    walks_top_pri: int = 128,
    use_symmetry: bool = True,
    quadrant_eval: bool = True,
    use_crossfit: bool = True,
    seeds: tuple[int, int, int] = (1001, 2002, 3003),
    problem_kwargs: dict | None = None,
    backend: str = "metal",
) -> dict[str, object]:
    """Single-mesh-build 3-stream-isolated Mode B Moving-Robin gradient for 15x15 pin heatsink."""
    t0 = time.perf_counter()
    geom = compute_pin_geometry(params, cfg)
    mesh = build_pin_lbvh(geom)
    prob = HeatsinkProblem.from_spec(spec, **(problem_kwargs or {}))
    macros_buf = pack_macros(spec.macros(), spec)

    sp_pri = build_homogenized_pin_spline(geom, spec)

    if use_symmetry and quadrant_eval:
        q_obs_idx, q_obs_unfold = build_obs_quadrant_map(obs)
        obs_pts = obs.points_3d_dimless[q_obs_idx]
        w_bot_eff = walks_bot * 2
    else:
        obs_pts = obs.points_3d_dimless
        w_bot_eff = walks_bot

    if use_crossfit:
        rb = eval_cv_crossfit(
            prob, mesh, obs_pts, w_bot_eff,
            spline=sp_pri, macros=macros_buf, seed=seeds[0], stream=0, backend=backend,
        )
        th_bot_raw = rb.mean
        bot_se = float(np.mean(rb.stderr))
        vr_bot, beta_bot = rb.var_reduction, rb.beta_mean
    else:
        rb0 = eval_cv_points(
            prob, mesh, obs_pts, w_bot_eff,
            spline=sp_pri, macros=macros_buf, seed=seeds[0], stream=0, backend=backend,
        )
        if rb0.bad_weights > 0:
            raise RuntimeError(f"Pin bottom WoSt had {rb0.bad_weights} bad weights")
        th_bot_raw = rb0.mean_cv
        bot_se = float(np.mean(rb0.stderr_cv))
        vr_bot, beta_bot = float(rb0.var_reduction), 1.0

    if use_symmetry and quadrant_eval:
        th_bot_eval = th_bot_raw[q_obs_unfold]
        bot_se_eff = bot_se
    elif use_symmetry:
        th_bot_eval = symmetrize_obs_field(th_bot_raw, obs_sym_maps)
        bot_se_eff = bot_se * 0.5
    else:
        th_bot_eval = th_bot_raw
        bot_se_eff = bot_se

    lse_opt_k, tmax_k, bot_adj = obs.lse_and_adjoint_grid(th_bot_eval, tau_opt)
    lse_std_k, _, _ = obs.lse_and_adjoint_grid(th_bot_eval, 2.0)
    sp_adj = build_homogenized_pin_spline(geom, spec, bot_flux_grid=bot_adj)

    probes_3d, delta_eff = build_pin_surface_probes(geom, mesh, backend=backend)
    pull_scale = 1.0 / (1.0 + delta_eff * prob.mu_top)

    if use_symmetry and quadrant_eval:
        q_v_idx, _, _ = build_pin_quadrant_indices(cfg)
        probes_eval = probes_3d[q_v_idx]
        pull_eval = pull_scale[q_v_idx]
    else:
        probes_eval = probes_3d
        pull_eval = pull_scale

    if use_crossfit:
        ra = eval_cv_crossfit(
            prob, mesh, probes_eval, walks_top_adj,
            spline=sp_adj, macros=None, bot_grid=bot_adj, seed=seeds[1], stream=1, backend=backend,
        )
        rp = eval_cv_crossfit(
            prob, mesh, probes_eval, walks_top_pri,
            spline=sp_pri, macros=macros_buf, bot_grid=None, seed=seeds[2], stream=2, backend=backend,
        )
        la_raw = ra.mean * pull_eval
        th_raw = rp.mean * pull_eval
        vr_adj, vr_pri = ra.var_reduction, rp.var_reduction
        beta_adj, beta_pri = ra.beta_mean, rp.beta_mean
        mean_steps = rp.mean_steps
        truncations = ra.truncations + rp.truncations
    else:
        ra0 = eval_cv_points(
            prob, mesh, probes_eval, walks_top_adj,
            spline=sp_adj, macros=None, bot_grid=bot_adj, seed=seeds[1], stream=1, backend=backend,
        )
        rp0 = eval_cv_points(
            prob, mesh, probes_eval, walks_top_pri,
            spline=sp_pri, macros=macros_buf, bot_grid=None, seed=seeds[2], stream=2, backend=backend,
        )
        if ra0.bad_weights > 0 or rp0.bad_weights > 0:
            raise RuntimeError("Bad weights on top pin probes")
        la_raw = ra0.mean_cv * pull_eval
        th_raw = rp0.mean_cv * pull_eval
        vr_adj, vr_pri = float(ra0.var_reduction), float(rp0.var_reduction)
        beta_adj, beta_pri = 1.0, 1.0
        mean_steps = rp0.mean_steps
        truncations = int(ra0.truncations) + int(rp0.truncations)

    if use_symmetry and quadrant_eval:
        la_v = unfold_pin_quadrant_scalar(la_raw, cfg)
        th_v = unfold_pin_quadrant_scalar(th_raw, cfg)
    elif use_symmetry:
        la_v = symmetrize_pin_vertex_scalar(la_raw, cfg)
        th_v = symmetrize_pin_vertex_scalar(th_raw, cfg)
    else:
        la_v = la_raw
        th_v = th_raw

    gv_tot, _, _ = assemble_general_mesh_shape_grad(
        geom.verts_flat, geom.faces_int, th_v, la_v, prob.mu_top, mesh.scale_l
    )
    grad_params = pullback_pin_vertex_grad(geom, gv_tot)
    if use_symmetry:
        grad_params = symmetrize_pin_grad(grad_params, cfg)

    return {
        "grad_params": grad_params,
        "geom": geom,
        "mesh": mesh,
        "lse_opt_k": lse_opt_k,
        "lse_std_k": lse_std_k,
        "tmax_k": tmax_k,
        "bot_se_k": bot_se_eff,
        "vr_bot": vr_bot,
        "vr_pri": vr_pri,
        "vr_adj": vr_adj,
        "beta_bot": beta_bot,
        "beta_pri": beta_pri,
        "beta_adj": beta_adj,
        "mean_steps": mean_steps,
        "truncations": truncations,
        "elapsed_s": time.perf_counter() - t0,
    }


# ---------------------------------------------------------------------------
# 4. COMSOL 6.2 Log Parser
# ---------------------------------------------------------------------------


def parse_comsol_log(log_text: str) -> dict[str, object]:
    """Parse COMSOL_SUMMARY and COMSOL_GRID lines and compute exact tau=2.0 K active LSE."""
    summary = None
    grid = None
    for line in log_text.splitlines():
        if line.startswith("COMSOL_SUMMARY|"):
            _, name, tmax, pout, ar, vol, sec = line.split("|")
            summary = {
                "name": name,
                "tmax_c": float(tmax),
                "pout_w": float(pout),
                "area_ratio": float(ar),
                "vol_cm3": float(vol),
                "sec": float(sec),
            }
        elif line.startswith("COMSOL_GRID|"):
            _, _, csv_vals = line.split("|", 2)
            grid = np.fromstring(csv_vals, sep=",", dtype=np.float64).reshape(65, 65)

    if summary is None or grid is None:
        raise RuntimeError("Missing COMSOL_SUMMARY or COMSOL_GRID in COMSOL output")

    xs = np.linspace(0.0, 0.06, 65)
    XX, YY = np.meshgrid(xs, xs, indexing="ij")
    mask = active_region_mask(XX, YY, 0.06, 0.06, mode="chiplets")
    t_act = grid[mask] - 45.0
    m = float(np.max(t_act))
    lse_2 = 45.0 + m + 2.0 * float(np.log(np.mean(np.exp((t_act - m) / 2.0))))
    lse_1 = 45.0 + m + 1.0 * float(np.log(np.mean(np.exp((t_act - m) / 1.0))))
    summary["lse_c"] = lse_2
    summary["lse_tau1_c"] = lse_1
    summary["grid_tmax_c"] = float(np.max(grid))
    summary["grid_tmin_c"] = float(np.min(grid))
    return {"summary": summary, "grid": grid}
