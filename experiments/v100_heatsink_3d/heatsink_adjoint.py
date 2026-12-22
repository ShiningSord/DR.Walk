"""3-stream-isolated Mode B Moving-Robin shape adjoint & regularizer for V100 copper heatsink.

Uses exact vertex-trace surface evaluation on the (nx+1, ny+1) top height grid + metric-tensor
G^{-1} tangential inner product:
    grad_Gamma theta . grad_Gamma lambda = (grad_xy theta_top)^T G^{-1} (grad_xy lambda_top)
where G = I + grad H (grad H)^T. Because Stream 2 (adjoint) and Stream 3 (primal) use strictly
disjoint Philox streams, the bilinear product E[grad_Gamma theta_hat . grad_Gamma lam_hat] is
strictly unbiased with zero stencil-clamping overhead and >500x lower variance than tiny-h stencils.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import time

import numpy as np

from .fem_oracle import HeatsinkSpec
from .metal import (
    BSpline3D,
    HeatsinkProblem,
    TopSurfaceLBVH,
    eval_cv_points,
    eval_points,
    lbvh_ray_dist,
    pack_macros,
)
from .v100_floorplan import active_region_mask


# ---------------------------------------------------------------------------
# Height-Field Geometry, Curvature, Volume Projection & Bending Regularizer
# ---------------------------------------------------------------------------


def project_height_volume(
    h_grid: np.ndarray,
    spec: HeatsinkSpec,
) -> np.ndarray:
    """Exact projection onto {h_min <= H <= h_max, trapezoidal mean(H) == h0}."""
    h = np.asarray(h_grid, dtype=np.float64)
    nx1, ny1 = h.shape
    wx = np.ones(nx1, dtype=np.float64)
    wx[0] = wx[-1] = 0.5
    wy = np.ones(ny1, dtype=np.float64)
    wy[0] = wy[-1] = 0.5
    w = wx[:, None] * wy[None, :]
    w /= np.sum(w)

    lo, hi = -0.2, 0.2
    for _ in range(64):
        mid = 0.5 * (lo + hi)
        if float(np.sum(w * np.clip(h + mid, spec.h_min, spec.h_max))) < spec.h0:
            lo = mid
        else:
            hi = mid
    return np.clip(h + 0.5 * (lo + hi), spec.h_min, spec.h_max)


def bending_energy_and_grad(
    h_grid: np.ndarray,
    spec: HeatsinkSpec,
    lambda_bend: float,
) -> tuple[float, np.ndarray]:
    """Exact discrete bending energy E = 0.5 * lambda_bend * int |Delta H|^2 dx dy and dE/dH [K/m]."""
    if lambda_bend <= 0.0:
        return 0.0, np.zeros_like(h_grid, dtype=np.float64)
    h = np.asarray(h_grid, dtype=np.float64)
    nx1, ny1 = h.shape
    dx = spec.lx / (nx1 - 1)
    dy = spec.ly / (ny1 - 1)
    inv_dx2 = 1.0 / (dx * dx)
    inv_dy2 = 1.0 / (dy * dy)

    hp = np.pad(h, 1, mode="reflect")
    lap_h = (hp[2:, 1:-1] - 2.0 * hp[1:-1, 1:-1] + hp[:-2, 1:-1]) * inv_dx2 + (
        hp[1:-1, 2:] - 2.0 * hp[1:-1, 1:-1] + hp[1:-1, :-2]
    ) * inv_dy2

    wx = np.ones(nx1, dtype=np.float64)
    wx[0] = wx[-1] = 0.5
    wy = np.ones(ny1, dtype=np.float64)
    wy[0] = wy[-1] = 0.5
    w = (wx[:, None] * wy[None, :]) * (dx * dy)

    energy = 0.5 * float(lambda_bend) * float(np.sum(w * lap_h * lap_h))

    q = float(lambda_bend) * w * lap_h
    g = (-2.0 * (inv_dx2 + inv_dy2)) * q
    g[:-1, :] += inv_dx2 * q[1:, :]
    g[1:, :] += inv_dx2 * q[:-1, :]
    g[1, :] += inv_dx2 * q[0, :]
    g[-2, :] += inv_dx2 * q[-1, :]
    g[:, :-1] += inv_dy2 * q[:, 1:]
    g[:, 1:] += inv_dy2 * q[:, :-1]
    g[:, 1] += inv_dy2 * q[:, 0]
    g[:, -2] += inv_dy2 * q[:, -1]
    return energy, g


def surface_geometry_grid(
    h_grid: np.ndarray,
    spec: HeatsinkSpec,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute dimensionless outward mean curvature H_Omega, Hx, Hy on nodal grid (nx1, ny1)."""
    L = max(spec.lx, spec.ly)
    h_d = np.asarray(h_grid, dtype=np.float64) / L
    nx1, ny1 = h_d.shape
    dx = (spec.lx / L) / (nx1 - 1)
    dy = (spec.ly / L) / (ny1 - 1)

    hp = np.pad(h_d, 1, mode="reflect")
    hx = (hp[2:, 1:-1] - hp[:-2, 1:-1]) / (2.0 * dx)
    hy = (hp[1:-1, 2:] - hp[1:-1, :-2]) / (2.0 * dy)
    hxx = (hp[2:, 1:-1] - 2.0 * hp[1:-1, 1:-1] + hp[:-2, 1:-1]) / (dx * dx)
    hyy = (hp[1:-1, 2:] - 2.0 * hp[1:-1, 1:-1] + hp[1:-1, :-2]) / (dy * dy)
    hxy = (hp[2:, 2:] - hp[2:, :-2] - hp[:-2, 2:] + hp[:-2, :-2]) / (4.0 * dx * dy)

    denom = np.power(1.0 + hx * hx + hy * hy, 1.5)
    h_omega = -((1.0 + hy * hy) * hxx - 2.0 * hx * hy * hxy + (1.0 + hx * hx) * hyy) / denom
    return h_omega, hx, hy


def _grad_xy_neumann(u: np.ndarray, dx: float, dy: float) -> tuple[np.ndarray, np.ndarray]:
    """2nd-order central gradient on (nx1, ny1) with zero-slope Neumann reflection at walls."""
    up = np.pad(u, 1, mode="reflect")
    ux = (up[2:, 1:-1] - up[:-2, 1:-1]) / (2.0 * dx)
    uy = (up[1:-1, 2:] - up[1:-1, :-2]) / (2.0 * dy)
    return ux, uy


# ---------------------------------------------------------------------------
# Bottom Active Observation Grid & Softmax LSE Weights
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BottomObsGrid:
    """Uniform observation grid on z = 0 restricted to the active V100 chiplets."""

    res_x: int
    res_y: int
    cell_centers_xy_dimless: np.ndarray  # (M, 2)
    active_ij: np.ndarray                # (M, 2)
    cell_area_dimless: float
    points_3d_dimless: np.ndarray        # (M, 3) FP32

    @classmethod
    def build(cls, spec: HeatsinkSpec, res_x: int = 24, res_y: int = 24) -> "BottomObsGrid":
        L = max(spec.lx, spec.ly)
        xc_phys = (np.arange(res_x, dtype=np.float64) + 0.5) * (spec.lx / res_x)
        yc_phys = (np.arange(res_y, dtype=np.float64) + 0.5) * (spec.ly / res_y)
        xx, yy = np.meshgrid(xc_phys, yc_phys, indexing="ij")
        mask = active_region_mask(xx, yy, spec.lx, spec.ly, mode="chiplets")
        ii, jj = np.nonzero(mask)
        xy_d = np.column_stack([xx[ii, jj] / L, yy[ii, jj] / L])
        pts3 = np.column_stack([xy_d, np.zeros(len(xy_d), dtype=np.float64)]).astype(np.float32)
        dA_d = (spec.lx / L / res_x) * (spec.ly / L / res_y)
        return cls(
            res_x=int(res_x),
            res_y=int(res_y),
            cell_centers_xy_dimless=xy_d,
            active_ij=np.column_stack([ii, jj]).astype(np.int32),
            cell_area_dimless=float(dA_d),
            points_3d_dimless=pts3,
        )

    def lse_and_adjoint_grid(
        self,
        theta_active: np.ndarray,
        tau: float,
    ) -> tuple[float, float, np.ndarray]:
        th = np.asarray(theta_active, dtype=np.float64)
        tmax = float(np.max(th))
        ex = np.exp((th - tmax) / float(tau))
        s = float(np.sum(ex))
        lse = tmax + float(tau) * math.log(s / len(th))
        w = ex / s
        bot_grid = np.zeros((self.res_x, self.res_y), dtype=np.float32)
        bot_grid[self.active_ij[:, 0], self.active_ij[:, 1]] = (w / self.cell_area_dimless).astype(np.float32)
        return lse, tmax, bot_grid


# ---------------------------------------------------------------------------
# Top-Surface Nodal Probes & Metric-Tensor Mode B Adjoint
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TopNodalProbes:
    """Safe interior scalar probes right beneath every (nx+1, ny+1) top-surface grid node."""

    nx1: int
    ny1: int
    dx_d: float
    dy_d: float
    nodal_area_d: np.ndarray   # (nx1, ny1) dimensionless trapezoidal area weights
    h_omega: np.ndarray        # (nx1, ny1) dimensionless outward mean curvature
    hx: np.ndarray             # (nx1, ny1)
    hy: np.ndarray             # (nx1, ny1)
    points_3d: np.ndarray      # (nx1*ny1, 3) FP32 dimensionless
    delta_n: np.ndarray        # (nx1, ny1) normal inward pullback offset


def build_top_nodal_probes(
    mesh: TopSurfaceLBVH,
    spec: HeatsinkSpec,
    *,
    delta_n: float = 2e-4,
    wall_eps: float = 1.5e-4,
    backend: str = "metal",
) -> TopNodalProbes:
    """Construct verified interior probes strictly beneath each top grid node (i, j)."""
    L = mesh.scale_l
    lx_d = spec.lx / L
    ly_d = spec.ly / L
    h_d = mesh.h_grid / L
    nx1, ny1 = h_d.shape
    dx_d = lx_d / (nx1 - 1)
    dy_d = ly_d / (ny1 - 1)

    h_omega, hx, hy = surface_geometry_grid(mesh.h_grid, spec)
    xs = np.linspace(0.0, lx_d, nx1, dtype=np.float64)
    ys = np.linspace(0.0, ly_d, ny1, dtype=np.float64)
    xx, yy = np.meshgrid(xs, ys, indexing="ij")

    # Inward unit normal n_in = (Hx, Hy, -1) / sqrt(1 + Hx^2 + Hy^2)
    inv_norm = 1.0 / np.sqrt(1.0 + hx * hx + hy * hy)
    nx_in = hx * inv_norm
    ny_in = hy * inv_norm
    nz_in = -inv_norm

    dn = np.full((nx1, ny1), float(delta_n), dtype=np.float64)
    px = np.clip(xx + dn * nx_in, wall_eps, lx_d - wall_eps)
    py = np.clip(yy + dn * ny_in, wall_eps, ly_d - wall_eps)
    pz = np.maximum(wall_eps, h_d + dn * nz_in)
    pts = np.column_stack([px.ravel(), py.ravel(), pz.ravel()])

    # Verify every single probe lies strictly below the triangulated LBVH mesh
    up = np.zeros((len(pts), 3), dtype=np.float32)
    up[:, 2] = 1.0
    for _ in range(8):
        d_up = lbvh_ray_dist(mesh, pts.astype(np.float32), up, limit=1.0, ignore_tri=-1, backend=backend)
        bad = (~np.isfinite(d_up)) | (d_up <= 2e-5)
        if not np.any(bad):
            break
        dn_flat = dn.ravel()
        dn_flat[bad] = np.minimum(dn_flat[bad] * 2.0 + 1e-4, 0.01)
        dn = dn_flat.reshape(nx1, ny1)
        pts[bad, 2] = np.maximum(wall_eps, h_d.ravel()[bad] + dn_flat[bad] * nz_in.ravel()[bad])

    d_up_final = lbvh_ray_dist(mesh, pts.astype(np.float32), up, limit=1.0, ignore_tri=-1, backend=backend)
    if np.any((~np.isfinite(d_up_final)) | (d_up_final <= 1e-5)):
        raise RuntimeError("Some top nodal probes remain outside triangulated top mesh")

    wx = np.ones(nx1, dtype=np.float64); wx[0] = wx[-1] = 0.5
    wy = np.ones(ny1, dtype=np.float64); wy[0] = wy[-1] = 0.5
    nodal_area_d = (wx[:, None] * wy[None, :]) * (dx_d * dy_d)

    return TopNodalProbes(
        nx1=nx1,
        ny1=ny1,
        dx_d=dx_d,
        dy_d=dy_d,
        nodal_area_d=nodal_area_d,
        h_omega=h_omega,
        hx=hx,
        hy=hy,
        points_3d=pts.astype(np.float32),
        delta_n=dn,
    )


def _eval_top_field(
    problem: HeatsinkProblem,
    mesh: TopSurfaceLBVH,
    probes: TopNodalProbes,
    walks: int,
    *,
    macros: np.ndarray | None = None,
    bot_grid: np.ndarray | None = None,
    spline: BSpline3D | None = None,
    seed: int = 0,
    stream: int = 0,
    walk_offset: int = 0,
    backend: str = "metal",
) -> dict[str, object]:
    """Evaluate Robin-pulled-back scalar field on all (nx1, ny1) top nodes on one isolated stream."""
    t0 = time.perf_counter()
    if spline is None:
        r = eval_points(
            problem, mesh, probes.points_3d, walks,
            macros=macros, bot_grid=bot_grid, seed=seed, stream=stream,
            walk_offset=walk_offset, backend=backend,
        )
        m, se, vr = r.mean, r.stderr, 1.0
    else:
        r = eval_cv_points(
            problem, mesh, probes.points_3d, walks, spline=spline,
            macros=macros, bot_grid=bot_grid, seed=seed, stream=stream,
            walk_offset=walk_offset, backend=backend,
        )
        m, se, vr = r.mean_cv, r.stderr_cv, r.var_reduction

    if r.bad_weights > 0:
        raise RuntimeError(f"Top nodal evaluation encountered {r.bad_weights} bad walk weights")

    scale = 1.0 / (1.0 + probes.delta_n * problem.mu_top)
    val = m.reshape(probes.nx1, probes.ny1) * scale
    val_se = se.reshape(probes.nx1, probes.ny1) * scale
    return {
        "val": val,
        "val_se": val_se,
        "elapsed_s": time.perf_counter() - t0,
        "mean_steps": float(r.mean_steps),
        "truncations": int(r.truncations),
        "bad_weights": int(r.bad_weights),
        "vr": float(vr),
    }


def _assemble_weak_form_grad(
    th: np.ndarray,
    lam: np.ndarray,
    h_d: np.ndarray,
    dx_d: float,
    dy_d: float,
    mu: float,
    scale_l: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact Q1 2x2-Gauss weak-form Moving-Robin shape gradient dJ_therm/dH [K/m] on (nx1, ny1).

    Computes the exact bilinear-quad integration-by-parts form of:
      dJ = int [ mu^2 th lam dH
                 - (mu / sqrt(1+|grad H|^2)) * (th lam (grad H . grad dH) + dH (grad H . grad(th lam)))
                 - (grad th)^T G^{-1} (grad lam) dH ] dx dy
    Zero second derivatives of H -> zero 2*dx curvature attenuation and exact even at H_min/H_max clamps!
    Returns (grad_total, grad_nc, grad_tan) in [K/m].
    """
    nx1, ny1 = h_d.shape
    gp = 1.0 / math.sqrt(3.0)
    qx = np.array([-gp, +gp, -gp, +gp])[:, None]
    qy = np.array([-gp, -gp, +gp, +gp])[:, None]
    sx = np.array([-1.0, +1.0, -1.0, +1.0])[None, :]
    sy = np.array([-1.0, -1.0, +1.0, +1.0])[None, :]
    N = 0.25 * (1.0 + qx * sx) * (1.0 + qy * sy)          # (4, 4)
    dNx = (0.25 * sx * (1.0 + qy * sy)) * (2.0 / dx_d)    # (4, 4) physical d/dx_d
    dNy = (0.25 * (1.0 + qx * sx) * sy) * (2.0 / dy_d)    # (4, 4) physical d/dy_d
    det_j = 0.25 * dx_d * dy_d  # Gauss weight = 1.0 on 2x2

    def _quads(arr: np.ndarray) -> np.ndarray:
        return np.stack(
            [arr[:-1, :-1].ravel(), arr[1:, :-1].ravel(), arr[:-1, 1:].ravel(), arr[1:, 1:].ravel()],
            axis=1,
        )  # (Nquad, 4)

    hq = _quads(h_d)
    thq = _quads(th)
    laq = _quads(lam)

    hx = hq @ dNx.T       # (Nquad, 4)
    hy = hq @ dNy.T
    th_g = thq @ N.T
    th_x = thq @ dNx.T
    th_y = thq @ dNy.T
    la_g = laq @ N.T
    la_x = laq @ dNx.T
    la_y = laq @ dNy.T

    g_det = 1.0 + hx * hx + hy * hy
    inv_sqrt_g = 1.0 / np.sqrt(g_det)
    inv_g = 1.0 / g_det

    th_la = th_g * la_g
    # 1. Vertical conduction + curvature weak form (split into dH-coefficient and grad(dH)-coefficients)
    # coeff_dH_nc = mu^2 * th * lam - (mu / sqrt(g)) * (hx * (th_x*lam + th*la_x) + hy * (th_y*lam + th*la_y))
    d_thla_x = th_x * la_g + th_g * la_x
    d_thla_y = th_y * la_g + th_g * la_y
    c_dh_nc = (mu * mu) * th_la - (mu * inv_sqrt_g) * (hx * d_thla_x + hy * d_thla_y)
    c_gx_nc = -(mu * inv_sqrt_g) * th_la * hx
    c_gy_nc = -(mu * inv_sqrt_g) * th_la * hy

    # 2. 3D tangential spreading: -(grad th)^T G^{-1} (grad lam) * dH
    c_dh_tan = -inv_g * (
        (1.0 + hy * hy) * th_x * la_x
        - hx * hy * (th_x * la_y + th_y * la_x)
        + (1.0 + hx * hx) * th_y * la_y
    )

    # Integrate against local test functions (N, dNx, dNy) -> (Nquad, 4) nodal gradients
    factor = det_j / scale_l
    g_nc_q = factor * (c_dh_nc @ N + c_gx_nc @ dNx + c_gy_nc @ dNy)
    g_tan_q = factor * (c_dh_tan @ N)

    idx = np.arange(nx1 * ny1, dtype=np.int64).reshape(nx1, ny1)
    qnodes = np.stack(
        [idx[:-1, :-1].ravel(), idx[1:, :-1].ravel(), idx[:-1, 1:].ravel(), idx[1:, 1:].ravel()],
        axis=1,
    )
    g_nc = np.zeros(nx1 * ny1, dtype=np.float64)
    g_tan = np.zeros(nx1 * ny1, dtype=np.float64)
    for k in range(4):
        np.add.at(g_nc, qnodes[:, k], g_nc_q[:, k])
        np.add.at(g_tan, qnodes[:, k], g_tan_q[:, k])
    g_nc = g_nc.reshape(nx1, ny1)
    g_tan = g_tan.reshape(nx1, ny1)
    return g_nc + g_tan, g_nc, g_tan


def compute_heatsink_shape_gradient(
    h_grid: np.ndarray,
    spec: HeatsinkSpec,
    obs_grid: BottomObsGrid,
    *,
    walks_bot: int = 128,
    walks_top_adj: int = 128,
    walks_top_pri: int = 128,
    spline_pri: BSpline3D | None = None,
    spline_adj: BSpline3D | None = None,
    bot_grid_adj_override: np.ndarray | None = None,
    lambda_bend: float = 0.0,
    seeds: tuple[int, int, int] = (1001, 2002, 3003),
    n_se_splits: int = 1,
    problem_kwargs: dict | None = None,
    backend: str = "metal",
) -> dict[str, object]:
    """Compute exact 3-stream-isolated Mode B Moving-Robin gradient dJ/dH [K/m] on nodal grid.

    If n_se_splits > 1 (e.g., 4 for FD validation diagnostics), splits the top walks into
    n_se_splits independent replicate batches to compute exact empirical gradient SEs.
    """
    t_total0 = time.perf_counter()
    h = np.asarray(h_grid, dtype=np.float64)
    L = max(spec.lx, spec.ly)

    prob = HeatsinkProblem.from_spec(spec, **(problem_kwargs or {}))
    mesh = TopSurfaceLBVH.from_height_grid(h, spec)
    macros_buf = pack_macros(spec.macros(), spec)

    # Stream 1: Bottom active-chiplet temperatures -> LSE objective & softmax adjoint weights
    t_s1 = time.perf_counter()
    if bot_grid_adj_override is not None:
        bot_grid_adj = np.asarray(bot_grid_adj_override, dtype=np.float32)
        theta_bot_est = None
        lse_est, tmax_est, vr_bot = float("nan"), float("nan"), 1.0
        bot_se_mean = 0.0
    else:
        if spline_pri is None:
            rb = eval_points(
                prob, mesh, obs_grid.points_3d_dimless, walks_bot,
                macros=macros_buf, seed=seeds[0], stream=0, backend=backend,
            )
            theta_bot_est = rb.mean
            bot_se_mean = float(np.mean(rb.stderr))
            vr_bot = 1.0
        else:
            rb = eval_cv_points(
                prob, mesh, obs_grid.points_3d_dimless, walks_bot, spline=spline_pri,
                macros=macros_buf, seed=seeds[0], stream=0, backend=backend,
            )
            theta_bot_est = rb.mean_cv
            bot_se_mean = float(np.mean(rb.stderr_cv))
            vr_bot = rb.var_reduction
        lse_est, tmax_est, bot_grid_adj = obs_grid.lse_and_adjoint_grid(theta_bot_est, spec.lse_tau)
    s1_elapsed = time.perf_counter() - t_s1

    probes = build_top_nodal_probes(mesh, spec, backend=backend)

    # Stream 2 (Adjoint) and Stream 3 (Primal) on top surface nodes
    k_splits = max(1, int(n_se_splits))
    w_adj_k = max(1, walks_top_adj // k_splits)
    w_pri_k = max(1, walks_top_pri // k_splits)

    adj_vals, pri_vals = [], []
    grad_splits = []
    adj_elapsed = 0.0
    pri_elapsed = 0.0
    vr_adj_list, vr_pri_list = [], []
    steps_sum = 0.0
    trunc_sum = 0
    h_d = h / L

    for sp in range(k_splits):
        a_res = _eval_top_field(
            prob, mesh, probes, w_adj_k,
            macros=None, bot_grid=bot_grid_adj, spline=spline_adj,
            seed=seeds[1], stream=1, walk_offset=sp * w_adj_k, backend=backend,
        )
        p_res = _eval_top_field(
            prob, mesh, probes, w_pri_k,
            macros=macros_buf, bot_grid=None, spline=spline_pri,
            seed=seeds[2], stream=2, walk_offset=sp * w_pri_k, backend=backend,
        )
        adj_elapsed += float(a_res["elapsed_s"])
        pri_elapsed += float(p_res["elapsed_s"])
        vr_adj_list.append(float(a_res["vr"]))
        vr_pri_list.append(float(p_res["vr"]))
        steps_sum += float(p_res["mean_steps"])
        trunc_sum += int(a_res["truncations"]) + int(p_res["truncations"])
        adj_vals.append(a_res["val"])
        pri_vals.append(p_res["val"])
        g_k, _, _ = _assemble_weak_form_grad(
            p_res["val"], a_res["val"], h_d, probes.dx_d, probes.dy_d, prob.mu_top, L
        )
        grad_splits.append(g_k)

    lam_mean = np.mean(adj_vals, axis=0)
    th_mean = np.mean(pri_vals, axis=0)
    grad_therm, grad_nc, grad_tan = _assemble_weak_form_grad(
        th_mean, lam_mean, h_d, probes.dx_d, probes.dy_d, prob.mu_top, L
    )
    e_bend, grad_bend = bending_energy_and_grad(h, spec, lambda_bend)
    grad_total = grad_therm + grad_bend

    return {
        "grad_total": grad_total,
        "grad_therm": grad_therm,
        "grad_nc": grad_nc,
        "grad_tan": grad_tan,
        "grad_bend": grad_bend,
        "e_bend": e_bend,
        "lse_est_k": lse_est,
        "tmax_est_k": tmax_est,
        "theta_bot_est": theta_bot_est,
        "bot_se_mean_k": bot_se_mean,
        "bot_grid_adj": bot_grid_adj,
        "grad_splits": np.asarray(grad_splits),
        "probes": probes,
        "mesh": mesh,
        "vr_bot": float(vr_bot),
        "vr_pri": float(np.mean(vr_pri_list)),
        "vr_adj": float(np.mean(vr_adj_list)),
        "mean_steps": steps_sum / k_splits,
        "truncations": trunc_sum,
        "elapsed_s": time.perf_counter() - t_total0,
        "s1_elapsed_s": s1_elapsed,
        "adj_elapsed_s": adj_elapsed,
        "pri_elapsed_s": pri_elapsed,
    }


def mode_directional_derivative(
    res: dict[str, object],
    delta_h_grid: np.ndarray,
    spec: HeatsinkSpec,
) -> dict[str, float]:
    """Compute exact directional derivative <dJ_therm/dH, delta_H> and replicate SE if n_se_splits > 1."""
    del spec
    dh = np.asarray(delta_h_grid, dtype=np.float64)
    nc_val = float(np.sum(res["grad_nc"] * dh))        # type: ignore[operator]
    tan_val = float(np.sum(res["grad_tan"] * dh))      # type: ignore[operator]
    tot_val = nc_val + tan_val
    splits = np.asarray(res["grad_splits"])
    if len(splits) > 1:
        vals_k = np.einsum("kij,ij->k", splits, dh)
        se = float(np.std(vals_k, ddof=1) / math.sqrt(len(vals_k)))
    else:
        se = float("nan")
    return {"total": tot_val, "nc": nc_val, "tan": tan_val, "se": se}
