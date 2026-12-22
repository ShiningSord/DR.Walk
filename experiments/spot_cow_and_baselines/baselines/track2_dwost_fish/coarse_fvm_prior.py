"""Coarse 2D Cut-Cell FVM Prior + Smooth Ghost Continuation + Exact C^2 Cubic B-Spline Lifting.

Strictly zero target-fish leakage: built ONLY from the current iterate contour dD(pi_k).
Grid: coarse 48 x 48 Cartesian grid on [-1.08, 1.08]^2 (h ~ 0.046).
Uses smooth C^1 ghost-ring continuation across the insulating Neumann boundary dD
(matching 3D `neumann_fvm_prior.py`), keeping |Delta tilde_u| small everywhere in Omega!
"""

from __future__ import annotations

import math
from dataclasses import dataclass
import numpy as np
from matplotlib.path import Path as MplPath
from scipy import sparse
from scipy.ndimage import spline_filter
from scipy.sparse.linalg import splu

from .fish_geometry import SmoothContour2D


TWO_PI = 2.0 * math.pi


@dataclass
class Spline2D:
    """Uniform 2D C^2 cubic B-spline coefficients on [x_min, x_max] x [y_min, y_max]."""
    coeffs: np.ndarray  # (N, N) float64 contiguous, indexed [iy, ix]
    x_min: float
    y_min: float
    inv_h: float
    n: int


def fit_cubic_bspline_2d(grid_yx: np.ndarray, domain_half: float) -> Spline2D:
    """Compute exact interpolating 2D cubic B-spline coefficients (indexed [iy, ix])."""
    n = grid_yx.shape[0]
    assert grid_yx.shape == (n, n)
    c = spline_filter(np.asarray(grid_yx, dtype=np.float64), order=3, mode="nearest")
    c = np.ascontiguousarray(c, dtype=np.float64)
    h = (2.0 * domain_half) / (n - 1)
    return Spline2D(coeffs=c, x_min=-domain_half, y_min=-domain_half, inv_h=1.0 / h, n=n)


def eval_bspline_2d_np(sp: Spline2D, pts: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Reference NumPy evaluator for 2D cubic B-spline: returns (val, grad (Q,2), lap (Q,))."""
    pts = np.atleast_2d(np.asarray(pts, dtype=np.float64))
    ux = (pts[:, 0] - sp.x_min) * sp.inv_h
    uy = (pts[:, 1] - sp.y_min) * sp.inv_h
    ix = np.clip(np.floor(ux).astype(np.int64), 1, sp.n - 3)
    iy = np.clip(np.floor(uy).astype(np.int64), 1, sp.n - 3)
    tx = ux - ix
    ty = uy - iy

    def _basis(t):
        om = 1.0 - t
        b0 = (om * om * om) / 6.0
        b1 = (3.0 * t * t * t - 6.0 * t * t + 4.0) / 6.0
        b2 = (-3.0 * t * t * t + 3.0 * t * t + 3.0 * t + 1.0) / 6.0
        b3 = (t * t * t) / 6.0
        d0 = -0.5 * om * om
        d1 = 1.5 * t * t - 2.0 * t
        d2 = -1.5 * t * t + t + 0.5
        d3 = 0.5 * t * t
        dd0 = om
        dd1 = 3.0 * t - 2.0
        dd2 = -3.0 * t + 1.0
        dd3 = t
        return (b0, b1, b2, b3), (d0, d1, d2, d3), (dd0, dd1, dd2, dd3)

    bx, dx, ddx = _basis(tx)
    by, dy, ddy = _basis(ty)

    val = np.zeros(len(pts), dtype=np.float64)
    gx = np.zeros(len(pts), dtype=np.float64)
    gy = np.zeros(len(pts), dtype=np.float64)
    lxx = np.zeros(len(pts), dtype=np.float64)
    lyy = np.zeros(len(pts), dtype=np.float64)

    for a in range(4):
        row = iy + (a - 1)
        for b in range(4):
            col = ix + (b - 1)
            c = sp.coeffs[row, col]
            val += c * by[a] * bx[b]
            gx += c * by[a] * dx[b]
            gy += c * dy[a] * bx[b]
            lxx += c * by[a] * ddx[b]
            lyy += c * ddy[a] * bx[b]

    ih = sp.inv_h
    ih2 = ih * ih
    return val, np.stack([gx * ih, gy * ih], axis=-1), (lxx + lyy) * ih2


def eval_free_space_potential_and_grad(
    pts: np.ndarray, probes: np.ndarray, weights: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate lambda_free(x) = sum_j w_j * (-1/2pi) ln|x - x_j| and its gradient."""
    pts = np.atleast_2d(np.asarray(pts, dtype=np.float64))
    dx = pts[:, None, 0] - probes[None, :, 0]
    dy = pts[:, None, 1] - probes[None, :, 1]
    r2 = np.maximum(dx * dx + dy * dy, 1e-24)
    val = (-(1.0 / (2.0 * TWO_PI)) * np.log(r2)) @ weights
    inv_r2 = 1.0 / r2
    gx = (-(1.0 / TWO_PI) * (dx * inv_r2)) @ weights
    gy = (-(1.0 / TWO_PI) * (dy * inv_r2)) @ weights
    return val, np.stack([gx, gy], axis=-1)


_NBR_2D = (
    ((slice(1, None), slice(None)), (slice(None, -1), slice(None))),
    ((slice(None, -1), slice(None)), (slice(1, None), slice(None))),
    ((slice(None), slice(1, None)), (slice(None), slice(None, -1))),
    ((slice(None), slice(None, -1)), (slice(None), slice(1, None))),
)


def _ghost_continue_2d(grid: np.ndarray, ext_mask: np.ndarray, fill_mask: np.ndarray,
                       n_rings: int = 2, n_harm: int = 16) -> np.ndarray:
    """Smooth zero-normal-derivative ghost-ring continuation into `fill_mask` from `ext_mask`."""
    u = grid.copy()
    if not np.any(fill_mask):
        return u
    known = ext_mask.copy()
    for _ in range(n_rings):
        vsum = np.zeros_like(u)
        cnt = np.zeros_like(u)
        rem = fill_mask & (~known)
        if not np.any(rem):
            break
        for sl_in, sl_ex in _NBR_2D:
            m = rem[sl_in] & known[sl_ex]
            if not np.any(m):
                continue
            vsum[sl_in][m] += u[sl_ex][m]
            cnt[sl_in][m] += 1.0
        filled = rem & (cnt > 0.0)
        if not np.any(filled):
            break
        u[filled] = vsum[filled] / cnt[filled]
        known |= filled

    deep = fill_mask & (~known)
    if np.any(deep):
        last_ring = fill_mask & known
        if np.any(last_ring):
            u[deep] = float(np.mean(u[last_ring]))
        m_in = deep[1:-1, 1:-1]
        if np.any(m_in):
            for _ in range(n_harm):
                nbr = 0.25 * (u[:-2, 1:-1] + u[2:, 1:-1] + u[1:-1, :-2] + u[1:-1, 2:])
                u[1:-1, 1:-1][m_in] = nbr[m_in]
    return u


class CoarseFVM2DPrior:
    """Reusable coarse 2D cut-cell FVM operator for one geometry iterate dD(pi_k)."""

    def __init__(
        self,
        contour: SmoothContour2D,
        *,
        grid_n: int = 48,
        domain_half: float = 1.08,
    ):
        self.grid_n = int(grid_n)
        self.domain_half = float(domain_half)
        self.h = (2.0 * self.domain_half) / (self.grid_n - 1)
        self.contour = contour

        xs = np.linspace(-self.domain_half, self.domain_half, self.grid_n)
        self.gx, self.gy = np.meshgrid(xs, xs)
        pts_all = np.stack([self.gx.ravel(), self.gy.ravel()], axis=-1)
        r_all = np.hypot(pts_all[:, 0], pts_all[:, 1])

        in_disk = r_all < (1.0 - 1e-9)
        in_fish = MplPath(contour.pts).contains_points(pts_all)
        active = in_disk & (~in_fish)

        self.active_mask = active.reshape(self.grid_n, self.grid_n)
        self.in_fish_mask = in_fish.reshape(self.grid_n, self.grid_n)
        self.out_disk_mask = (~in_disk).reshape(self.grid_n, self.grid_n)

        self.idx_map = np.full((self.grid_n, self.grid_n), -1, dtype=np.int32)
        act_iy, act_ix = np.where(self.active_mask)
        self.n_act = len(act_iy)
        self.act_iy = act_iy
        self.act_ix = act_ix
        self.idx_map[act_iy, act_ix] = np.arange(self.n_act, dtype=np.int32)

        # Vectorized neighbor & boundary face assembly
        rows_list, cols_list, vals_list = [], [], []
        diag = np.zeros(self.n_act, dtype=np.float64)

        dir_idx_l, dir_w_l, dir_x_l, dir_y_l = [], [], [], []
        neu_idx_l, neu_mx_l, neu_my_l = [], [], []

        for dix, diy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            ny_i = act_iy + diy
            nx_i = act_ix + dix
            valid = (nx_i >= 0) & (nx_i < self.grid_n) & (ny_i >= 0) & (ny_i < self.grid_n)
            v_k = np.where(valid)[0]
            ny_v = ny_i[v_k]
            nx_v = nx_i[v_k]
            nb = self.idx_map[ny_v, nx_v]

            # Active-to-active interior faces
            is_act = nb >= 0
            if np.any(is_act):
                ka = v_k[is_act]
                nba = nb[is_act]
                np.add.at(diag, ka, 1.0)
                rows_list.append(ka)
                cols_list.append(nba)
                vals_list.append(np.full(len(ka), -1.0, dtype=np.float64))

            # Active-to-outer-Dirichlet faces (Shortley-Weller cut-cell!)
            is_out = (nb < 0) & self.out_disk_mask[ny_v, nx_v]
            if np.any(is_out):
                ko = v_k[is_out]
                px = self.gx[act_iy[ko], act_ix[ko]]
                py = self.gy[act_iy[ko], act_ix[ko]]
                qx = self.gx[ny_v[is_out], nx_v[is_out]]
                qy = self.gy[ny_v[is_out], nx_v[is_out]]
                dx = qx - px
                dy = qy - py
                aa = dx * dx + dy * dy
                bb = 2.0 * (px * dx + py * dy)
                cc = px * px + py * py - 1.0
                disc = np.maximum(0.0, bb * bb - 4.0 * aa * cc)
                t = np.clip((-bb + np.sqrt(disc)) / (2.0 * aa), 0.0, 1.0)
                w = 1.0 / np.maximum(t, 0.25)
                np.add.at(diag, ko, w)
                dir_idx_l.append(ko)
                dir_w_l.append(w)
                dir_x_l.append(px + t * dx)
                dir_y_l.append(py + t * dy)

            # Active-to-fish-Neumann faces
            is_in = (nb < 0) & self.in_fish_mask[ny_v, nx_v]
            if np.any(is_in):
                ki = v_k[is_in]
                px = self.gx[act_iy[ki], act_ix[ki]]
                py = self.gy[act_iy[ki], act_ix[ki]]
                qx = self.gx[ny_v[is_in], nx_v[is_in]]
                qy = self.gy[ny_v[is_in], nx_v[is_in]]
                neu_idx_l.append(ki)
                neu_mx_l.append(0.5 * (px + qx))
                neu_my_l.append(0.5 * (py + qy))

        rows_list.append(np.arange(self.n_act, dtype=np.int32))
        cols_list.append(np.arange(self.n_act, dtype=np.int32))
        vals_list.append(diag)

        A = sparse.csc_matrix(
            (np.concatenate(vals_list), (np.concatenate(rows_list), np.concatenate(cols_list))),
            shape=(self.n_act, self.n_act),
            dtype=np.float64,
        )
        self._lu = splu(A)

        if dir_idx_l:
            self._dir_idx = np.concatenate(dir_idx_l).astype(np.int32)
            self._dir_w = np.concatenate(dir_w_l)
            self._dir_pts = np.stack([np.concatenate(dir_x_l), np.concatenate(dir_y_l)], axis=-1)
        else:
            self._dir_idx = np.zeros(0, dtype=np.int32)
            self._dir_w = np.zeros(0, dtype=np.float64)
            self._dir_pts = np.zeros((0, 2), dtype=np.float64)

        if neu_idx_l:
            self._neu_idx = np.concatenate(neu_idx_l).astype(np.int32)
            mx = np.concatenate(neu_mx_l)
            my = np.concatenate(neu_my_l)
            seg_a = contour.seg_a
            seg_e = contour.seg_b - seg_a
            seg_l2 = np.maximum(np.sum(seg_e * seg_e, axis=1), 1e-18)
            seg_n_omega = -contour.seg_n_obj
            # Vectorized closest-segment projection for all Neumann boundary faces
            dx_s = mx[:, None] - seg_a[None, :, 0]
            dy_s = my[:, None] - seg_a[None, :, 1]
            proj = np.clip((dx_s * seg_e[None, :, 0] + dy_s * seg_e[None, :, 1]) / seg_l2[None, :], 0.0, 1.0)
            cx = seg_a[None, :, 0] + proj * seg_e[None, :, 0]
            cy = seg_a[None, :, 1] + proj * seg_e[None, :, 1]
            j_min = np.argmin((cx - mx[:, None]) ** 2 + (cy - my[:, None]) ** 2, axis=1)
            row_i = np.arange(len(mx))
            self._neu_pts = np.stack([cx[row_i, j_min], cy[row_i, j_min]], axis=-1)
            self._neu_n = seg_n_omega[j_min]
        else:
            self._neu_idx = np.zeros(0, dtype=np.int32)
            self._neu_pts = np.zeros((0, 2), dtype=np.float64)
            self._neu_n = np.zeros((0, 2), dtype=np.float64)

        # Smooth exterior extension matrix outside B_1(0)
        out_iy, out_ix = np.where(self.out_disk_mask)
        self._out_iy = out_iy
        self._out_ix = out_ix
        nt = len(out_iy)
        t_map = np.full((self.grid_n, self.grid_n), -1, dtype=np.int32)
        t_map[out_iy, out_ix] = np.arange(nt, dtype=np.int32)
        er, ec, ev = [], [], []
        lk, la = [], []
        for k in range(nt):
            iy, ix = int(out_iy[k]), int(out_ix[k])
            d_val = 0.0
            for dix, diy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                nx_i, ny_i = ix + dix, iy + diy
                if 0 <= nx_i < self.grid_n and 0 <= ny_i < self.grid_n:
                    nb_a = int(self.idx_map[ny_i, nx_i])
                    if nb_a >= 0:
                        d_val += 1.0
                        lk.append(k)
                        la.append(nb_a)
                    else:
                        nb_t = int(t_map[ny_i, nx_i])
                        if nb_t >= 0:
                            d_val += 1.0
                            er.append(k); ec.append(nb_t); ev.append(-1.0)
            er.append(k); ec.append(k); ev.append(max(d_val, 1.0))
        self._ext_out_lu = splu(sparse.csc_matrix((ev, (er, ec)), shape=(nt, nt), dtype=np.float64))
        self._out_k = np.array(lk, dtype=np.int32)
        self._out_a = np.array(la, dtype=np.int32)

    def _extend_and_fit(self, u_act: np.ndarray, *, lin_grad: tuple[float, float] | None = None) -> Spline2D:
        """Smooth C^1 ghost continuation inside D + smooth harmonic continuation outside B_1 -> Spline2D."""
        grid = np.zeros((self.grid_n, self.grid_n), dtype=np.float64)
        grid[self.act_iy, self.act_ix] = u_act

        # Outside B_1(0): extend residual w = u - a.x harmonically so g_D continues smoothly
        if lin_grad is not None:
            ax, ay = lin_grad
            lin_act = ax * self.gx[self.act_iy, self.act_ix] + ay * self.gy[self.act_iy, self.act_ix]
            w_act = u_act - lin_act
            rhs_out = np.zeros(len(self._out_iy), dtype=np.float64)
            np.add.at(rhs_out, self._out_k, w_act[self._out_a])
            w_out = self._ext_out_lu.solve(rhs_out)
            lin_out = ax * self.gx[self._out_iy, self._out_ix] + ay * self.gy[self._out_iy, self._out_ix]
            grid[self._out_iy, self._out_ix] = w_out + lin_out
        else:
            rhs_out = np.zeros(len(self._out_iy), dtype=np.float64)
            np.add.at(rhs_out, self._out_k, u_act[self._out_a])
            grid[self._out_iy, self._out_ix] = self._ext_out_lu.solve(rhs_out)

        # Inside fish D: smooth zero-flux ghost-ring continuation + harmonic smoothing
        grid = _ghost_continue_2d(grid, self.active_mask, self.in_fish_mask, n_rings=2, n_harm=20)
        return fit_cubic_bspline_2d(grid, self.domain_half)

    def solve_primal(self, dir_vec: tuple[float, float]) -> Spline2D:
        """Solve coarse FVM primal u (u = dir_vec . x on dB_1, d_n u = 0 on dD) -> Spline2D."""
        rhs = np.zeros(self.n_act, dtype=np.float64)
        if len(self._dir_idx) > 0:
            g_dir = dir_vec[0] * self._dir_pts[:, 0] + dir_vec[1] * self._dir_pts[:, 1]
            np.add.at(rhs, self._dir_idx, self._dir_w * g_dir)
        u_act = self._lu.solve(rhs)
        return self._extend_and_fit(u_act, lin_grad=dir_vec)

    def solve_adjoint_reg(self, probes: np.ndarray, weights: np.ndarray) -> Spline2D:
        """Solve coarse FVM regular adjoint lambda_reg (lambda = lambda_free + lambda_reg) -> Spline2D."""
        rhs = np.zeros(self.n_act, dtype=np.float64)
        if len(self._dir_idx) > 0:
            lf_dir, _ = eval_free_space_potential_and_grad(self._dir_pts, probes, weights)
            np.add.at(rhs, self._dir_idx, self._dir_w * (-lf_dir))
        if len(self._neu_idx) > 0:
            _, glf_neu = eval_free_space_potential_and_grad(self._neu_pts, probes, weights)
            h_reg = -(glf_neu[:, 0] * self._neu_n[:, 0] + glf_neu[:, 1] * self._neu_n[:, 1])
            np.add.at(rhs, self._neu_idx, self.h * h_reg)
        lam_act = self._lu.solve(rhs)
        return self._extend_and_fit(lam_act, lin_grad=None)


if __name__ == "__main__":
    from time import perf_counter
    from .fish_geometry import build_fish_3dof, ring_probes
    from .bem_reference import solve_bem_2d

    c = build_fish_3dof(0.20, 0.20, 0.71, n_seg=128)
    probes = ring_probes(19, 0.80)
    t0 = perf_counter()
    fvm = CoarseFVM2DPrior(c, grid_n=48)
    t1 = perf_counter()
    sp_u = fvm.solve_primal((1.0, 0.0))
    t2 = perf_counter()
    e_dummy = np.sin(np.linspace(0, 6.0, 19)) * 0.01
    sp_l = fvm.solve_adjoint_reg(probes, e_dummy)
    t3 = perf_counter()
    print(f"FVM 48x48 timing: build={(t1-t0)*1e3:.2f} ms, primal={(t2-t1)*1e3:.2f} ms, adjoint={(t3-t2)*1e3:.2f} ms")
    u_bem = solve_bem_2d(c, (1.0, 0.0)).eval_u(probes)
    u_sp, _, lap_p = eval_bspline_2d_np(sp_u, probes)
    _, g_bd, lap_bd = eval_bspline_2d_np(sp_u, c.midpoints + 0.01 * c.mid_n_obj)
    dn_bd = np.abs(g_bd[:, 0] * c.mid_n_obj[:, 0] + g_bd[:, 1] * c.mid_n_obj[:, 1])
    print(f"FVM 48x48 vs BEM at probes: max|err|={np.max(np.abs(u_sp - u_bem)):.4e}, rel L2={np.linalg.norm(u_sp - u_bem)/np.linalg.norm(u_bem):.4%}")
    print(f"FVM 48x48 near dD: mean|d_n|={dn_bd.mean():.4f}, mean|Lap_u|={np.mean(np.abs(lap_bd)):.2f}, max|Lap_u|={np.max(np.abs(lap_bd)):.2f}")
