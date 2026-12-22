"""Independent body-fitted 3D Q1 hexahedral FEM forward oracle for V100 copper heatsinks.

Solves exact steady-state 3D linear heat conduction in the sculpted copper domain
    Omega_H = {(x, y, z) : x in [0, Lx], y in [0, Ly], 0 <= z <= H(x, y)}
with exact boundary conditions:
    -k_Cu * Delta theta = 0                     in Omega_H
     k_Cu * d_n theta   = q''_V100(x, y)        on z = 0  (bottom chiplet interface)
            d_n theta   = 0                     on x = 0, Lx and y = 0, Ly  (adiabatic walls)
     k_Cu * d_n theta + h_top * theta = 0       on z = H(x, y)  (moving top Robin surface)
where theta = T - T_amb (K).

Uses exact sigma-coordinate body-fitted Q1 hexahedra z(x, y, xi) = xi * H(x, y),
2x2x2 volume Gauss quadrature, 3x3 top-surface Robin Gauss quadrature with exact
surface area Jacobian sqrt(1 + H_x^2 + H_y^2), and exact closed-form integration
of rectangular V100 heat-flux macros against Q1 bottom hat functions.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import time

import numpy as np
from scipy import sparse
from scipy.interpolate import RegularGridInterpolator
from scipy.sparse.linalg import cg

from .v100_floorplan import (
    H_TOP,
    K_CU,
    SPREADER_LX,
    SPREADER_LY,
    T_AMB,
    PowerMacro,
    active_region_mask,
    get_v100_macros,
)


@dataclass(frozen=True)
class HeatsinkSpec:
    """Physical and geometric specification for the V100 copper heatsink problem."""

    lx: float = SPREADER_LX     # 0.060 m (60 mm)
    ly: float = SPREADER_LY     # 0.060 m (60 mm)
    h0: float = 0.010           # 0.010 m (10 mm) mean copper height -> fixed volume V0 = lx*ly*h0
    h_min: float = 0.002        # 0.002 m (2 mm) minimum base thickness
    h_max: float = 0.024        # 0.024 m (24 mm) maximum fin height
    k_cu: float = K_CU          # 400.0 W/(m*K)
    h_top: float = H_TOP        # 2000.0 W/(m^2*K)
    t_amb: float = T_AMB        # 318.15 K (45.0 C)
    lse_tau: float = 1.0        # LSE smoothing temperature (K)

    @property
    def mu_top(self) -> float:
        return self.h_top / self.k_cu

    @property
    def target_volume(self) -> float:
        return self.lx * self.ly * self.h0

    @property
    def biot_length(self) -> float:
        return self.mu_top * max(self.lx, self.ly)

    @property
    def biot_height(self) -> float:
        return self.mu_top * self.h0

    def macros(self) -> list[PowerMacro]:
        return get_v100_macros(self.lx, self.ly)


@dataclass(frozen=True)
class FEMSolution:
    """Body-fitted 3D Q1 FEM solution on (nx+1, ny+1, nz+1) nodes."""

    spec: HeatsinkSpec
    nx: int
    ny: int
    nz: int
    x_nodes: np.ndarray        # (nx+1,)
    y_nodes: np.ndarray        # (ny+1,)
    xi_nodes: np.ndarray       # (nz+1,) in [0, 1]
    h_nodes: np.ndarray        # (nx+1, ny+1)
    theta: np.ndarray          # (nx+1, ny+1, nz+1) shifted temperature T - T_amb [K]
    power_in_w: float
    power_out_w: float
    top_area_m2: float
    volume_m3: float
    rel_residual: float
    cg_iters: int
    elapsed_s: float

    @property
    def theta_bot(self) -> np.ndarray:
        """Bottom-face shifted temperature (nx+1, ny+1) [K]."""
        return self.theta[:, :, 0]

    @property
    def theta_top(self) -> np.ndarray:
        """Top-face shifted temperature (nx+1, ny+1) [K]."""
        return self.theta[:, :, -1]

    @property
    def t_bot_k(self) -> np.ndarray:
        return self.theta_bot + self.spec.t_amb

    @property
    def t_bot_c(self) -> np.ndarray:
        return self.t_bot_k - 273.15

    def active_metrics(self, tau: float | None = None, mask_mode: str = "chiplets") -> dict[str, float]:
        """Compute active-chiplet hotspot metrics on bottom face (area-weighted LSE & true T_max)."""
        tau_v = float(self.spec.lse_tau if tau is None else tau)
        xx, yy = np.meshgrid(self.x_nodes, self.y_nodes, indexing="ij")
        mask = active_region_mask(xx, yy, self.spec.lx, self.spec.ly, mode=mask_mode)
        # Trapezoidal nodal area weights
        wx = np.ones(self.nx + 1, dtype=np.float64)
        wx[0] = wx[-1] = 0.5
        wx *= self.spec.lx / self.nx
        wy = np.ones(self.ny + 1, dtype=np.float64)
        wy[0] = wy[-1] = 0.5
        wy *= self.spec.ly / self.ny
        w_area = wx[:, None] * wy[None, :]
        w_act = w_area[mask]
        w_norm = w_act / np.sum(w_act)

        th_act = self.theta_bot[mask]
        th_max = float(np.max(th_act))
        th_mean = float(np.sum(w_norm * th_act))
        # Exact numerically stable area-weighted LSE: tau * log( sum w_i exp(theta_i / tau) )
        shifted = (th_act - th_max) / tau_v
        lse_th = th_max + tau_v * float(np.log(np.sum(w_norm * np.exp(shifted))))
        return {
            "theta_max_k": th_max,
            "theta_lse_k": lse_th,
            "theta_mean_k": th_mean,
            "t_max_k": th_max + self.spec.t_amb,
            "t_max_c": th_max + self.spec.t_amb - 273.15,
            "t_lse_k": lse_th + self.spec.t_amb,
            "t_lse_c": lse_th + self.spec.t_amb - 273.15,
            "t_mean_k": th_mean + self.spec.t_amb,
            "t_mean_c": th_mean + self.spec.t_amb - 273.15,
            "top_area_ratio": self.top_area_m2 / (self.spec.lx * self.spec.ly),
            "volume_ratio": self.volume_m3 / self.spec.target_volume,
            "energy_err_w": abs(self.power_out_w - self.power_in_w),
        }

    def eval_points(self, points: np.ndarray) -> np.ndarray:
        """Evaluate theta(x, y, z) by mapping (x, y, z) -> (x, y, z / H(x, y)) and trilinear interp."""
        pts = np.atleast_2d(np.asarray(points, dtype=np.float64))
        x = np.clip(pts[:, 0], 0.0, self.spec.lx)
        y = np.clip(pts[:, 1], 0.0, self.spec.ly)
        h_interp = RegularGridInterpolator(
            (self.x_nodes, self.y_nodes), self.h_nodes, method="linear", bounds_error=False, fill_value=None
        )
        h_xy = h_interp(np.column_stack([x, y]))
        xi = np.clip(pts[:, 2] / np.maximum(h_xy, 1e-12), 0.0, 1.0)
        th_interp = RegularGridInterpolator(
            (self.x_nodes, self.y_nodes, self.xi_nodes),
            self.theta,
            method="linear",
            bounds_error=False,
            fill_value=None,
        )
        return th_interp(np.column_stack([x, y, xi]))


def _integrate_hat_1d(nodes: np.ndarray, a: float, b: float) -> np.ndarray:
    """Exact integral of each 1D piecewise-linear hat function phi_i(x) over [a, b]."""
    x = np.asarray(nodes, dtype=np.float64)
    n = len(x)
    out = np.zeros(n, dtype=np.float64)
    if b <= a:
        return out
    for e in range(n - 1):
        xl, xr = x[e], x[e + 1]
        lo = max(xl, a)
        hi = min(xr, b)
        if hi <= lo:
            continue
        dx = xr - xl
        # On [xl, xr]: phi_e(x) = (xr - x)/dx, phi_{e+1}(x) = (x - xl)/dx
        # Integral of linear function over [lo, hi] = (hi - lo) * val(midpoint)
        mid = 0.5 * (lo + hi)
        length = hi - lo
        out[e] += length * (xr - mid) / dx
        out[e + 1] += length * (mid - xl) / dx
    return out


def assemble_bottom_macro_load(
    x_nodes: np.ndarray,
    y_nodes: np.ndarray,
    macros: list[PowerMacro],
) -> np.ndarray:
    """Exact nodal load vector b_bot[i, j] = int q''(x,y) phi_i(x) phi_j(y) dx dy [W]."""
    load = np.zeros((len(x_nodes), len(y_nodes)), dtype=np.float64)
    for m in macros:
        ix = _integrate_hat_1d(x_nodes, m.x0, m.x1)
        iy = _integrate_hat_1d(y_nodes, m.y0, m.y1)
        load += m.heat_flux * np.outer(ix, iy)
    return load


def _q1_hex_reference() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return 2x2x2 Gauss points, shape values (8,8), and reference gradients (8,8,3)."""
    gp = 1.0 / math.sqrt(3.0)
    # 8 local nodes in (ix, iy, iz) in {-1, +1}^3
    signs = np.array(
        [
            [-1, -1, -1],
            [+1, -1, -1],
            [-1, +1, -1],
            [+1, +1, -1],
            [-1, -1, +1],
            [+1, -1, +1],
            [-1, +1, +1],
            [+1, +1, +1],
        ],
        dtype=np.float64,
    )
    qpts = signs * gp  # (8, 3)
    # N[q, a] = 1/8 * prod(1 + s_a * q)
    sx, sy, sz = signs[:, 0], signs[:, 1], signs[:, 2]
    qx, qy, qz = qpts[:, 0:1], qpts[:, 1:2], qpts[:, 2:3]
    px = 1.0 + qx * sx[None, :]
    py = 1.0 + qy * sy[None, :]
    pz = 1.0 + qz * sz[None, :]
    N = 0.125 * px * py * pz
    dN_dx = 0.125 * sx[None, :] * py * pz
    dN_dy = 0.125 * px * sy[None, :] * pz
    dN_dz = 0.125 * px * py * sz[None, :]
    dN = np.stack([dN_dx, dN_dy, dN_dz], axis=-1)  # (8, 8, 3)
    return signs, qpts, N, dN


def _q1_quad_reference(n_gauss: int = 3) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return n_gauss x n_gauss 2D Gauss weights, shape vals (Q,4), dN/dxhat (Q,4), dN/dyhat (Q,4)."""
    pts1d, wts1d = np.polynomial.legendre.leggauss(n_gauss)
    gx, gy = np.meshgrid(pts1d, pts1d, indexing="ij")
    wx, wy = np.meshgrid(wts1d, wts1d, indexing="ij")
    qx = gx.ravel()[:, None]
    qy = gy.ravel()[:, None]
    w = (wx * wy).ravel()
    sx = np.array([-1.0, +1.0, -1.0, +1.0])[None, :]
    sy = np.array([-1.0, -1.0, +1.0, +1.0])[None, :]
    N = 0.25 * (1.0 + qx * sx) * (1.0 + qy * sy)
    dNx = 0.25 * sx * (1.0 + qy * sy)
    dNy = 0.25 * (1.0 + qx * sx) * sy
    return w, N, dNx, dNy


def solve_fem_heatsink(
    h_fn,
    spec: HeatsinkSpec = HeatsinkSpec(),
    *,
    nx: int = 48,
    ny: int = 48,
    nz: int = 16,
    macros: list[PowerMacro] | None = None,
    bottom_flux_nodal: np.ndarray | None = None,
    rtol: float = 1e-11,
    maxiter: int = 6000,
    use_spsolve: bool = False,
) -> FEMSolution:
    """Solve the body-fitted 3D Q1 FEM heat-conduction BVP for height field h_fn(x, y).

    h_fn may be a callable h_fn(x_grid, y_grid) -> (nx+1, ny+1) ndarray, OR a precomputed
    (nx+1, ny+1) ndarray matching the nodal grid.
    """
    t0 = time.perf_counter()
    x_nodes = np.linspace(0.0, spec.lx, nx + 1, dtype=np.float64)
    y_nodes = np.linspace(0.0, spec.ly, ny + 1, dtype=np.float64)
    xi_nodes = np.linspace(0.0, 1.0, nz + 1, dtype=np.float64)

    if callable(h_fn):
        xx, yy = np.meshgrid(x_nodes, y_nodes, indexing="ij")
        h_nodes = np.asarray(h_fn(xx, yy), dtype=np.float64)
    else:
        h_nodes = np.asarray(h_fn, dtype=np.float64)
    if h_nodes.shape != (nx + 1, ny + 1):
        raise ValueError(f"Expected h_nodes shape {(nx + 1, ny + 1)}, got {h_nodes.shape}")
    if np.any(h_nodes <= 0.0) or not np.isfinite(h_nodes).all():
        raise ValueError("Height field h_nodes must be strictly positive and finite")

    dx = spec.lx / nx
    dy = spec.ly / ny
    dxi = 1.0 / nz
    a_jac = 0.5 * dx
    b_jac = 0.5 * dy

    # 2D quad corner heights H00, H10, H01, H11 for all (nx, ny) columns -> shape (Ncol, 4)
    h00 = h_nodes[:-1, :-1].ravel()
    h10 = h_nodes[1:, :-1].ravel()
    h01 = h_nodes[:-1, 1:].ravel()
    h11 = h_nodes[1:, 1:].ravel()
    h_quad = np.stack([h00, h10, h01, h11], axis=1)  # (Ncol, 4)
    n_col = nx * ny

    # Exact copper volume of the piecewise-bilinear surface H(x,y)
    volume_m3 = float(np.sum(h_quad.mean(axis=1)) * dx * dy)

    # Assemble 3D volume stiffness Ke for all (nx * ny * nz) elements in vectorized form
    _, qpts, _, dN_ref = _q1_hex_reference()  # dN_ref: (8, 8, 3)
    # Evaluate H, dH/dxhat, dH/dyhat at the 4 unique (qx, qy) Gauss positions
    # Note: in _q1_hex_reference, q = 0..3 have qz = -gp, q = 4..7 have qz = +gp with identical (qx, qy)
    qx4 = qpts[:4, 0:1]
    qy4 = qpts[:4, 1:2]
    sx4 = np.array([-1.0, +1.0, -1.0, +1.0])[None, :]
    sy4 = np.array([-1.0, -1.0, +1.0, +1.0])[None, :]
    N2d = 0.25 * (1.0 + qx4 * sx4) * (1.0 + qy4 * sy4)       # (4, 4)
    dN2d_x = 0.25 * sx4 * (1.0 + qy4 * sy4)                  # (4, 4)
    dN2d_y = 0.25 * (1.0 + qx4 * sx4) * sy4                  # (4, 4)

    H_gp4 = h_quad @ N2d.T       # (Ncol, 4)
    dHx_gp4 = h_quad @ dN2d_x.T  # (Ncol, 4)
    dHy_gp4 = h_quad @ dN2d_y.T  # (Ncol, 4)

    # Tile over the two z Gauss planes (q=0..3 and q=4..7) -> (Ncol, 8)
    H_gp8 = np.concatenate([H_gp4, H_gp4], axis=1)
    dHx_gp8 = np.concatenate([dHx_gp4, dHx_gp4], axis=1)
    dHy_gp8 = np.concatenate([dHy_gp4, dHy_gp4], axis=1)

    # Node global indices: idx(i, j, k) = (i * (ny+1) + j) * (nz+1) + k
    n_x1, n_y1, n_z1 = nx + 1, ny + 1, nz + 1
    n_dofs = n_x1 * n_y1 * n_z1
    grid_idx = np.arange(n_dofs, dtype=np.int32).reshape(n_x1, n_y1, n_z1)

    # Accumulate stiffness directly into CSR-friendly COO chunks per z-layer (low peak memory)
    rows_list: list[np.ndarray] = []
    cols_list: list[np.ndarray] = []
    vals_list: list[np.ndarray] = []

    inv_a = 1.0 / a_jac
    inv_b = 1.0 / b_jac
    ab = a_jac * b_jac
    e_fac = 0.5 * dxi  # dz/dzhat = 0.5 * dxi * H

    # Precompute local (8, 8) index pairs
    la, lb = np.meshgrid(np.arange(8), np.arange(8), indexing="ij")
    la_flat = la.ravel()
    lb_flat = lb.ravel()

    # For each k-layer, xi(q) = xi_k + 0.5 * dxi * (1 + qz)
    qz8 = qpts[:, 2]  # (8,)
    dN_rx = dN_ref[:, :, 0]  # (8, 8) [q, a]
    dN_ry = dN_ref[:, :, 1]
    dN_rz = dN_ref[:, :, 2]

    for k in range(nz):
        xi_q = xi_nodes[k] + 0.5 * dxi * (1.0 + qz8)  # (8,)
        # e_jac = e_fac * H_gp8 -> (Ncol, 8)
        e_jac = e_fac * H_gp8
        inv_e = 1.0 / e_jac
        detJ = ab * e_jac  # (Ncol, 8)
        c_jac = dHx_gp8 * xi_q[None, :]  # (Ncol, 8)
        d_jac = dHy_gp8 * xi_q[None, :]  # (Ncol, 8)

        # Physical gradients per (Ncol, q=8, a=8)
        # gz = inv_e * dN_rz
        # gx = inv_a * dN_rx - (c_jac * inv_a * inv_e) * dN_rz
        # gy = inv_b * dN_ry - (d_jac * inv_b * inv_e) * dN_rz
        c_ae = c_jac * (inv_a * inv_e)
        d_be = d_jac * (inv_b * inv_e)
        gz = inv_e[:, :, None] * dN_rz[None, :, :]
        gx = inv_a * dN_rx[None, :, :] - c_ae[:, :, None] * dN_rz[None, :, :]
        gy = inv_b * dN_ry[None, :, :] - d_be[:, :, None] * dN_rz[None, :, :]

        wt = spec.k_cu * detJ  # (Ncol, 8) (Gauss weights are 1.0 on 2x2x2)
        # Ke[col, a, b] = sum_q wt[col, q] * (gx_a*gx_b + gy_a*gy_b + gz_a*gz_b)
        Ke = (
            np.einsum("eq,eqa,eqb->eab", wt, gx, gx)
            + np.einsum("eq,eqa,eqb->eab", wt, gy, gy)
            + np.einsum("eq,eqa,eqb->eab", wt, gz, gz)
        )  # (Ncol, 8, 8)

        # Element global node IDs (Ncol, 8) matching signs order
        enodes = np.stack(
            [
                grid_idx[:-1, :-1, k].ravel(),
                grid_idx[1:, :-1, k].ravel(),
                grid_idx[:-1, 1:, k].ravel(),
                grid_idx[1:, 1:, k].ravel(),
                grid_idx[:-1, :-1, k + 1].ravel(),
                grid_idx[1:, :-1, k + 1].ravel(),
                grid_idx[:-1, 1:, k + 1].ravel(),
                grid_idx[1:, 1:, k + 1].ravel(),
            ],
            axis=1,
        )  # (Ncol, 8)
        rows_list.append(enodes[:, la_flat].ravel())
        cols_list.append(enodes[:, lb_flat].ravel())
        vals_list.append(Ke.reshape(n_col, 64).ravel())

    # Assemble top Robin boundary mass matrix on k = nz with 3x3 Gauss quadrature
    w2d, Ntop, dNtop_x, dNtop_y = _q1_quad_reference(n_gauss=3)
    Hx_top = (h_quad @ dNtop_x.T) * inv_a  # (Ncol, 9)
    Hy_top = (h_quad @ dNtop_y.T) * inv_b  # (Ncol, 9)
    dS_jac = np.sqrt(1.0 + Hx_top * Hx_top + Hy_top * Hy_top) * ab  # (Ncol, 9)
    top_area_m2 = float(np.sum(dS_jac * w2d[None, :]))
    wt_top = spec.h_top * dS_jac * w2d[None, :]  # (Ncol, 9)
    Me_top = np.einsum("eq,qa,qb->eab", wt_top, Ntop, Ntop)  # (Ncol, 4, 4)

    top_nodes = np.stack(
        [
            grid_idx[:-1, :-1, nz].ravel(),
            grid_idx[1:, :-1, nz].ravel(),
            grid_idx[:-1, 1:, nz].ravel(),
            grid_idx[1:, 1:, nz].ravel(),
        ],
        axis=1,
    )  # (Ncol, 4)
    ta, tb = np.meshgrid(np.arange(4), np.arange(4), indexing="ij")
    rows_list.append(top_nodes[:, ta.ravel()].ravel())
    cols_list.append(top_nodes[:, tb.ravel()].ravel())
    vals_list.append(Me_top.reshape(n_col, 16).ravel())

    A = sparse.coo_matrix(
        (np.concatenate(vals_list), (np.concatenate(rows_list), np.concatenate(cols_list))),
        shape=(n_dofs, n_dofs),
    ).tocsr()
    A.sum_duplicates()

    # Right-hand side (bottom Neumann heat flux)
    rhs = np.zeros((n_x1, n_y1, n_z1), dtype=np.float64)
    if bottom_flux_nodal is not None:
        bf = np.asarray(bottom_flux_nodal, dtype=np.float64)
        if bf.shape != (n_x1, n_y1):
            raise ValueError(f"Expected bottom_flux_nodal shape {(n_x1, n_y1)}, got {bf.shape}")
        rhs[:, :, 0] = bf
    else:
        macs = spec.macros() if macros is None else macros
        rhs[:, :, 0] = assemble_bottom_macro_load(x_nodes, y_nodes, macs)
    b = rhs.ravel()
    power_in_w = float(np.sum(b))

    if use_spsolve:
        u_flat = sparse.linalg.spsolve(A, b)
        iters = 0
    else:
        inv_diag = 1.0 / A.diagonal()
        M = sparse.linalg.LinearOperator((n_dofs, n_dofs), matvec=lambda v: inv_diag * v, dtype=np.float64)
        iters = 0

        def _cb(_xk: np.ndarray) -> None:
            nonlocal iters
            iters += 1

        u_flat, info = cg(A, b, rtol=rtol, atol=0.0, maxiter=maxiter, M=M, callback=_cb)
        if info != 0:
            raise RuntimeError(f"3D FEM CG solver did not converge (info={info}, iters={iters})")

    rel_res = float(np.linalg.norm(A @ u_flat - b) / max(1e-30, np.linalg.norm(b)))
    theta = u_flat.reshape(n_x1, n_y1, n_z1)

    # Verify global energy balance: int_{Gamma_top} h_top * theta dS
    th_top_quad = np.stack(
        [
            theta[:-1, :-1, nz].ravel(),
            theta[1:, :-1, nz].ravel(),
            theta[:-1, 1:, nz].ravel(),
            theta[1:, 1:, nz].ravel(),
        ],
        axis=1,
    )
    th_top_gp = th_top_quad @ Ntop.T  # (Ncol, 9)
    power_out_w = float(np.sum(wt_top * th_top_gp))

    elapsed = time.perf_counter() - t0
    return FEMSolution(
        spec=spec,
        nx=nx,
        ny=ny,
        nz=nz,
        x_nodes=x_nodes,
        y_nodes=y_nodes,
        xi_nodes=xi_nodes,
        h_nodes=h_nodes,
        theta=theta,
        power_in_w=power_in_w,
        power_out_w=power_out_w,
        top_area_m2=top_area_m2,
        volume_m3=volume_m3,
        rel_residual=rel_res,
        cg_iters=iters,
        elapsed_s=elapsed,
    )
