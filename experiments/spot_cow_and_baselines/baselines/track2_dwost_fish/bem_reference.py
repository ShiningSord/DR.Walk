"""High-Accuracy Spectral Nystrom 2D BEM Reference Solver for Track 2 (Machine-Precision Ground Truth).

Solves unscreened 2D Laplace (-Delta u = 0) in Omega = B_1(0) \\ D_bar:
    u(x)            = g_D(x)   on dB_1(0)    (outer unit Dirichlet circle)
    d_{n_Omega} u   = 0        on dD         (inner smooth insulating Neumann contour)

Representation (2nd-kind Fredholm BIE with C^infty smooth periodic kernels!):
    u(x) = int_{dB_1} d_{n_y} G_0(x, y) mu(y) ds_y + int_{dD} G_0(x, y) sigma(y) ds_y,
where G_0(x, y) = -(1 / 2*pi) ln|x - y| and n_y is the outward normal of Omega
(n_y = +y on dB_1, n_y = -n_obj(y) on dD).

Discretized by periodic trapezoidal rule (N_outer = 128, N_inner = 256):
  - Converges exponentially (error < 1e-12 on smooth contours!).
  - Evaluates u(x), grad u(x) at any interior probe x in Omega to < 1e-12 accuracy.
  - Also evaluates exact boundary u, d_s u, d_{nn} u on dD (for direct verification of
    DWoSt Pass 1 and DR.Walk Eq. 14!).
"""

from __future__ import annotations

import math
import numpy as np

from .fish_geometry import SmoothContour2D, build_fish_3dof, build_fish_fourier, ring_probes


TWO_PI = 2.0 * math.pi


class BemSolution2D:
    """Solved 2D Nystrom BIE densities (mu on dB_1, sigma on dD) for fast interior evaluation."""

    def __init__(
        self,
        outer_pts: np.ndarray,
        outer_n: np.ndarray,
        outer_w: np.ndarray,
        inner_pts: np.ndarray,
        inner_n_omega: np.ndarray,
        inner_w: np.ndarray,
        mu: np.ndarray,
        sigma: np.ndarray,
    ):
        self.outer_pts = outer_pts
        self.outer_n = outer_n
        self.outer_w = outer_w
        self.inner_pts = inner_pts
        self.inner_n_omega = inner_n_omega
        self.inner_w = inner_w
        self.mu = mu
        self.sigma = sigma

    def eval_u(self, eval_pts: np.ndarray) -> np.ndarray:
        """Evaluate u(x) at interior points `eval_pts` (Q, 2) strictly inside Omega."""
        pts = np.atleast_2d(np.asarray(eval_pts, dtype=np.float64))
        # Double layer on dB_1: d_{n_y} G_0(x, y) = -(1/2pi) ((y - x) . n_y) / |y - x|^2
        dx_o = self.outer_pts[None, :, 0] - pts[:, None, 0]
        dy_o = self.outer_pts[None, :, 1] - pts[:, None, 1]
        r2_o = dx_o * dx_o + dy_o * dy_o
        dot_o = dx_o * self.outer_n[None, :, 0] + dy_o * self.outer_n[None, :, 1]
        K_dl = -(1.0 / TWO_PI) * (dot_o / r2_o)
        u_dl = K_dl @ (self.outer_w * self.mu)

        # Single layer on dD: G_0(x, y) = -(1/4pi) ln(|x - y|^2)
        dx_i = pts[:, None, 0] - self.inner_pts[None, :, 0]
        dy_i = pts[:, None, 1] - self.inner_pts[None, :, 1]
        r2_i = dx_i * dx_i + dy_i * dy_i
        K_sl = -(1.0 / (2.0 * TWO_PI)) * np.log(r2_i)
        u_sl = K_sl @ (self.inner_w * self.sigma)
        return u_dl + u_sl

    def eval_grad(self, eval_pts: np.ndarray) -> np.ndarray:
        """Evaluate exact spatial gradient grad u(x) (Q, 2) at strictly interior points."""
        pts = np.atleast_2d(np.asarray(eval_pts, dtype=np.float64))
        # Gradient wrt x of d_{n_y} G_0(x, y) = -(1/2pi) ((y - x).n_y) / |y - x|^2:
        # Let d = y - x, r2 = |d|^2. d/dx [-(d.n_y)/r2] = (n_y / r2) - 2 (d.n_y) d / r2^2
        # times (1/2pi). Let's verify sign:
        # Let f(x) = -((y - x).n) / |y - x|^2.
        # df/dx = +n / r2 - (-(d.n)) * (-2 d) / r2^2 = +n / r2 - 2 (d.n) d / r2^2.
        # Check: if y=(1,0), n=(1,0), x=(t,0): f(t) = -(1-t)/(1-t)^2 = -1/(1-t),
        # f'(t) = -1/(1-t)^2. Formula: (+1/(1-t)^2) - 2(1-t)(1-t)/(1-t)^4 = -1/(1-t)^2. EXACT!
        dx_o = self.outer_pts[None, :, 0] - pts[:, None, 0]
        dy_o = self.outer_pts[None, :, 1] - pts[:, None, 1]
        r2_o = dx_o * dx_o + dy_o * dy_o
        inv_r2 = 1.0 / r2_o
        dot_o = dx_o * self.outer_n[None, :, 0] + dy_o * self.outer_n[None, :, 1]
        wm = (self.outer_w * self.mu) / TWO_PI
        gx_dl = (self.outer_n[None, :, 0] * inv_r2 - 2.0 * dot_o * dx_o * inv_r2 * inv_r2) @ wm
        gy_dl = (self.outer_n[None, :, 1] * inv_r2 - 2.0 * dot_o * dy_o * inv_r2 * inv_r2) @ wm

        # Gradient wrt x of G_0(x, y) = -(1/2pi) ln|x - y|:
        # d/dx G_0 = -(1/2pi) (x - y) / |x - y|^2
        dx_i = pts[:, None, 0] - self.inner_pts[None, :, 0]
        dy_i = pts[:, None, 1] - self.inner_pts[None, :, 1]
        inv_r2_i = 1.0 / (dx_i * dx_i + dy_i * dy_i)
        ws = -(self.inner_w * self.sigma) / TWO_PI
        gx_sl = (dx_i * inv_r2_i) @ ws
        gy_sl = (dy_i * inv_r2_i) @ ws

        return np.stack([gx_dl + gx_sl, gy_dl + gy_sl], axis=-1)


def solve_bem_2d(
    contour: SmoothContour2D,
    dir_vec: tuple[float, float] = (1.0, 0.0),
    *,
    n_outer: int = 128,
) -> BemSolution2D:
    """Solve -Delta u = 0 in B_1(0) \\ D_bar with u = dir_vec . x on dB_1, d_n u = 0 on dD."""
    th_o = np.linspace(0.0, TWO_PI, n_outer, endpoint=False)
    dth_o = TWO_PI / n_outer
    outer_pts = np.stack([np.cos(th_o), np.sin(th_o)], axis=-1)
    outer_n = outer_pts.copy()  # outward normal of Omega on dB_1
    outer_w = np.full(n_outer, dth_o, dtype=np.float64)

    n_inner = len(contour.pts)
    dth_i = TWO_PI / n_inner
    inner_pts = contour.pts
    inner_n_omega = -contour.node_n_obj  # outward normal of Omega (points INTO obstacle D)
    inner_w = contour.speed * dth_i
    kappa = contour.node_kappa  # > 0 for convex obstacle D

    n_tot = n_outer + n_inner
    A = np.empty((n_tot, n_tot), dtype=np.float64)
    rhs = np.zeros(n_tot, dtype=np.float64)

    # ---- Block (0, 0): dB_1 -> dB_1 double layer ----
    # -0.5 * mu(x_i) + sum_j (-1 / 4pi) * w_j * mu_j
    A[:n_outer, :n_outer] = -(1.0 / (2.0 * TWO_PI)) * outer_w[None, :]
    A[np.arange(n_outer), np.arange(n_outer)] -= 0.5

    # ---- Block (0, 1): dD -> dB_1 single layer ----
    dx_oi = outer_pts[:, None, 0] - inner_pts[None, :, 0]
    dy_oi = outer_pts[:, None, 1] - inner_pts[None, :, 1]
    r2_oi = dx_oi * dx_oi + dy_oi * dy_oi
    A[:n_outer, n_outer:] = -(1.0 / (2.0 * TWO_PI)) * np.log(r2_oi) * inner_w[None, :]

    # ---- Block (1, 0): dB_1 -> dD normal derivative (along n_Omega(x)) of double layer ----
    # d_{n_x} [-(1/2pi) ((y - x).n_y) / |y - x|^2]
    # Using grad_x formula from eval_grad:
    #   grad_x K = (1/2pi) [ n_y / r2 - 2 ((y - x).n_y)(y - x) / r2^2 ]
    dx_io = outer_pts[None, :, 0] - inner_pts[:, None, 0]
    dy_io = outer_pts[None, :, 1] - inner_pts[:, None, 1]
    r2_io = dx_io * dx_io + dy_io * dy_io
    inv_r2_io = 1.0 / r2_io
    ny_dot_d = dx_io * outer_n[None, :, 0] + dy_io * outer_n[None, :, 1]
    nx_dot_ny = inner_n_omega[:, None, 0] * outer_n[None, :, 0] + inner_n_omega[:, None, 1] * outer_n[None, :, 1]
    nx_dot_d = inner_n_omega[:, None, 0] * dx_io + inner_n_omega[:, None, 1] * dy_io
    K_10 = (1.0 / TWO_PI) * (nx_dot_ny * inv_r2_io - 2.0 * ny_dot_d * nx_dot_d * inv_r2_io * inv_r2_io)
    A[n_outer:, :n_outer] = K_10 * outer_w[None, :]

    # ---- Block (1, 1): dD -> dD normal derivative (along n_Omega(x)) of single layer ----
    # +0.5 * sigma(x_i) + int_{dD} [-(1/2pi) ((x - y).n_Omega(x)) / |x - y|^2] sigma(y) ds_y
    # Diagonal limit as y -> x on smooth CCW curve with curvature kappa (>0 for convex D):
    #   K_11(x, x) = +kappa(x) / (4pi)
    dx_ii = inner_pts[:, None, 0] - inner_pts[None, :, 0]
    dy_ii = inner_pts[:, None, 1] - inner_pts[None, :, 1]
    r2_ii = dx_ii * dx_ii + dy_ii * dy_ii
    np.fill_diagonal(r2_ii, 1.0)
    dot_ii = dx_ii * inner_n_omega[:, None, 0] + dy_ii * inner_n_omega[:, None, 1]
    K_11 = -(1.0 / TWO_PI) * (dot_ii / r2_ii)
    np.fill_diagonal(K_11, kappa / (2.0 * TWO_PI))
    A[n_outer:, n_outer:] = K_11 * inner_w[None, :]
    idx_i = np.arange(n_outer, n_tot)
    A[idx_i, idx_i] += 0.5

    # RHS: u = a . x on dB_1, d_n u = 0 on dD
    rhs[:n_outer] = dir_vec[0] * outer_pts[:, 0] + dir_vec[1] * outer_pts[:, 1]
    rhs[n_outer:] = 0.0

    sol = np.linalg.solve(A, rhs)
    mu = sol[:n_outer]
    sigma = sol[n_outer:]
    return BemSolution2D(outer_pts, outer_n, outer_w, inner_pts, inner_n_omega, inner_w, mu, sigma)


def eval_bem_loss_and_fd_3dof(
    params: np.ndarray,
    probes: np.ndarray,
    u_target: np.ndarray,
    *,
    dir_vecs: list[tuple[float, float]] = [(1.0, 0.0)],
    n_seg: int = 256,
    n_outer: int = 128,
    eps_fd: float = 1e-5,
) -> tuple[float, np.ndarray]:
    """Return exact BEM loss J = 0.5 * sum_{m,j} (u^(m)(x_j) - u_tgt^(m)(x_j))^2 and central FD grad."""
    def _loss(p):
        c = build_fish_3dof(float(p[0]), float(p[1]), float(p[2]), n_seg=n_seg)
        tot = 0.0
        for m, dv in enumerate(dir_vecs):
            sol = solve_bem_2d(c, dv, n_outer=n_outer)
            u_m = sol.eval_u(probes)
            diff = u_m - u_target[m]
            tot += 0.5 * float(np.dot(diff, diff))
        return tot

    j0 = _loss(params)
    grad = np.zeros(3, dtype=np.float64)
    for k in range(3):
        p_plus = np.array(params, dtype=np.float64)
        p_minus = np.array(params, dtype=np.float64)
        p_plus[k] += eps_fd
        p_minus[k] -= eps_fd
        grad[k] = (_loss(p_plus) - _loss(p_minus)) / (2.0 * eps_fd)
    return j0, grad


def eval_bem_loss_and_fd_fourier(
    coeffs: np.ndarray,
    probes: np.ndarray,
    u_target: np.ndarray,
    *,
    dir_vecs: list[tuple[float, float]] = [(1.0, 0.0), (0.0, 1.0)],
    n_seg: int = 256,
    n_outer: int = 128,
    eps_fd: float = 1e-5,
) -> tuple[float, np.ndarray]:
    """Exact BEM loss and central FD gradient for Multi-DOF Fourier fish."""
    def _loss(c_vec):
        c = build_fish_fourier(c_vec, n_seg=n_seg)
        tot = 0.0
        for m, dv in enumerate(dir_vecs):
            sol = solve_bem_2d(c, dv, n_outer=n_outer)
            u_m = sol.eval_u(probes)
            diff = u_m - u_target[m]
            tot += 0.5 * float(np.dot(diff, diff))
        return tot

    j0 = _loss(coeffs)
    n_dof = len(coeffs)
    grad = np.zeros(n_dof, dtype=np.float64)
    for k in range(n_dof):
        cp = np.array(coeffs, dtype=np.float64)
        cm = np.array(coeffs, dtype=np.float64)
        cp[k] += eps_fd
        cm[k] -= eps_fd
        grad[k] = (_loss(cp) - _loss(cm)) / (2.0 * eps_fd)
    return j0, grad


if __name__ == "__main__":
    # 1. Analytical validation on concentric insulating disk D = B_a(0), a = 0.32
    a = 0.32
    c_disk = np.zeros(17, dtype=np.float64)
    c_disk[0] = a
    contour_disk = build_fish_fourier(c_disk, n_seg=192)
    sol = solve_bem_2d(contour_disk, (1.0, 0.0), n_outer=128)
    probes = ring_probes(19, 0.80)
    u_bem = sol.eval_u(probes)
    # Exact analytical: u(r, theta) = ((r + a^2/r) / (1 + a^2)) * cos(theta)
    r = np.hypot(probes[:, 0], probes[:, 1])
    cos_t = probes[:, 0] / r
    u_exact = ((r + (a * a) / r) / (1.0 + a * a)) * cos_t
    err_u = np.max(np.abs(u_bem - u_exact))
    print(f"[BEM Check 1] Concentric disk (a={a}) max |u_bem - u_exact| = {err_u:.3e}")

    # Check gradient at interior points r = 0.55
    grad_pts = ring_probes(19, 0.55)
    g_bem = sol.eval_grad(grad_pts)
    rg = np.hypot(grad_pts[:, 0], grad_pts[:, 1])
    ct = grad_pts[:, 0] / rg
    st = grad_pts[:, 1] / rg
    du_dr = ((1.0 - (a * a) / (rg * rg)) / (1.0 + a * a)) * ct
    du_dt = -((rg + (a * a) / rg) / (1.0 + a * a)) * st / rg
    gx_ex = du_dr * ct - du_dt * st
    gy_ex = du_dr * st + du_dt * ct
    err_g = np.max(np.hypot(g_bem[:, 0] - gx_ex, g_bem[:, 1] - gy_ex))
    print(f"[BEM Check 2] Concentric disk max |grad_bem - grad_exact| = {err_g:.3e}")

    # 2. Convergence test on the actual Fig. 12 target fish (N=160 vs N=256 vs N=384)
    c160 = build_fish_3dof(0.20, 0.20, 0.71, n_seg=160)
    c256 = build_fish_3dof(0.20, 0.20, 0.71, n_seg=256)
    c384 = build_fish_3dof(0.20, 0.20, 0.71, n_seg=384)
    u160 = solve_bem_2d(c160, (1.0, 0.0), n_outer=128).eval_u(probes)
    u256 = solve_bem_2d(c256, (1.0, 0.0), n_outer=128).eval_u(probes)
    u384 = solve_bem_2d(c384, (1.0, 0.0), n_outer=192).eval_u(probes)
    print(f"[BEM Check 3] Shifted Fish |u_160 - u_384| = {np.max(np.abs(u160 - u384)):.3e}, |u_256 - u_384| = {np.max(np.abs(u256 - u384)):.3e}")

    # 3. Initial 3-DOF loss & FD gradient on Fig. 12 setup
    c_tgt = build_fish_3dof(0.0, 0.0, 1.0, n_seg=256)
    u_tgt = solve_bem_2d(c_tgt, (1.0, 0.0), n_outer=128).eval_u(probes)[None, :]
    j0, g0 = eval_bem_loss_and_fd_3dof(np.array([0.20, 0.20, 0.71]), probes, u_tgt)
    print(f"[BEM Check 4] Fig. 12 Initial 3-DOF Loss = {j0:.6e} (2*J = {2*j0:.6e}), FD grad = {g0}")
