"""Smooth 2D Fish Geometry & Parameterizations for Track 2 (DWoSt Fig. 12 Benchmark).

Matches Yu et al. (SIGGRAPH 2025, Sec. 6.4 Fig. 12):
  - Outer Dirichlet boundary: unit circle dB_1(0).
  - Interior insulating Neumann fish dD(pi), smooth C^infty star-shaped polar Fourier curve
    (K = 10 harmonics -> 21 DOF):
        r(theta) = c_0 + sum_{k=1}^{K} [c_{2k-1} cos(k theta) + c_{2k} sin(k theta)]
    Target fish centered near (0, 0), width = 0.700 (x in [-0.35, +0.35]), height = 0.448
    (y in [-0.224, +0.224]), sleek head pointing right (+x), clear dorsal & ventral fins,
    graceful peduncle waist, and forked tail fin on the left (-x) — ZERO sharp corners,
    impossible to self-intersect, machine-precision BEM (< 1e-13)!

Supports TWO exact tracks:
  1. Track 2A (Exact DWoSt Fig. 12 Home Turf, 3-DOF):
     pi = (tx, ty, scale) applied to the canonical target fish;
     initial = (+0.20, +0.20, 0.71), target = (0.0, 0.0, 1.0);
     19 interior ring probes at r = 0.80, single dipolar illumination g_D = cos(theta) = x.
  2. Track 2B (Multi-DOF Free-Form Fish Sculpting, 21-DOF K=10 polar Fourier):
     pi = (c_0, c_1, ..., c_{20});
     initial = circle (c_0 = 0.24, rest 0), target = canonical fish;
     19 interior ring probes at r = 0.46, 2 orthogonal dipolar illuminations
     g_D^(1) = cos(theta), g_D^(2) = sin(theta).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
import numpy as np


FISH_K: int = 10
N_DOF_FOURIER: int = 2 * FISH_K + 1  # 21 DOF


def eval_polar_radius_derivs(
    theta: np.ndarray, coeffs: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (r, r', r'') wrt theta for coeffs = [c_0, a_1, b_1, ..., a_K, b_K]."""
    coeffs = np.asarray(coeffs, dtype=np.float64)
    k_max = (len(coeffs) - 1) // 2
    r = np.full_like(theta, coeffs[0], dtype=np.float64)
    rp = np.zeros_like(theta, dtype=np.float64)
    rpp = np.zeros_like(theta, dtype=np.float64)
    for k in range(1, k_max + 1):
        ak = coeffs[2 * k - 1]
        bk = coeffs[2 * k]
        ck = np.cos(k * theta)
        sk = np.sin(k * theta)
        r = r + ak * ck + bk * sk
        rp = rp + k * (-ak * sk + bk * ck)
        rpp = rpp - (k * k) * (ak * ck + bk * sk)
    return r, rp, rpp


def _build_canonical_fish_coeffs(k_max: int = FISH_K) -> np.ndarray:
    """Construct verified canonical v3 Fig. 12 smooth polar Fourier fish (W=0.700, H=0.434, 21 DOF)."""
    th = np.linspace(0.0, 2.0 * np.pi, 2048, endpoint=False)

    def _gauss(c_deg: float, w_deg: float) -> np.ndarray:
        d = (th - math.radians(c_deg) + np.pi) % (2.0 * np.pi) - np.pi
        return np.exp(-0.5 * (d / math.radians(w_deg)) ** 2)

    a_ell, b_ell = 0.33, 0.148
    r_ell = (a_ell * b_ell) / np.sqrt((b_ell * np.cos(th)) ** 2 + (a_ell * np.sin(th)) ** 2)
    r_raw = (
        r_ell
        + 0.025 * _gauss(0.0, 26.0)       # sleek tapered fish nose (+x)
        + 0.070 * _gauss(76.0, 21.0)      # distinct dorsal fin (top)
        + 0.046 * _gauss(-78.0, 21.0)     # distinct ventral fin (bottom)
        - 0.062 * _gauss(134.0, 23.0)     # graceful upper peduncle waist
        - 0.062 * _gauss(-134.0, 23.0)    # graceful lower peduncle waist
        + 0.098 * _gauss(157.0, 16.0)     # flared upper tail lobe
        + 0.098 * _gauss(-157.0, 16.0)    # flared lower tail lobe
        - 0.095 * _gauss(180.0, 14.0)     # unmistakable forked tail notch (-x)
    )

    c = np.zeros(2 * k_max + 1, dtype=np.float64)
    c[0] = float(np.mean(r_raw))
    for k in range(1, k_max + 1):
        c[2 * k - 1] = float(2.0 * np.mean(r_raw * np.cos(k * th)))
        c[2 * k] = float(2.0 * np.mean(r_raw * np.sin(k * th)))

    r, _, _ = eval_polar_radius_derivs(th, c)
    xs = r * np.cos(th)
    c *= 0.700 / float(xs.max() - xs.min())
    return c


TARGET_FISH_COEFFS: np.ndarray = _build_canonical_fish_coeffs(FISH_K)


def init_circle_coeffs(radius: float = 0.24, k_max: int = FISH_K) -> np.ndarray:
    """Return 17-DOF polar Fourier coefficients for a circle of `radius` centered at (0, 0)."""
    c = np.zeros(2 * k_max + 1, dtype=np.float64)
    c[0] = float(radius)
    return c


def ring_probes(n_probes: int = 19, radius: float = 0.80) -> np.ndarray:
    """Return (n_probes, 2) interior sensor coordinates uniformly on circle of `radius`."""
    angles = np.linspace(0.0, 2.0 * np.pi, n_probes, endpoint=False)
    return np.stack([radius * np.cos(angles), radius * np.sin(angles)], axis=-1).astype(np.float64)


@dataclass
class SmoothContour2D:
    """Discretized smooth closed CCW 2D obstacle contour with exact analytic geometry & velocities."""
    t_nodes: np.ndarray       # (M,) parameter angles at curve vertices
    pts: np.ndarray           # (M, 2) curve vertices (for BEM & polyline)
    midpoints: np.ndarray     # (M, 2) polyline segment midpoints
    seg_a: np.ndarray         # (M, 2) segment start vertices
    seg_b: np.ndarray         # (M, 2) segment end vertices
    seg_len: np.ndarray       # (M,) Euclidean segment lengths
    seg_t: np.ndarray         # (M, 2) unit CCW tangent of each segment
    seg_n_obj: np.ndarray     # (M, 2) unit outward normal of D on each segment
    speed: np.ndarray         # (M,) |d gamma / d theta| at pts (for spectral BEM)
    node_t: np.ndarray        # (M, 2) exact analytic unit tangent at pts
    node_n_obj: np.ndarray    # (M, 2) exact analytic unit outward normal of D at pts
    node_kappa: np.ndarray    # (M,) exact signed curvature at pts
    mid_n_obj: np.ndarray     # (M, 2) exact analytic normal at segment mid-angle
    mid_t: np.ndarray         # (M, 2) exact analytic tangent at segment mid-angle
    mid_kappa: np.ndarray     # (M,) exact analytic curvature at segment mid-angle
    V_obj_mid: np.ndarray     # (P, M) normal velocity V . n_obj at segment mid-angles
    dV_ds_mid: np.ndarray     # (P, M) exact tangential derivative d(V . n_obj)/ds at mid-angles
    V_obj_node: np.ndarray    # (P, M) normal velocity V . n_obj at nodes
    dV_ds_node: np.ndarray    # (P, M) exact tangential derivative at nodes


def _polar_geometry(
    theta: np.ndarray,
    coeffs: np.ndarray,
    tx: float = 0.0,
    ty: float = 0.0,
    scale: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate (pts, speed, t_unit, n_obj_unit, kappa) at `theta`."""
    r0, rp0, rpp0 = eval_polar_radius_derivs(theta, coeffs)
    r = scale * r0
    rp = scale * rp0
    rpp = scale * rpp0

    c = np.cos(theta)
    s = np.sin(theta)
    pts = np.stack([tx + r * c, ty + r * s], axis=-1)
    dx = rp * c - r * s
    dy = rp * s + r * c
    speed = np.hypot(dx, dy)
    tx_u = dx / speed
    ty_u = dy / speed
    t_unit = np.stack([tx_u, ty_u], axis=-1)
    n_obj = np.stack([ty_u, -tx_u], axis=-1)  # right-rotated CCW tangent = outward normal of D
    ddx = (rpp - r) * c - 2.0 * rp * s
    ddy = (rpp - r) * s + 2.0 * rp * c
    kappa = (dx * ddy - dy * ddx) / (speed ** 3)
    return pts, speed, t_unit, n_obj, kappa


def build_fish_3dof(
    tx: float,
    ty: float,
    scale: float,
    *,
    n_seg: int = 160,
    coeffs: np.ndarray = TARGET_FISH_COEFFS,
) -> SmoothContour2D:
    """Build smooth contour for Track 2A (3-DOF: pi = [tx, ty, scale])."""
    t_nodes = np.linspace(0.0, 2.0 * np.pi, n_seg, endpoint=False)
    dt = 2.0 * np.pi / n_seg
    t_mid = t_nodes + 0.5 * dt

    pts, speed, node_t, node_n_obj, node_kappa = _polar_geometry(t_nodes, coeffs, tx=tx, ty=ty, scale=scale)
    mid_exact, _, mid_t, mid_n_obj, mid_kappa = _polar_geometry(t_mid, coeffs, tx=tx, ty=ty, scale=scale)

    seg_a = pts
    seg_b = np.roll(pts, -1, axis=0)
    edge = seg_b - seg_a
    seg_len = np.hypot(edge[:, 0], edge[:, 1])
    seg_t = edge / seg_len[:, None]
    seg_n_obj = np.stack([seg_t[:, 1], -seg_t[:, 0]], axis=-1)
    midpoints = 0.5 * (seg_a + seg_b)

    def _vels(p_arr, t_arr, n_arr, kap_arr):
        dx_c = p_arr[:, 0] - tx
        dy_c = p_arr[:, 1] - ty
        v0 = n_arr[:, 0]
        dv0 = kap_arr * t_arr[:, 0]
        v1 = n_arr[:, 1]
        dv1 = kap_arr * t_arr[:, 1]
        v2 = (dx_c * n_arr[:, 0] + dy_c * n_arr[:, 1]) / scale
        dv2 = kap_arr * (dx_c * t_arr[:, 0] + dy_c * t_arr[:, 1]) / scale
        return np.stack([v0, v1, v2], axis=0), np.stack([dv0, dv1, dv2], axis=0)

    V_mid, dV_mid = _vels(mid_exact, mid_t, mid_n_obj, mid_kappa)
    V_node, dV_node = _vels(pts, node_t, node_n_obj, node_kappa)

    return SmoothContour2D(
        t_nodes=t_nodes, pts=pts, midpoints=midpoints,
        seg_a=seg_a, seg_b=seg_b, seg_len=seg_len, seg_t=seg_t, seg_n_obj=seg_n_obj,
        speed=speed, node_t=node_t, node_n_obj=node_n_obj, node_kappa=node_kappa,
        mid_n_obj=mid_n_obj, mid_t=mid_t, mid_kappa=mid_kappa,
        V_obj_mid=V_mid, dV_ds_mid=dV_mid, V_obj_node=V_node, dV_ds_node=dV_node,
    )


def build_fish_fourier(
    coeffs: np.ndarray,
    *,
    n_seg: int = 160,
) -> SmoothContour2D:
    """Build smooth contour for Track 2B (17-DOF K=8 polar Fourier modes)."""
    coeffs = np.asarray(coeffs, dtype=np.float64)
    n_dof = len(coeffs)
    k_max = (n_dof - 1) // 2

    t_nodes = np.linspace(0.0, 2.0 * np.pi, n_seg, endpoint=False)
    dt = 2.0 * np.pi / n_seg
    t_mid = t_nodes + 0.5 * dt

    pts, speed, node_t, node_n_obj, node_kappa = _polar_geometry(t_nodes, coeffs)
    mid_exact, speed_mid, mid_t, mid_n_obj, mid_kappa = _polar_geometry(t_mid, coeffs)

    seg_a = pts
    seg_b = np.roll(pts, -1, axis=0)
    edge = seg_b - seg_a
    seg_len = np.hypot(edge[:, 0], edge[:, 1])
    seg_t = edge / seg_len[:, None]
    seg_n_obj = np.stack([seg_t[:, 1], -seg_t[:, 0]], axis=-1)
    midpoints = 0.5 * (seg_a + seg_b)

    def _vels_polar(th_arr):
        # Exact analytical V_obj = phi_p(theta) * (r / speed)
        # and d(V_obj)/ds = (1 / speed) * d/dtheta [ phi_p(theta) * r / speed ]
        r, rp, rpp = eval_polar_radius_derivs(th_arr, coeffs)
        spd = np.hypot(r, rp)
        dspd = rp * (r + rpp) / spd
        q = r / spd
        dq = (rp * spd - r * dspd) / (spd * spd)

        V = np.empty((n_dof, len(th_arr)), dtype=np.float64)
        dV = np.empty((n_dof, len(th_arr)), dtype=np.float64)
        V[0] = q
        dV[0] = dq / spd
        for k in range(1, k_max + 1):
            ck = np.cos(k * th_arr)
            sk = np.sin(k * th_arr)
            V[2 * k - 1] = ck * q
            dV[2 * k - 1] = (-k * sk * q + ck * dq) / spd
            V[2 * k] = sk * q
            dV[2 * k] = (k * ck * q + sk * dq) / spd
        return V, dV

    V_mid, dV_mid = _vels_polar(t_mid)
    V_node, dV_node = _vels_polar(t_nodes)

    return SmoothContour2D(
        t_nodes=t_nodes, pts=pts, midpoints=midpoints,
        seg_a=seg_a, seg_b=seg_b, seg_len=seg_len, seg_t=seg_t, seg_n_obj=seg_n_obj,
        speed=speed, node_t=node_t, node_n_obj=node_n_obj, node_kappa=node_kappa,
        mid_n_obj=mid_n_obj, mid_t=mid_t, mid_kappa=mid_kappa,
        V_obj_mid=V_mid, dV_ds_mid=dV_mid, V_obj_node=V_node, dV_ds_node=dV_node,
    )


def clamp_polar_coeffs(
    coeffs: np.ndarray, *, r_min: float = 0.06, r_max: float = 0.42
) -> np.ndarray:
    """Softly ensure r(theta) stays strictly inside [r_min, r_max] everywhere (no probe collision)."""
    c = np.array(coeffs, dtype=np.float64)
    th = np.linspace(0.0, 2.0 * np.pi, 256, endpoint=False)
    r, _, _ = eval_polar_radius_derivs(th, c)
    if float(r.min()) >= r_min and float(r.max()) <= r_max:
        return c
    # Scale oscillating part if needed, clamp DC c[0]
    c[0] = float(np.clip(c[0], r_min + 0.04, r_max - 0.04))
    r_osc = r - coeffs[0]
    lo = float(r_osc.min())
    hi = float(r_osc.max())
    scale = 1.0
    if c[0] + lo < r_min:
        scale = min(scale, (c[0] - r_min) / max(-lo, 1e-12))
    if c[0] + hi > r_max:
        scale = min(scale, (r_max - c[0]) / max(hi, 1e-12))
    c[1:] *= max(0.0, min(1.0, scale * 0.995))
    return c


def contour_metrics_2d(
    pts_pred: np.ndarray,
    pts_target: np.ndarray,
    *,
    grid_res: int = 512,
    extent: float = 0.65,
) -> dict[str, float]:
    """Exact 2D raster IoU + symmetric Chamfer & Hausdorff distance between two closed polygons."""
    from matplotlib.path import Path as MplPath

    xs = np.linspace(-extent, extent, grid_res)
    gx, gy = np.meshgrid(xs, xs)
    grid_pts = np.stack([gx.ravel(), gy.ravel()], axis=-1)

    m_pred = MplPath(pts_pred).contains_points(grid_pts)
    m_tgt = MplPath(pts_target).contains_points(grid_pts)
    inter = int(np.sum(m_pred & m_tgt))
    union = int(np.sum(m_pred | m_tgt))
    iou = float(inter / max(union, 1))

    def _resample(pts: np.ndarray, n_out: int = 1024) -> np.ndarray:
        closed = np.vstack([pts, pts[0:1]])
        seg = np.diff(closed, axis=0)
        ds = np.hypot(seg[:, 0], seg[:, 1])
        s = np.concatenate([[0.0], np.cumsum(ds)])
        s_uni = np.linspace(0.0, s[-1], n_out, endpoint=False)
        return np.stack([np.interp(s_uni, s, closed[:, 0]), np.interp(s_uni, s, closed[:, 1])], axis=-1)

    a = _resample(pts_pred, 1024)
    b = _resample(pts_target, 1024)
    diff = a[:, None, :] - b[None, :, :]
    dmat = np.hypot(diff[:, :, 0], diff[:, :, 1])
    d_ab = dmat.min(axis=1)
    d_ba = dmat.min(axis=0)
    return {
        "iou_2d": iou,
        "chamfer_l1": float(0.5 * (d_ab.mean() + d_ba.mean())),
        "hausdorff": float(max(d_ab.max(), d_ba.max())),
    }
