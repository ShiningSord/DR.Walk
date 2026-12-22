"""Parametric 3D Sculpted Copper Fin Heatsink + Exact General-Surface Moving-Robin Metal Adjoint.

Represents an authentic, sleek engineered copper fin heatsink inside the fixed
60 x 60 x 15.0 mm rectangular bounding box (H_min = 3.0 mm, H_max = 15.0 mm):
  - N_fin = 15 continuous vertical copper cooling fins running along y in [0, 60] mm
  - Smooth Neumann cosine-mode fin centerlines x_k(y)  (exact 90 deg at y=0, 60 mm!)
  - Smooth Neumann cosine-mode fin thicknesses w_k(y) >= w_min (default 1.0 mm)
  - Strict minimum air-channel clearance g(y) >= g_min (default 1.2 mm > NU-PFHS's 1.0 mm!)
  - Smooth 2D Neumann cosine-mode contoured baseplate spreader H_base(x, y) in [3.0, h_base_max]
  - Smooth 2D Neumann cosine-mode fin crest canopy H_top(x, y) in [h_base + 2 mm, 15.0 mm]
    (or fixed 15.0 mm flat-top envelope!)

Uses the exact H_Omega-free weak-form triangle-mesh Moving-Robin shape derivative
directly on the 90-degree vertical-walled 3D surface LBVH, evaluated via 3-stream-isolated
unbiased Walk-on-Stars + Walkin' Robin on Apple Silicon Metal.
"""

from __future__ import annotations

from bisect import bisect_left
from dataclasses import dataclass
import math
import time

import numpy as np

from .fem_oracle import HeatsinkSpec
from .heatsink_adjoint import BottomObsGrid
from .metal import (
    BSpline3D,
    HeatsinkProblem,
    TopSurfaceLBVH,
    eval_cv_points,
    eval_points,
    lbvh_ray_dist,
    pack_macros,
)
from .metal.backend import NODE_DTYPE, TRIANGLE_DTYPE, _morton_codes


# ---------------------------------------------------------------------------
# Parametric 15-Fin Sculpted Copper Heatsink Representation
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FinDesignConfig:
    """Engineering & manufacturability constraints inside the 60 x 60 x 15.0 mm envelope."""

    lx: float = 0.060
    ly: float = 0.060
    n_fin: int = 15
    h_min: float = 0.0030          # Minimum copper baseplate thickness (3.0 mm)
    h_base_max: float = 0.0085     # Max baseplate spreading plinth height (8.5 mm)
    h_max: float = 0.0150          # Bounding-box ceiling (15.0 mm)
    h_fin_min: float = 0.0020      # Minimum fin height above baseplate (2.0 mm)
    w_min: float = 0.0010          # Minimum manufacturable fin thickness (1.0 mm = FPFHS)
    w_max: float = 0.0028          # Maximum fin thickness (2.8 mm)
    g_min: float = 0.0012          # Minimum inter-fin air channel gap (1.2 mm > NU-PFHS 1.0 mm)
    g_wall: float = 0.0010         # Minimum clearance to x=0 and x=Lx outer walls
    # Smooth cosine-mode counts (Neumann zero-slope at y=0, Ly and x=0, Lx!)
    my_modes: int = 7              # Cosine modes along y for fin centerlines & widths
    kbx: int = 7                   # 2D cosine modes along x for H_base(x, y)
    kby: int = 7                   # 2D cosine modes along y for H_base(x, y)
    ktx: int = 7                   # 2D cosine modes along x for H_top(x, y)
    kty: int = 7                   # 2D cosine modes along y for H_top(x, y)
    # Surface triangulation resolution
    ny_seg: int = 14               # Segments along y (15 slices, dy = 4.29 mm)
    nz_wall: int = 2               # Vertical quad strips up each fin wall
    n_chan: int = 2                # Quads across each channel floor (captures lateral channel spreading!)
    n_crest: int = 1               # Quads across each fin crest


def _cosine_basis_1d(coords: np.ndarray, length: float, n_modes: int) -> np.ndarray:
    """Evaluate cos(m * pi * s / L) for m = 0..n_modes-1 -> shape (len(coords), n_modes)."""
    s = np.asarray(coords, dtype=np.float64)[:, None]
    m = np.arange(n_modes, dtype=np.float64)[None, :]
    return np.cos(math.pi * (s / length) * m)


@dataclass
class FinParams:
    """Compact design parameter arrays for a sleek 15-fin copper heatsink."""

    c_modes: np.ndarray   # (n_fin, my_modes) fin centerline cosine coefficients [m]
    w_modes: np.ndarray   # (n_fin, my_modes) fin width cosine coefficients [m]
    hb_modes: np.ndarray  # (kbx, kby) 2D cosine coefficients for H_base(x, y) [m]
    ht_modes: np.ndarray  # (ktx, kty) 2D cosine coefficients for H_top(x, y) [m]

    def copy(self) -> "FinParams":
        return FinParams(
            c_modes=self.c_modes.copy(),
            w_modes=self.w_modes.copy(),
            hb_modes=self.hb_modes.copy(),
            ht_modes=self.ht_modes.copy(),
        )

    @classmethod
    def uniform_fpfhs(
        cls,
        cfg: FinDesignConfig,
        *,
        w_init: float = 0.0010,
        h_base_init: float = 0.0030,
        h_top_init: float = 0.0150,
    ) -> "FinParams":
        """Exact classical DiffCool-density FPFHS (15 vertical straight fins, pitch 4 mm)."""
        pitch = cfg.lx / cfg.n_fin
        centers = (np.arange(cfg.n_fin, dtype=np.float64) + 0.5) * pitch
        c_modes = np.zeros((cfg.n_fin, cfg.my_modes), dtype=np.float64)
        c_modes[:, 0] = centers
        w_modes = np.zeros((cfg.n_fin, cfg.my_modes), dtype=np.float64)
        w_modes[:, 0] = float(w_init)
        hb_modes = np.zeros((cfg.kbx, cfg.kby), dtype=np.float64)
        hb_modes[0, 0] = float(h_base_init)
        ht_modes = np.zeros((cfg.ktx, cfg.kty), dtype=np.float64)
        ht_modes[0, 0] = float(h_top_init)
        return cls(c_modes=c_modes, w_modes=w_modes, hb_modes=hb_modes, ht_modes=ht_modes)


def project_fin_edges_1d(
    centers: np.ndarray,
    widths: np.ndarray,
    cfg: FinDesignConfig,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact feasible projection of 1D fin centers & widths at one y-slice.

    Guarantees:
      - w_min <= w_k <= w_max
      - x_{0,L} >= g_wall,  x_{n-1,R} <= lx - g_wall
      - x_{k+1,L} - x_{k,R} >= g_min  for all k = 0..n_fin-2.
    """
    n = cfg.n_fin
    w = np.clip(np.asarray(widths, dtype=np.float64), cfg.w_min, cfg.w_max)
    # Ensure total width + min gaps fits inside [0, lx]
    max_total_w = cfg.lx - 2.0 * cfg.g_wall - (n - 1) * cfg.g_min
    if np.sum(w) > max_total_w:
        # Shrink excess above w_min proportionally
        excess_avail = np.maximum(w - cfg.w_min, 0.0)
        tot_avail = float(np.sum(excess_avail))
        if tot_avail > 1e-12:
            need = float(np.sum(w) - max_total_w)
            w = w - excess_avail * min(1.0, need / tot_avail)
        w = np.clip(w, cfg.w_min, cfg.w_max)

    # Project left/right edges via exact Pool-Adjacent-Violators (isotonic) on shifted centers!
    # Condition: c_{k+1} - c_k >= 0.5*(w_k + w_{k+1}) + g_min
    # Define cumulative minimum offset o_k so u_k = c_k - o_k must be non-decreasing
    # with bounds lo <= u_0 <= u_1 <= ... <= u_{n-1} <= hi!
    offsets = np.zeros(n, dtype=np.float64)
    for k in range(1, n):
        offsets[k] = offsets[k - 1] + 0.5 * (w[k - 1] + w[k]) + cfg.g_min
    lo = cfg.g_wall + 0.5 * w[0]
    hi = cfg.lx - cfg.g_wall - 0.5 * w[-1] - offsets[-1]
    u = np.asarray(centers, dtype=np.float64) - offsets

    # Exact L2 projection onto {lo <= u_0 <= u_1 <= ... <= u_{n-1} <= hi} (PAVA)
    blocks: list[list[float]] = []  # [sum_val, count]
    for val in u:
        blocks.append([float(val), 1.0])
        while len(blocks) >= 2 and blocks[-2][0] / blocks[-2][1] > blocks[-1][0] / blocks[-1][1]:
            b1 = blocks.pop()
            blocks[-1][0] += b1[0]
            blocks[-1][1] += b1[1]
    u_proj = np.empty(n, dtype=np.float64)
    idx = 0
    for s_val, cnt in blocks:
        mean_v = float(np.clip(s_val / cnt, lo, hi))
        c_int = int(cnt)
        u_proj[idx : idx + c_int] = mean_v
        idx += c_int
    c_proj = u_proj + offsets
    return c_proj, w


def project_fin_params(
    params: FinParams,
    cfg: FinDesignConfig,
    *,
    optimize_htop: bool = True,
    max_volume_cm3: float | None = None,
    n_check_y: int = 41,
    n_check_x: int = 41,
) -> FinParams:
    """Project cosine-mode FinParams onto all smooth geometric, gap, height, and optional mass bounds."""
    ys = np.linspace(0.0, cfg.ly, n_check_y, dtype=np.float64)
    xs = np.linspace(0.0, cfg.lx, n_check_x, dtype=np.float64)
    by = _cosine_basis_1d(ys, cfg.ly, cfg.my_modes)  # (ny, my)
    # Least-squares inverse back to cosine modes (trapezoidal weights for exact DCT orthogonality)
    wy = np.ones(n_check_y, dtype=np.float64)
    wy[0] = wy[-1] = 0.5
    wy /= np.sum(wy)
    by_pinv = np.linalg.pinv(by * np.sqrt(wy)[:, None]) * np.sqrt(wy)[None, :]  # (my, ny)

    # 1. Evaluate & project fin centerlines and widths along y, then refit smoothly (iterate 3x for strict safety)
    c_modes = params.c_modes.copy()
    w_modes = params.w_modes.copy()
    for _ in range(4):
        c_y = c_modes @ by.T  # (n_fin, ny)
        w_y = w_modes @ by.T  # (n_fin, ny)
        c_new = np.empty_like(c_y)
        w_new = np.empty_like(w_y)
        for j in range(n_check_y):
            c_new[:, j], w_new[:, j] = project_fin_edges_1d(c_y[:, j], w_y[:, j], cfg)
        c_modes = c_new @ by_pinv.T
        w_modes = w_new @ by_pinv.T

    # Final safety shrink on AC modes if cosine refit slightly violates gap/width bounds anywhere
    c_y = c_modes @ by.T
    w_y = w_modes @ by.T
    if (
        np.min(w_y) < cfg.w_min - 1e-6
        or np.max(w_y) > cfg.w_max + 1e-6
        or np.min(c_y[0] - 0.5 * w_y[0]) < cfg.g_wall - 1e-6
        or np.max(c_y[-1] + 0.5 * w_y[-1]) > cfg.lx - cfg.g_wall + 1e-6
        or np.min((c_y[1:] - 0.5 * w_y[1:]) - (c_y[:-1] + 0.5 * w_y[:-1])) < cfg.g_min - 1e-6
    ):
        # Damp AC modes gently toward feasible DC state until strictly feasible at all y
        c_dc, w_dc = project_fin_edges_1d(c_modes[:, 0], w_modes[:, 0], cfg)
        dc_c = np.zeros_like(c_modes); dc_c[:, 0] = c_dc
        dc_w = np.zeros_like(w_modes); dc_w[:, 0] = w_dc
        lo_t, hi_t = 0.0, 1.0
        for _ in range(24):
            mid = 0.5 * (lo_t + hi_t)
            cm = dc_c + mid * (c_modes - dc_c)
            wm = dc_w + mid * (w_modes - dc_w)
            cy = cm @ by.T
            wy_v = wm @ by.T
            ok = (
                np.min(wy_v) >= cfg.w_min - 1e-7
                and np.max(wy_v) <= cfg.w_max + 1e-7
                and np.min(cy[0] - 0.5 * wy_v[0]) >= cfg.g_wall - 1e-7
                and np.max(cy[-1] + 0.5 * wy_v[-1]) <= cfg.lx - cfg.g_wall + 1e-7
                and np.min((cy[1:] - 0.5 * wy_v[1:]) - (cy[:-1] + 0.5 * wy_v[:-1])) >= cfg.g_min - 1e-7
            )
            if ok:
                lo_t = mid
            else:
                hi_t = mid
        c_modes = dc_c + lo_t * (c_modes - dc_c)
        w_modes = dc_w + lo_t * (w_modes - dc_w)

    # 2. Project 2D baseplate H_base(x, y) onto [h_min, h_base_max]
    bx_b = _cosine_basis_1d(xs, cfg.lx, cfg.kbx)
    by_b = _cosine_basis_1d(ys, cfg.ly, cfg.kby)
    wx = np.ones(n_check_x, dtype=np.float64); wx[0] = wx[-1] = 0.5; wx /= np.sum(wx)
    bx_b_pinv = np.linalg.pinv(bx_b * np.sqrt(wx)[:, None]) * np.sqrt(wx)[None, :]
    by_b_pinv = np.linalg.pinv(by_b * np.sqrt(wy)[:, None]) * np.sqrt(wy)[None, :]

    hb_modes = params.hb_modes.copy()
    for _ in range(3):
        hb_grid = bx_b @ hb_modes @ by_b.T
        hb_grid = np.clip(hb_grid, cfg.h_min, cfg.h_base_max)
        hb_modes = bx_b_pinv @ hb_grid @ by_b_pinv.T
    hb_grid = bx_b @ hb_modes @ by_b.T
    if np.min(hb_grid) < cfg.h_min - 1e-6 or np.max(hb_grid) > cfg.h_base_max + 1e-6:
        dc_val = float(np.clip(hb_modes[0, 0], cfg.h_min, cfg.h_base_max))
        ac = hb_modes.copy(); ac[0, 0] = 0.0
        ac_grid = bx_b @ ac @ by_b.T
        scale = 1.0
        if np.min(ac_grid) < 0:
            scale = min(scale, (dc_val - cfg.h_min) / max(-float(np.min(ac_grid)), 1e-12))
        if np.max(ac_grid) > 0:
            scale = min(scale, (cfg.h_base_max - dc_val) / max(float(np.max(ac_grid)), 1e-12))
        scale = max(0.0, min(1.0, scale))
        hb_modes = ac * scale
        hb_modes[0, 0] = dc_val

    # 3. Project 2D fin crest canopy H_top(x, y) onto [H_base + h_fin_min, h_max]
    bx_t = _cosine_basis_1d(xs, cfg.lx, cfg.ktx)
    by_t = _cosine_basis_1d(ys, cfg.ly, cfg.kty)
    bx_t_pinv = np.linalg.pinv(bx_t * np.sqrt(wx)[:, None]) * np.sqrt(wx)[None, :]
    by_t_pinv = np.linalg.pinv(by_t * np.sqrt(wy)[:, None]) * np.sqrt(wy)[None, :]

    if not optimize_htop:
        ht_modes = np.zeros((cfg.ktx, cfg.kty), dtype=np.float64)
        ht_modes[0, 0] = cfg.h_max
    else:
        ht_modes = params.ht_modes.copy()
        hb_final = bx_b @ hb_modes @ by_b.T
        for _ in range(3):
            ht_grid = bx_t @ ht_modes @ by_t.T
            ht_grid = np.clip(ht_grid, hb_final + cfg.h_fin_min, cfg.h_max)
            ht_modes = bx_t_pinv @ ht_grid @ by_t_pinv.T
        ht_grid = bx_t @ ht_modes @ by_t.T
        max_excess = float(np.max(ht_grid - cfg.h_max))
        if max_excess > 0.0:
            ht_modes[0, 0] -= max_excess
            ht_grid = bx_t @ ht_modes @ by_t.T
        min_margin = float(np.min(ht_grid - (hb_final + cfg.h_fin_min)))
        if min_margin < -1e-6:
            # Shift upward or gently damp AC modes around midpoint so both min & max hold strictly
            mid_h = 0.5 * (float(np.max(hb_final + cfg.h_fin_min)) + cfg.h_max)
            flat_ht = np.zeros_like(ht_modes); flat_ht[0, 0] = min(cfg.h_max, max(mid_h, float(ht_modes[0, 0])))
            lo_t, hi_t = 0.0, 1.0
            for _ in range(24):
                mid = 0.5 * (lo_t + hi_t)
                hm = flat_ht + mid * (ht_modes - flat_ht)
                hg = bx_t @ hm @ by_t.T
                if np.min(hg - (hb_final + cfg.h_fin_min)) >= -1e-7 and np.max(hg) <= cfg.h_max + 1e-7:
                    lo_t = mid
                else:
                    hi_t = mid
            ht_modes = flat_ht + lo_t * (ht_modes - flat_ht)

    out = FinParams(c_modes=c_modes, w_modes=w_modes, hb_modes=hb_modes, ht_modes=ht_modes)

    # 4. Optional copper volume cap (shrinks toward FPFHS base/width/height cleanly if V > max_volume_cm3)
    if max_volume_cm3 is not None:
        v_now = compute_fin_geometry(out, cfg).volume_cm3
        if v_now > max_volume_cm3:
            # First try lowering H_top/H_base/w smoothly toward min-mass anchor (still keeping fin centerlines!)
            anchor = FinParams(
                c_modes=out.c_modes.copy(),
                w_modes=np.zeros_like(out.w_modes),
                hb_modes=np.zeros_like(out.hb_modes),
                ht_modes=np.zeros_like(out.ht_modes),
            )
            anchor.w_modes[:, 0] = cfg.w_min
            anchor.hb_modes[0, 0] = cfg.h_min
            anchor.ht_modes[0, 0] = cfg.h_max if not optimize_htop else (cfg.h_min + cfg.h_fin_min)
            lo_t, hi_t = 0.0, 1.0
            for _ in range(28):
                mid = 0.5 * (lo_t + hi_t)
                cand = FinParams(
                    c_modes=out.c_modes,
                    w_modes=anchor.w_modes + mid * (out.w_modes - anchor.w_modes),
                    hb_modes=anchor.hb_modes + mid * (out.hb_modes - anchor.hb_modes),
                    ht_modes=anchor.ht_modes + mid * (out.ht_modes - anchor.ht_modes),
                )
                if compute_fin_geometry(cand, cfg).volume_cm3 <= max_volume_cm3:
                    lo_t = mid
                else:
                    hi_t = mid
            out = FinParams(
                c_modes=out.c_modes,
                w_modes=anchor.w_modes + lo_t * (out.w_modes - anchor.w_modes),
                hb_modes=anchor.hb_modes + lo_t * (out.hb_modes - anchor.hb_modes),
                ht_modes=anchor.ht_modes + lo_t * (out.ht_modes - anchor.ht_modes),
            )
    return out


# ---------------------------------------------------------------------------
# Structured Watertight 3D Fin-Heatsink Surface Mesh & Analytic Chain Rule
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FinSurfaceGeometry:
    """Exact 3D triangulated top surface of a 15-fin copper heatsink + Jacobians to FinParams."""

    cfg: FinDesignConfig
    params: FinParams
    ys: np.ndarray              # (ny1,) physical y [m]
    verts_grid: np.ndarray      # (nu, ny1, 3) physical (x, y, z) [m]
    verts_flat: np.ndarray      # (nu * ny1, 3) physical [m]
    faces_int: np.ndarray       # (n_tri_int, 3) indices into verts_flat (inward-into-copper winding)
    n_inward_vert: np.ndarray   # (nu, ny1, 3) exact inward angle-bisector unit normals
    inv_cos_half: np.ndarray    # (nu, ny1) exact corner pullback factor 1 / (b . n_face)
    volume_cm3: float
    area_ratio: float
    min_gap_mm: float
    min_width_mm: float
    max_width_mm: float
    min_hbase_mm: float
    max_hbase_mm: float
    min_htop_mm: float
    max_htop_mm: float
    # Precomputed metadata for exact vector-Jacobian product (dJ/dverts -> dJ/dparams)
    u_meta: dict[str, np.ndarray]


def _eval_cosine_2d(
    modes: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    lx: float,
    ly: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate f(x,y) = sum_{p,q} a_{p,q} cos(p pi x/lx) cos(q pi y/ly), plus df/dx and basis products."""
    kx, ky = modes.shape
    px = np.arange(kx, dtype=np.float64)
    qy = np.arange(ky, dtype=np.float64)
    ang_x = math.pi * (x[..., None] / lx) * px
    ang_y = math.pi * (y[..., None] / ly) * qy
    cx = np.cos(ang_x)
    sx = -np.sin(ang_x) * (math.pi * px / lx)
    cy = np.cos(ang_y)
    # f = sum_{p,q} cx[..., p] * modes[p, q] * cy[..., q]
    tmp = np.tensordot(cx, modes, axes=([-1], [0]))  # (..., ky)
    val = np.sum(tmp * cy, axis=-1)
    tmp_x = np.tensordot(sx, modes, axes=([-1], [0]))
    dfdx = np.sum(tmp_x * cy, axis=-1)
    return val, dfdx, (cx, cy)


def compute_fin_geometry(params: FinParams, cfg: FinDesignConfig) -> FinSurfaceGeometry:
    """Build the exact structured (nu, ny1) 3D surface grid, exact inward normals, volume, and area."""
    ny1 = cfg.ny_seg + 1
    ys = np.linspace(0.0, cfg.ly, ny1, dtype=np.float64)
    by = _cosine_basis_1d(ys, cfg.ly, cfg.my_modes)  # (ny1, my_modes)

    c_y = params.c_modes @ by.T  # (n_fin, ny1)
    w_y = params.w_modes @ by.T  # (n_fin, ny1)
    x_l = c_y - 0.5 * w_y        # (n_fin, ny1)
    x_r = c_y + 0.5 * w_y        # (n_fin, ny1)

    # Assemble cross-section u-indices:
    # For each channel c in 0..n_fin: n_chan intervals from edge_a to edge_b
    # For each fin k in 0..n_fin-1:
    #   nz_wall vertical intervals UP left wall (x = x_l[k], s = 0..1)
    #   n_crest horizontal intervals across crest (x = x_l[k]..x_r[k], z = H_top)
    #   nz_wall vertical intervals DOWN right wall (x = x_r[k], s = 1..0)
    # Store per-u metadata so d(x, z)/d(params) is 100% exact!
    xs_list: list[np.ndarray] = []
    alpha_z_list: list[float] = []      # 0 = H_base, 1 = H_top, in (0,1) = linear blend on vertical wall
    fin_id_a: list[int] = []            # -1 = left box wall (x=0), -2 = right box wall (x=lx), >=0 = fin k
    side_a: list[int] = []              # -1 = left edge of fin, +1 = right edge of fin
    fin_id_b: list[int] = []
    side_b: list[int] = []
    t_interp: list[float] = []          # x = (1 - t) * edge_a + t * edge_b

    def add_pt(x_arr: np.ndarray, az: float, fa: int, sa: int, fb: int, sb: int, ti: float) -> None:
        xs_list.append(x_arr)
        alpha_z_list.append(az)
        fin_id_a.append(fa); side_a.append(sa)
        fin_id_b.append(fb); side_b.append(sb)
        t_interp.append(ti)

    zeros_y = np.zeros(ny1, dtype=np.float64)
    lx_y = np.full(ny1, cfg.lx, dtype=np.float64)

    # Channel 0: x = 0 -> x_l[0] (start at u=0; subsequent segments skip duplicate start node!)
    add_pt(zeros_y, 0.0, -1, 0, -1, 0, 0.0)
    for m in range(1, cfg.n_chan + 1):
        t = m / cfg.n_chan
        add_pt((1.0 - t) * zeros_y + t * x_l[0], 0.0, -1, 0, 0, -1, t)

    for k in range(cfg.n_fin):
        # Up left wall of fin k (s = 1/nz .. 1)
        for m in range(1, cfg.nz_wall + 1):
            s = m / cfg.nz_wall
            add_pt(x_l[k], s, k, -1, k, -1, 0.0)
        # Across crest of fin k (t = 1/n_crest .. 1)
        for m in range(1, cfg.n_crest + 1):
            t = m / cfg.n_crest
            add_pt((1.0 - t) * x_l[k] + t * x_r[k], 1.0, k, -1, k, +1, t)
        # Down right wall of fin k (s = (nz-1)/nz .. 0)
        for m in range(1, cfg.nz_wall + 1):
            s = 1.0 - m / cfg.nz_wall
            add_pt(x_r[k], s, k, +1, k, +1, 0.0)
        # Next channel floor: x_r[k] -> (x_l[k+1] or lx)
        if k < cfg.n_fin - 1:
            for m in range(1, cfg.n_chan + 1):
                t = m / cfg.n_chan
                add_pt((1.0 - t) * x_r[k] + t * x_l[k + 1], 0.0, k, +1, k + 1, -1, t)
        else:
            for m in range(1, cfg.n_chan + 1):
                t = m / cfg.n_chan
                add_pt((1.0 - t) * x_r[k] + t * lx_y, 0.0, k, +1, -2, 0, t)

    nu = len(xs_list)
    x_grid = np.stack(xs_list, axis=0)                              # (nu, ny1)
    y_grid = np.broadcast_to(ys[None, :], (nu, ny1)).copy()         # (nu, ny1)
    alpha_z = np.asarray(alpha_z_list, dtype=np.float64)[:, None]   # (nu, 1)

    hb_val, hb_dx, (cx_b, cy_b) = _eval_cosine_2d(params.hb_modes, x_grid, y_grid, cfg.lx, cfg.ly)
    ht_val, ht_dx, (cx_t, cy_t) = _eval_cosine_2d(params.ht_modes, x_grid, y_grid, cfg.lx, cfg.ly)
    z_grid = (1.0 - alpha_z) * hb_val + alpha_z * ht_val

    verts_grid = np.stack([x_grid, y_grid, z_grid], axis=-1)        # (nu, ny1, 3)
    verts_flat = verts_grid.reshape(nu * ny1, 3)

    # Interior faces with consistent inward-into-copper winding: t_v x t_u points INTO copper!
    faces_list: list[tuple[int, int, int]] = []
    for i in range(nu - 1):
        for j in range(ny1 - 1):
            v00 = i * ny1 + j
            v10 = (i + 1) * ny1 + j
            v01 = i * ny1 + (j + 1)
            v11 = (i + 1) * ny1 + (j + 1)
            if (i + j) % 2 == 0:
                faces_list.append((v00, v01, v11))
                faces_list.append((v00, v11, v10))
            else:
                faces_list.append((v00, v01, v10))
                faces_list.append((v10, v01, v11))
    faces_int = np.asarray(faces_list, dtype=np.int64)

    # Exact triangle inward normals & areas
    p = verts_flat[faces_int]
    cr = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    cr_len = np.linalg.norm(cr, axis=1)
    if np.any(~(cr_len > 1e-16)):
        raise ValueError("Degenerate triangle in FinSurfaceGeometry")
    tri_areas = 0.5 * cr_len
    tri_normals = cr / cr_len[:, None]

    # Exact vertex inward angle-bisector normals (area-independent unit normal averaging over distinct incident faces!)
    # Using normalized sum of unit incident face normals gives EXACT 45-deg bisector at 90-deg corners!
    n_accum = np.zeros((nu * ny1, 3), dtype=np.float64)
    # Weight each quad's average face normal equally at its 4 corners (eliminates diagonal split asymmetry!)
    n_quad = (nu - 1) * (ny1 - 1)
    q_norm = tri_normals[0::2] + tri_normals[1::2]
    q_norm /= np.linalg.norm(q_norm, axis=1, keepdims=True)
    ii, jj = np.meshgrid(np.arange(nu - 1), np.arange(ny1 - 1), indexing="ij")
    q00 = (ii * ny1 + jj).ravel()
    q10 = ((ii + 1) * ny1 + jj).ravel()
    q01 = (ii * ny1 + (jj + 1)).ravel()
    q11 = ((ii + 1) * ny1 + (jj + 1)).ravel()
    for qv in (q00, q10, q01, q11):
        np.add.at(n_accum, qv, q_norm)
    n_len = np.linalg.norm(n_accum, axis=1, keepdims=True)
    n_inward_vert = (n_accum / np.maximum(n_len, 1e-12)).reshape(nu, ny1, 3)

    # Compute exact corner pullback factor 1 / min_incident(b . n_face)
    dot_min = np.ones(nu * ny1, dtype=np.float64)
    n_v_flat = n_inward_vert.reshape(nu * ny1, 3)
    for qv in (q00, q10, q01, q11):
        d = np.sum(n_v_flat[qv] * q_norm, axis=1)
        np.minimum.at(dot_min, qv, np.maximum(d, 0.5))
    inv_cos_half = (1.0 / dot_min).reshape(nu, ny1)

    # Exact copper volume via divergence theorem: V = int_S z * (-n_in.z) dS = int_S z * n_out.z dS!
    tri_z_mean = np.mean(p[:, :, 2], axis=1)
    vol_m3 = float(np.sum(tri_z_mean * (-tri_normals[:, 2]) * tri_areas))
    vol_cm3 = vol_m3 * 1e6
    area_ratio = float(np.sum(tri_areas) / (cfg.lx * cfg.ly))

    gaps = (x_l[1:] - x_r[:-1]) * 1e3
    min_gap_mm = float(min(np.min(gaps), np.min(x_l[0] * 1e3), np.min((cfg.lx - x_r[-1]) * 1e3)))

    u_meta = {
        "by": by,
        "alpha_z": alpha_z[:, 0],
        "fin_id_a": np.asarray(fin_id_a, dtype=np.int32),
        "side_a": np.asarray(side_a, dtype=np.int32),
        "fin_id_b": np.asarray(fin_id_b, dtype=np.int32),
        "side_b": np.asarray(side_b, dtype=np.int32),
        "t_interp": np.asarray(t_interp, dtype=np.float64),
        "hb_dx": hb_dx,
        "ht_dx": ht_dx,
        "cx_b": cx_b,
        "cy_b": cy_b,
        "cx_t": cx_t,
        "cy_t": cy_t,
    }
    return FinSurfaceGeometry(
        cfg=cfg,
        params=params,
        ys=ys,
        verts_grid=verts_grid,
        verts_flat=verts_flat,
        faces_int=faces_int,
        n_inward_vert=n_inward_vert,
        inv_cos_half=inv_cos_half,
        volume_cm3=vol_cm3,
        area_ratio=area_ratio,
        min_gap_mm=min_gap_mm,
        min_width_mm=float(np.min(w_y) * 1e3),
        max_width_mm=float(np.max(w_y) * 1e3),
        min_hbase_mm=float(np.min(hb_val) * 1e3),
        max_hbase_mm=float(np.max(hb_val) * 1e3),
        min_htop_mm=float(np.min(ht_val) * 1e3),
        max_htop_mm=float(np.max(ht_val) * 1e3),
        u_meta=u_meta,
    )


def build_fin_lbvh(
    geom: FinSurfaceGeometry,
    *,
    skirt_width: float = 0.20,
) -> TopSurfaceLBVH:
    """Build watertight Metal TopSurfaceLBVH for the 3D fin surface with full perimeter exterior skirt."""
    cfg = geom.cfg
    L = max(cfg.lx, cfg.ly)
    nu, ny1, _ = geom.verts_grid.shape
    vd = geom.verts_grid / L  # dimensionless [0, 1] x [0, 1] x [0, 0.25]

    # Pad 1 skirt column in u (left x=-skirt, right x=lx/L+skirt) and 1 skirt row in v (y=-skirt, y=ly/L+skirt)
    ex_u = nu + 2
    ex_v = ny1 + 2
    ext = np.empty((ex_u, ex_v, 3), dtype=np.float64)
    ext[1:-1, 1:-1, :] = vd

    # Extend y = 0 and y = ly/L outward along y keeping exact (x, z) fin profile!
    ext[1:-1, 0, :] = vd[:, 0, :]
    ext[1:-1, 0, 1] = -skirt_width
    ext[1:-1, -1, :] = vd[:, -1, :]
    ext[1:-1, -1, 1] = cfg.ly / L + skirt_width

    # Extend x = 0 and x = lx/L outward along x keeping exact (y, z) baseplate edge!
    ext[0, :, :] = ext[1, :, :]
    ext[0, :, 0] = -skirt_width
    ext[-1, :, :] = ext[-2, :, :]
    ext[-1, :, 0] = cfg.lx / L + skirt_width

    verts = ext.reshape(ex_u * ex_v, 3).astype(np.float32)

    def vid(i: int, j: int) -> int:
        return i * ex_v + j

    faces_in: list[tuple[int, int, int]] = []
    faces_sk: list[tuple[int, int, int]] = []
    for i in range(ex_u - 1):
        for j in range(ex_v - 1):
            v00 = vid(i, j)
            v10 = vid(i + 1, j)
            v01 = vid(i, j + 1)
            v11 = vid(i + 1, j + 1)
            # Consistent inward-into-copper winding: (v00, v01, v11) / (v00, v11, v10)
            if (i + j) % 2 == 0:
                t1 = (v00, v01, v11)
                t2 = (v00, v11, v10)
            else:
                t1 = (v00, v01, v10)
                t2 = (v10, v01, v11)
            if (1 <= i <= nu - 1) and (1 <= j <= ny1 - 1):
                faces_in.append(t1)
                faces_in.append(t2)
            else:
                faces_sk.append(t1)
                faces_sk.append(t2)

    interior_tri_count = len(faces_in)
    f = np.asarray(faces_in + faces_sk, dtype=np.int64)
    count = len(f)

    positions = verts[f]
    p64 = positions.astype(np.float64)
    cr = np.cross(p64[:, 1] - p64[:, 0], p64[:, 2] - p64[:, 0])
    nlen = np.linalg.norm(cr, axis=1)
    if np.any(~(nlen > 0.0)):
        raise ValueError("Fin TopSurfaceLBVH has degenerate triangles")
    normals = (cr / nlen[:, None]).astype(np.float32)

    half_edge_to_tri: dict[tuple[int, int], int] = {}
    f_list = f.tolist()
    for tid, (va, vb, vc) in enumerate(f_list):
        half_edge_to_tri[(va, vb)] = tid
        half_edge_to_tri[(vb, vc)] = tid
        half_edge_to_tri[(vc, va)] = tid

    adjacent = np.full((count, 3), -1, dtype=np.int32)
    for tid, (va, vb, vc) in enumerate(f_list):
        for e, (u_v, w_v) in enumerate(((va, vb), (vb, vc), (vc, va))):
            adjacent[tid, e] = half_edge_to_tri.get((w_v, u_v), -1)

    # Verify zero open edges inside the physical heatsink domain!
    if np.any(adjacent[:interior_tri_count] < 0):
        raise RuntimeError("Interior fin triangles have open boundary edges!")

    triangles = np.empty(count, dtype=TRIANGLE_DTYPE)
    triangles["a"] = positions[:, 0]
    triangles["b"] = positions[:, 1]
    triangles["c"] = positions[:, 2]
    triangles["n"] = normals
    triangles["adjacent"] = adjacent
    triangles["pad"] = 0

    bits = max(1, (count - 1).bit_length())
    keys = _morton_codes(p64.mean(axis=1)).astype(np.uint64) << np.uint64(bits)
    keys |= np.arange(count, dtype=np.uint64)
    order = np.argsort(keys)
    sorted_keys = keys[order].tolist()

    lower = positions.min(axis=1)
    upper = positions.max(axis=1)
    nodes = np.empty(2 * count - 1, dtype=NODE_DTYPE)
    next_node = 0

    def build_range(first: int, last: int) -> int:
        nonlocal next_node
        index = next_node
        next_node += 1
        if first == last:
            tri_id = int(order[first])
            nodes[index] = (lower[tri_id], -1 - tri_id, upper[tri_id], -1)
            return index
        bit = 1 << ((sorted_keys[first] ^ sorted_keys[last]).bit_length() - 1)
        split = bisect_left(sorted_keys, sorted_keys[last] & -bit, first + 1, last + 1)
        left = build_range(first, split - 1)
        right = build_range(split, last)
        lo = np.minimum(nodes[left]["lower"], nodes[right]["lower"])
        hi = np.maximum(nodes[left]["upper"], nodes[right]["upper"])
        nodes[index] = (lo, left, hi, right)
        return index

    build_range(0, count - 1)
    nodes.flags.writeable = False
    triangles.flags.writeable = False
    return TopSurfaceLBVH(
        nodes=nodes,
        triangles=triangles,
        interior_tri_count=interior_tri_count,
        scale_l=L,
        h_grid=np.zeros((2, 2), dtype=np.float64),
    )


# ---------------------------------------------------------------------------
# Exact Weak-Form Triangle-Mesh Moving-Robin Shape Derivative & Chain Rule
# ---------------------------------------------------------------------------


def assemble_general_mesh_shape_grad(
    verts_phys: np.ndarray,
    faces: np.ndarray,
    th_vert: np.ndarray,
    lam_vert: np.ndarray,
    mu_dimless: float,
    scale_l: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact H_Omega-free weak-form Moving-Robin vertex shape gradient dJ/dx_phys [K/m].

    For every triangle T = (x0, x1, x2) with inward normal n_in (so n_Omega = -n_in):
      dJ_T = int_T (mu^2 th lam - grad_Gamma th . grad_Gamma lam) (V . n_Omega) dS
             - mu int_T (grad_Gamma(th lam) . V) dS
             - mu (int_T th lam dS) (dA_T / A_T)

    Uses exact degree-3 Dunavant quadrature for int_T th lam N_a dS and exact analytic
    P1 formulas for all remaining terms. Returns (grad_total, grad_normal, grad_area_tang)
    each with shape (N_vert, 3) in [K/m].
    """
    vd = verts_phys / scale_l  # dimensionless coords
    p = vd[faces]              # (NT, 3, 3)
    p0, p1, p2 = p[:, 0], p[:, 1], p[:, 2]
    e1 = p1 - p0
    e2 = p2 - p0
    cr = np.cross(e1, e2)
    two_a = np.linalg.norm(cr, axis=1)          # (NT,) = 2 * A_T
    area = 0.5 * two_a
    n_in = cr / two_a[:, None]                  # (NT, 3) inward into copper
    n_out = -n_in                               # (NT, 3) outward n_Omega

    # Exact P1 shape-function surface gradients g_a = (n_in x opposite_edge) / (2 A_T)
    g0 = np.cross(n_in, p2 - p1) / two_a[:, None]
    g1 = np.cross(n_in, p0 - p2) / two_a[:, None]
    g2 = np.cross(n_in, p1 - p0) / two_a[:, None]
    g_basis = np.stack([g0, g1, g2], axis=1)    # (NT, 3, 3)

    th = th_vert[faces]                         # (NT, 3)
    la = lam_vert[faces]                        # (NT, 3)

    # Constant tangential gradients on each P1 triangle
    grad_th = np.einsum("ti,tik->tk", th, g_basis)  # (NT, 3)
    grad_la = np.einsum("ti,tik->tk", la, g_basis)  # (NT, 3)
    tan_dot = np.sum(grad_th * grad_la, axis=1)     # (NT,)

    # Exact degree-3 symmetric 4-point Dunavant quadrature for int_T th * lam * N_a dS
    # Points (barycentric): (1/3,1/3,1/3) w=-27/48; (0.6,0.2,0.2) perms w=25/48
    bary = np.array(
        [
            [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0],
            [0.6, 0.2, 0.2],
            [0.2, 0.6, 0.2],
            [0.2, 0.2, 0.6],
        ],
        dtype=np.float64,
    )
    qw = np.array([-27.0 / 48.0, 25.0 / 48.0, 25.0 / 48.0, 25.0 / 48.0], dtype=np.float64)
    th_q = th @ bary.T                          # (NT, 4)
    la_q = la @ bary.T                          # (NT, 4)
    thla_q = th_q * la_q                        # (NT, 4)
    # int_T th * lam * N_a dS -> (NT, 3)
    int_thla_Na = area[:, None] * ((thla_q * qw[None, :]) @ bary)
    int_thla = area * np.sum(thla_q * qw[None, :], axis=1)  # (NT,)

    # Exact P1 x P1 mass integrals int_T N_a * lam dS and int_T N_a * th dS
    sum_la = np.sum(la, axis=1, keepdims=True)
    sum_th = np.sum(th, axis=1, keepdims=True)
    int_Na_la = (area[:, None] / 12.0) * (sum_la + la)      # (NT, 3)
    int_Na_th = (area[:, None] / 12.0) * (sum_th + th)      # (NT, 3)

    # Term 1: Normal velocity (volume + normal-Robin)
    c_norm = (mu_dimless * mu_dimless) * int_thla_Na - (tan_dot * area / 3.0)[:, None]  # (NT, 3)
    d_norm = c_norm[:, :, None] * n_out[:, None, :]                                     # (NT, 3, 3)

    # Term 2: Tangential advection -mu int_T (lam grad_th + th grad_la) N_a dS
    d_adv = -mu_dimless * (
        int_Na_la[:, :, None] * grad_th[:, None, :]
        + int_Na_th[:, :, None] * grad_la[:, None, :]
    )

    # Term 3: Surface area variation -mu (int_T th lam dS) * g_a
    d_area = -mu_dimless * int_thla[:, None, None] * g_basis

    # Scatter to vertex gradients and convert to physical [K/m] by dividing by scale_l
    n_vert = len(verts_phys)
    gn = np.zeros((n_vert, 3), dtype=np.float64)
    gat = np.zeros((n_vert, 3), dtype=np.float64)
    d_at = d_adv + d_area
    inv_l = 1.0 / scale_l
    for a in range(3):
        np.add.at(gn, faces[:, a], d_norm[:, a, :] * inv_l)
        np.add.at(gat, faces[:, a], d_at[:, a, :] * inv_l)
    return gn + gat, gn, gat


def pullback_vertex_grad_to_params(
    geom: FinSurfaceGeometry,
    grad_verts_grid: np.ndarray,
) -> FinParams:
    """Exact vector-Jacobian product pulling dJ/d(x,y,z) [K/m] on (nu, ny1, 3) back to FinParams."""
    cfg = geom.cfg
    m = geom.u_meta
    nu, ny1, _ = grad_verts_grid.shape
    gx = grad_verts_grid[:, :, 0]               # (nu, ny1)
    gz = grad_verts_grid[:, :, 2]               # (nu, ny1)

    alpha_z = m["alpha_z"][:, None]             # (nu, 1)
    gz_hb = gz * (1.0 - alpha_z)
    gz_ht = gz * alpha_z

    # Direct gradients w.r.t. H_base and H_top cosine modes:
    # dJ/d(hb_{p,q}) = sum_{i,j} gz_hb[i,j] * cx_b[i,j,p] * cy_b[i,j,q]
    grad_hb = np.einsum("ij,ijp,ijq->pq", gz_hb, m["cx_b"], m["cy_b"])
    grad_ht = np.einsum("ij,ijp,ijq->pq", gz_ht, m["cx_t"], m["cy_t"])

    # Total effective x-gradient includes implicit z(x) dependence through H_base(x,y) and H_top(x,y)!
    gx_eff = gx + gz_hb * m["hb_dx"] + gz_ht * m["ht_dx"]

    # Pull gx_eff back to x_l[k, j] and x_r[k, j], then to c_y[k, j] and w_y[k, j]
    grad_xl = np.zeros((cfg.n_fin, ny1), dtype=np.float64)
    grad_xr = np.zeros((cfg.n_fin, ny1), dtype=np.float64)
    fa = m["fin_id_a"]
    sa = m["side_a"]
    fb = m["fin_id_b"]
    sb = m["side_b"]
    ti = m["t_interp"]
    for i in range(nu):
        w_a = 1.0 - ti[i]
        w_b = ti[i]
        if fa[i] >= 0 and w_a != 0.0:
            if sa[i] < 0:
                grad_xl[fa[i]] += w_a * gx_eff[i]
            else:
                grad_xr[fa[i]] += w_a * gx_eff[i]
        if fb[i] >= 0 and w_b != 0.0:
            if sb[i] < 0:
                grad_xl[fb[i]] += w_b * gx_eff[i]
            else:
                grad_xr[fb[i]] += w_b * gx_eff[i]

    # x_l = c - 0.5*w, x_r = c + 0.5*w
    grad_cy = grad_xl + grad_xr                 # (n_fin, ny1)
    grad_wy = 0.5 * (grad_xr - grad_xl)         # (n_fin, ny1)

    by = m["by"]                                # (ny1, my_modes)
    grad_c = grad_cy @ by                       # (n_fin, my_modes)
    grad_w = grad_wy @ by                       # (n_fin, my_modes)
    return FinParams(c_modes=grad_c, w_modes=grad_w, hb_modes=grad_hb, ht_modes=grad_ht)


def build_fin_surface_probes(
    geom: FinSurfaceGeometry,
    mesh: TopSurfaceLBVH,
    *,
    delta_n: float = 1.5e-4,
    wall_eps: float = 1.5e-4,
    backend: str = "metal",
) -> tuple[np.ndarray, np.ndarray]:
    """Build strictly interior dimensionless probes beneath every (nu, ny1) fin-surface vertex.

    Returns (points_3d_fp32 [nu*ny1, 3], pullback_scale [nu, ny1]).
    """
    cfg = geom.cfg
    L = mesh.scale_l
    lx_d = cfg.lx / L
    ly_d = cfg.ly / L
    vd = geom.verts_grid / L                    # (nu, ny1, 3)
    nin = geom.n_inward_vert                    # (nu, ny1, 3)
    nu, ny1, _ = vd.shape

    pts = vd + delta_n * nin
    pts[:, :, 0] = np.clip(pts[:, :, 0], wall_eps, lx_d - wall_eps)
    pts[:, :, 1] = np.clip(pts[:, :, 1], wall_eps, ly_d - wall_eps)
    pts[:, :, 2] = np.maximum(pts[:, :, 2], wall_eps)

    pts_flat = pts.reshape(nu * ny1, 3)
    nin_flat = nin.reshape(nu * ny1, 3)
    # Verify every probe sees the top surface in the outward direction (-nin) within ~5*delta_n
    # (confirms probe is strictly inside solid copper, never escaped into an air channel!)
    out_dir = (-nin_flat).astype(np.float32)
    d_out = lbvh_ray_dist(mesh, pts_flat.astype(np.float32), out_dir, limit=0.05, ignore_tri=-1, backend=backend)
    bad = (~np.isfinite(d_out)) | (d_out <= 1e-6) | (d_out > 0.01)
    if np.any(bad):
        # Retry with smaller pullback (e.g. near very thin fin tips)
        pts_flat[bad] = vd.reshape(-1, 3)[bad] + (0.4 * delta_n) * nin_flat[bad]
        pts_flat[bad, 0] = np.clip(pts_flat[bad, 0], wall_eps, lx_d - wall_eps)
        pts_flat[bad, 1] = np.clip(pts_flat[bad, 1], wall_eps, ly_d - wall_eps)
        pts_flat[bad, 2] = np.maximum(pts_flat[bad, 2], wall_eps)
        d_out2 = lbvh_ray_dist(mesh, pts_flat.astype(np.float32), out_dir, limit=0.05, ignore_tri=-1, backend=backend)
        bad2 = (~np.isfinite(d_out2)) | (d_out2 <= 1e-6) | (d_out2 > 0.01)
        if np.any(bad2):
            raise RuntimeError(f"{int(np.sum(bad2))} fin surface probes failed interior check!")

    # Exact Robin pullback scale 1 / (1 + delta_n * mu * inv_cos_half) applied later once mu is known
    return pts_flat.astype(np.float32), (delta_n * geom.inv_cos_half)


def compute_fin_shape_gradient(
    params: FinParams,
    cfg: FinDesignConfig,
    spec: HeatsinkSpec,
    obs_grid: BottomObsGrid,
    *,
    walks_bot: int = 128,
    walks_top_adj: int = 64,
    walks_top_pri: int = 64,
    spline_pri: BSpline3D | None = None,
    spline_adj: BSpline3D | None = None,
    bot_grid_adj_override: np.ndarray | None = None,
    seeds: tuple[int, int, int] = (1001, 2002, 3003),
    n_se_splits: int = 1,
    problem_kwargs: dict | None = None,
    backend: str = "metal",
) -> dict[str, object]:
    """Compute exact 3-stream-isolated Mode B Moving-Robin gradient dJ/dFinParams on Metal GPU."""
    t0 = time.perf_counter()
    geom = compute_fin_geometry(params, cfg)
    mesh = build_fin_lbvh(geom)
    prob = HeatsinkProblem.from_spec(spec, **(problem_kwargs or {}))
    macros_buf = pack_macros(spec.macros(), spec)

    # Stream 1: Bottom active-chiplet temperatures -> LSE & softmax adjoint source
    t_s1 = time.perf_counter()
    if bot_grid_adj_override is not None:
        bot_grid_adj = np.asarray(bot_grid_adj_override, dtype=np.float32)
        theta_bot = None
        lse_k, tmax_k, bot_se, vr_bot = float("nan"), float("nan"), 0.0, 1.0
    else:
        if spline_pri is None:
            rb = eval_points(
                prob, mesh, obs_grid.points_3d_dimless, walks_bot,
                macros=macros_buf, seed=seeds[0], stream=0, backend=backend,
            )
            theta_bot, bot_se, vr_bot = rb.mean, float(np.mean(rb.stderr)), 1.0
        else:
            rb = eval_cv_points(
                prob, mesh, obs_grid.points_3d_dimless, walks_bot, spline=spline_pri,
                macros=macros_buf, seed=seeds[0], stream=0, backend=backend,
            )
            theta_bot, bot_se, vr_bot = rb.mean_cv, float(np.mean(rb.stderr_cv)), float(rb.var_reduction)
        if rb.bad_weights > 0:
            raise RuntimeError(f"Bottom WoSt had {rb.bad_weights} bad weights")
        lse_k, tmax_k, bot_grid_adj = obs_grid.lse_and_adjoint_grid(theta_bot, spec.lse_tau)
    s1_s = time.perf_counter() - t_s1

    probes_3d, delta_eff = build_fin_surface_probes(geom, mesh, backend=backend)
    pull_scale = (1.0 / (1.0 + delta_eff * prob.mu_top)).ravel()

    k_splits = max(1, int(n_se_splits))
    w_adj_k = max(1, walks_top_adj // k_splits)
    w_pri_k = max(1, walks_top_pri // k_splits)

    th_list, la_list = [], []
    grad_splits: list[FinParams] = []
    steps_sum, trunc_sum = 0.0, 0
    vr_pri_list, vr_adj_list = [], []
    s2_s, s3_s = 0.0, 0.0
    nu, ny1, _ = geom.verts_grid.shape

    for sp in range(k_splits):
        ta = time.perf_counter()
        if spline_adj is None:
            ra = eval_points(
                prob, mesh, probes_3d, w_adj_k,
                macros=None, bot_grid=bot_grid_adj, seed=seeds[1], stream=1,
                walk_offset=sp * w_adj_k, backend=backend,
            )
            la_v, vr_a = ra.mean * pull_scale, 1.0
        else:
            ra = eval_cv_points(
                prob, mesh, probes_3d, w_adj_k, spline=spline_adj,
                macros=None, bot_grid=bot_grid_adj, seed=seeds[1], stream=1,
                walk_offset=sp * w_adj_k, backend=backend,
            )
            la_v, vr_a = ra.mean_cv * pull_scale, float(ra.var_reduction)
        s2_s += time.perf_counter() - ta
        if ra.bad_weights > 0:
            raise RuntimeError(f"Adjoint fin probes had {ra.bad_weights} bad weights")

        tp = time.perf_counter()
        if spline_pri is None:
            rp = eval_points(
                prob, mesh, probes_3d, w_pri_k,
                macros=macros_buf, bot_grid=None, seed=seeds[2], stream=2,
                walk_offset=sp * w_pri_k, backend=backend,
            )
            th_v, vr_p = rp.mean * pull_scale, 1.0
        else:
            rp = eval_cv_points(
                prob, mesh, probes_3d, w_pri_k, spline=spline_pri,
                macros=macros_buf, bot_grid=None, seed=seeds[2], stream=2,
                walk_offset=sp * w_pri_k, backend=backend,
            )
            th_v, vr_p = rp.mean_cv * pull_scale, float(rp.var_reduction)
        s3_s += time.perf_counter() - tp
        if rp.bad_weights > 0:
            raise RuntimeError(f"Primal fin probes had {rp.bad_weights} bad weights")

        th_list.append(th_v)
        la_list.append(la_v)
        steps_sum += float(rp.mean_steps)
        trunc_sum += int(ra.truncations) + int(rp.truncations)
        vr_adj_list.append(vr_a)
        vr_pri_list.append(vr_p)

        gv_k, _, _ = assemble_general_mesh_shape_grad(
            geom.verts_flat, geom.faces_int, th_v, la_v, prob.mu_top, mesh.scale_l
        )
        grad_splits.append(pullback_vertex_grad_to_params(geom, gv_k.reshape(nu, ny1, 3)))

    th_mean = np.mean(th_list, axis=0)
    la_mean = np.mean(la_list, axis=0)
    gv_tot, gv_norm, gv_at = assemble_general_mesh_shape_grad(
        geom.verts_flat, geom.faces_int, th_mean, la_mean, prob.mu_top, mesh.scale_l
    )
    grad_params = pullback_vertex_grad_to_params(geom, gv_tot.reshape(nu, ny1, 3))

    return {
        "grad_params": grad_params,
        "grad_splits": grad_splits,
        "grad_verts": gv_tot.reshape(nu, ny1, 3),
        "grad_verts_norm": gv_norm.reshape(nu, ny1, 3),
        "grad_verts_at": gv_at.reshape(nu, ny1, 3),
        "geom": geom,
        "mesh": mesh,
        "lse_est_k": lse_k,
        "tmax_est_k": tmax_k,
        "theta_bot_est": theta_bot,
        "bot_se_mean_k": bot_se,
        "bot_grid_adj": bot_grid_adj,
        "vr_bot": float(vr_bot),
        "vr_pri": float(np.mean(vr_pri_list)),
        "vr_adj": float(np.mean(vr_adj_list)),
        "mean_steps": steps_sum / k_splits,
        "truncations": trunc_sum,
        "elapsed_s": time.perf_counter() - t0,
        "s1_s": s1_s,
        "s2_s": s2_s,
        "s3_s": s3_s,
    }


def fin_directional_derivative(
    res: dict[str, object],
    delta_params: FinParams,
) -> dict[str, float]:
    """Compute exact <dJ/dFinParams, delta_params> and replicate SE if n_se_splits > 1."""
    def _dot(g: FinParams, d: FinParams) -> float:
        return float(
            np.sum(g.c_modes * d.c_modes)
            + np.sum(g.w_modes * d.w_modes)
            + np.sum(g.hb_modes * d.hb_modes)
            + np.sum(g.ht_modes * d.ht_modes)
        )

    tot = _dot(res["grad_params"], delta_params)  # type: ignore[arg-type]
    splits: list[FinParams] = res["grad_splits"]  # type: ignore[assignment]
    if len(splits) > 1:
        vals = np.array([_dot(gk, delta_params) for gk in splits], dtype=np.float64)
        se = float(np.std(vals, ddof=1) / math.sqrt(len(vals)))
    else:
        se = float("nan")
    return {"total": tot, "se": se}


def fin_smoothness_penalty_and_grad(
    params: FinParams,
    cfg: FinDesignConfig,
    *,
    lam_c_curv: float = 0.0,
    lam_w_curv: float = 0.0,
    lam_hb_curv: float = 0.0,
    lam_ht_curv: float = 0.0,
) -> tuple[float, FinParams]:
    """Spectral H^2 smoothness regularizer on cosine modes (keeps fins silky-smooth & CNC-clean)."""
    m_y = np.arange(cfg.my_modes, dtype=np.float64)
    w_y = (m_y ** 4)  # Penalizes high-frequency curvature along y (DC m=0 unpenalized!)

    gc = (lam_c_curv * w_y[None, :]) * params.c_modes
    gw = (lam_w_curv * w_y[None, :]) * params.w_modes

    pb = np.arange(cfg.kbx, dtype=np.float64)[:, None]
    qb = np.arange(cfg.kby, dtype=np.float64)[None, :]
    wb = (pb * pb + qb * qb) ** 2
    ghb = (lam_hb_curv * wb) * params.hb_modes

    pt = np.arange(cfg.ktx, dtype=np.float64)[:, None]
    qt = np.arange(cfg.kty, dtype=np.float64)[None, :]
    wt = (pt * pt + qt * qt) ** 2
    ght = (lam_ht_curv * wt) * params.ht_modes

    energy = 0.5 * float(
        np.sum(gc * params.c_modes)
        + np.sum(gw * params.w_modes)
        + np.sum(ghb * params.hb_modes)
        + np.sum(ght * params.ht_modes)
    )
    return energy, FinParams(c_modes=gc, w_modes=gw, hb_modes=ghb, ht_modes=ght)



def build_homogenized_fin_spline(
    params: FinParams,
    cfg: FinDesignConfig,
    spec: HeatsinkSpec,
    *,
    bot_flux_grid: np.ndarray | None = None,
    nx: int = 25,
    ny: int = 25,
    nz: int = 13,
) -> BSpline3D:
    """Fast (<5 ms) analytic homogenized 3D thermal prior for DR.Walk control variates on fin heatsinks.

    Solves a smooth 3D macroscopic Poisson/Robin approximation over [0, lx] x [0, ly] x [0, z_hi]
    capturing both lateral spreading over the V100 macros and vertical decay along fin height.
    Because DR.Walk is strictly unbiased for ANY C^2 spline, this smooth prior yields strong
    variance reduction without needing neural weights or resolving individual fin walls.
    """
    from scipy.fft import dctn, idctn

    L = max(spec.lx, spec.ly)
    lx_d = spec.lx / L
    ly_d = spec.ly / L
    z_hi_d = (cfg.h_max + 0.004) / L

    xs = np.linspace(0.0, spec.lx, nx)
    ys = np.linspace(0.0, spec.ly, ny)
    zs = np.linspace(0.0, cfg.h_max + 0.004, nz)

    if bot_flux_grid is None:
        xx, yy = np.meshgrid(xs, ys, indexing="ij")
        q_bot = np.zeros((nx, ny), dtype=np.float64)
        for m in spec.macros():
            in_m = (xx >= m.x0) & (xx <= m.x1) & (yy >= m.y0) & (yy <= m.y1)
            q_bot[in_m] += (L / spec.k_cu) * m.heat_flux
    else:
        bx, by_g = bot_flux_grid.shape
        ix = np.clip((xs / spec.lx * bx).astype(int), 0, bx - 1)
        iy = np.clip((ys / spec.ly * by_g).astype(int), 0, by_g - 1)
        q_bot = bot_flux_grid[ix[:, None], iy[None, :]].astype(np.float64)

    geom = compute_fin_geometry(params, cfg)
    eta_eff = 0.72
    mu_d = spec.mu_top * L
    mu_eff = mu_d * geom.area_ratio * eta_eff
    h_eff_d = (geom.volume_cm3 * 1e-6 / (spec.lx * spec.ly)) / L

    q_hat = dctn(q_bot, type=2, norm="ortho")
    kx = np.pi * np.arange(nx) / lx_d
    ky = np.pi * np.arange(ny) / ly_d
    lam = np.sqrt(kx[:, None] ** 2 + ky[None, :] ** 2)

    u_zyx = np.empty((nz, ny, nx), dtype=np.float64)
    zd = zs / L
    lam_safe = np.where(lam > 1e-12, lam, 1.0)
    for iz, z_val in enumerate(zd):
        dz = h_eff_d - z_val
        num = np.cosh(lam_safe * np.maximum(dz, 0.0)) + (mu_eff / lam_safe) * np.sinh(lam_safe * np.maximum(dz, 0.0))
        den = lam_safe * np.sinh(lam_safe * h_eff_d) + mu_eff * np.cosh(lam_safe * h_eff_d)
        u_hat = np.where(
            lam > 1e-12,
            q_hat * (num / np.maximum(den, 1e-12)),
            q_hat * (1.0 / mu_eff + np.maximum(dz, 0.0)),
        )
        if dz < 0.0:
            fin_decay = math.exp(dz * math.sqrt(max(mu_eff / max(h_eff_d, 0.05), 0.1)))
            u_hat = u_hat * fin_decay
        u_xy = idctn(u_hat, type=2, norm="ortho")
        u_zyx[iz] = u_xy.T

    return BSpline3D.from_samples(
        u_zyx,
        x_bounds=(0.0, lx_d),
        y_bounds=(0.0, ly_d),
        z_bounds=(0.0, z_hi_d),
        sobolev_alpha_xy=0.05,
        sobolev_alpha_z=0.02,
        neumann_xy=True,
    )
