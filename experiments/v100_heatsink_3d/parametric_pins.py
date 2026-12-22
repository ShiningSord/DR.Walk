"""Parametric 15x15 Vertical Square Pin-Fin Copper Heatsink + Exact Moving-Robin Metal Adjoint.

Represents an authentic, ultra-sleek 15x15 vertical copper pin-fin heatsink inside the fixed
60 x 60 x 15.0 mm bounding box (3.0 mm crisp flat copper baseplate, exact 90-degree vertical pins):
  - Exact N_x x N_y = 15 x 15 = 225 vertical square copper pins (IDENTICAL pin count to PFHS!)
  - Smooth rectilinear column/row centers (cx_0..cx_14, cy_0..cy_14) preserving clean unobstructed
    straight airflow corridors in both x and y with strict g_x >= g_min, g_y >= g_min (1.0 mm)!
  - Smooth 2D Neumann cosine-mode pin width w(x, y) in [w_min, w_max] (default [1.2, 3.0] mm)
  - Smooth 2D Neumann cosine-mode pin top height h(x, y) in [h_pin_min, 15.0] mm (default [5.0, 15.0] mm)
  - Strict copper volume budget V <= 21.60 cm^3 (identical to or strictly less than uniform PFHS!)

Triangulates as a 100% conforming, zero-T-junction, watertight 3D surface LBVH (5,850 interior
triangles + exterior horizontal skirt -> zero open edges) and reuses our exact H_Omega-free
weak-form triangle-mesh Moving-Robin shape derivative on Apple Silicon Metal!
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
from .parametric_fins import _cosine_basis_1d, _eval_cosine_2d, assemble_general_mesh_shape_grad


@dataclass(frozen=True)
class PinDesignConfig:
    """Engineering & manufacturability constraints for 15x15 pin-fin copper heatsink."""

    lx: float = 0.060
    ly: float = 0.060
    nx_pin: int = 15
    ny_pin: int = 15
    h_base: float = 0.0030         # Crisp 3.0 mm flat copper baseplate (matches PFHS exactly)
    h_pin_min: float = 0.0050      # Minimum total height at outer pins (2.0 mm proud above base)
    h_max: float = 0.0150          # Fixed 15.0 mm bounding-box ceiling
    w_min: float = 0.0012          # Minimum manufacturable square pin width (1.2 mm)
    w_max: float = 0.0030          # Maximum pin width (3.0 mm)
    g_min: float = 0.0010          # Minimum straight air-corridor clearance in both x and y (1.0 mm)
    g_wall: float = 0.0008         # Minimum margin to outer box walls x=0,Lx, y=0,Ly
    # Smooth 2D Neumann cosine mode counts for w(x, y) and h(x, y)
    kwx: int = 5
    kwy: int = 5
    khx: int = 5
    khy: int = 5
    # Vertical subdivisions along each pin wall (2 strips -> mid-wall node captures vertical gradient!)
    nz_wall: int = 2


@dataclass
class PinParams:
    """Compact design parameters for the 15x15 sculpted copper pin-fin array."""

    cx: np.ndarray       # (nx_pin,) column centerline x-coordinates [m]
    cy: np.ndarray       # (ny_pin,) row centerline y-coordinates [m]
    w_modes: np.ndarray  # (kwx, kwy) 2D cosine modes for pin width w(x, y) [m]
    h_modes: np.ndarray  # (khx, khy) 2D cosine modes for pin total height h(x, y) [m]

    def copy(self) -> "PinParams":
        return PinParams(
            cx=self.cx.copy(),
            cy=self.cy.copy(),
            w_modes=self.w_modes.copy(),
            h_modes=self.h_modes.copy(),
        )

    @classmethod
    def uniform_pfhs(
        cls,
        cfg: PinDesignConfig,
        *,
        w_init: float = 0.0020,
        h_init: float = 0.0150,
    ) -> "PinParams":
        """Exact classical DiffCool-density 15x15 PFHS (pitch 4.0 mm, w=2.0 mm, g=2.0 mm, V=21.60 cm^3)."""
        cx = (np.arange(cfg.nx_pin, dtype=np.float64) + 0.5) * (cfg.lx / cfg.nx_pin)
        cy = (np.arange(cfg.ny_pin, dtype=np.float64) + 0.5) * (cfg.ly / cfg.ny_pin)
        w_modes = np.zeros((cfg.kwx, cfg.kwy), dtype=np.float64)
        w_modes[0, 0] = float(w_init)
        h_modes = np.zeros((cfg.khx, cfg.khy), dtype=np.float64)
        h_modes[0, 0] = float(h_init)
        return cls(cx=cx, cy=cy, w_modes=w_modes, h_modes=h_modes)


def _pava_project_centers(
    centers: np.ndarray,
    max_widths: np.ndarray,
    length: float,
    g_min: float,
    g_wall: float,
) -> np.ndarray:
    """Exact L2 PAVA projection of 1D pin row/col centers satisfying gap >= g_min & margin >= g_wall."""
    n = len(centers)
    offsets = np.zeros(n, dtype=np.float64)
    for k in range(1, n):
        offsets[k] = offsets[k - 1] + 0.5 * (max_widths[k - 1] + max_widths[k]) + g_min
    lo = g_wall + 0.5 * max_widths[0]
    hi = length - g_wall - 0.5 * max_widths[-1] - offsets[-1]
    if hi < lo:
        # Uniformly distribute if widths are tight
        span = max(0.0, length - 2.0 * g_wall - np.sum(max_widths))
        gap = span / max(1, n - 1)
        out = np.empty(n, dtype=np.float64)
        cur = g_wall
        for k in range(n):
            out[k] = cur + 0.5 * max_widths[k]
            cur += max_widths[k] + gap
        return out

    u = np.asarray(centers, dtype=np.float64) - offsets
    blocks: list[list[float]] = []
    for val in u:
        blocks.append([float(val), 1.0])
        while len(blocks) >= 2 and blocks[-2][0] / blocks[-2][1] > blocks[-1][0] / blocks[-1][1]:
            b1 = blocks.pop()
            blocks[-1][0] += b1[0]
            blocks[-1][1] += b1[1]
    u_proj = np.empty(n, dtype=np.float64)
    idx = 0
    for s_val, cnt in blocks:
        m = float(np.clip(s_val / cnt, lo, hi))
        c_int = int(cnt)
        u_proj[idx : idx + c_int] = m
        idx += c_int
    return u_proj + offsets


def _project_2d_cosine_bounds(
    modes: np.ndarray,
    lx: float,
    ly: float,
    lo: float,
    hi: float,
    n_chk: int = 33,
) -> np.ndarray:
    """Project 2D Neumann cosine modes cleanly into [lo, hi] with zero Gibbs collapse."""
    kx, ky = modes.shape
    xs = np.linspace(0.0, lx, n_chk)
    ys = np.linspace(0.0, ly, n_chk)
    bx = _cosine_basis_1d(xs, lx, kx)
    by = _cosine_basis_1d(ys, ly, ky)
    w = np.ones(n_chk); w[0] = w[-1] = 0.5; w /= np.sum(w)
    bx_p = np.linalg.pinv(bx * np.sqrt(w)[:, None]) * np.sqrt(w)[None, :]
    by_p = np.linalg.pinv(by * np.sqrt(w)[:, None]) * np.sqrt(w)[None, :]

    m = modes.copy()
    for _ in range(3):
        g = bx @ m @ by.T
        g = np.clip(g, lo, hi)
        m = bx_p @ g @ by_p.T

    g = bx @ m @ by.T
    excess_hi = float(np.max(g - hi))
    if excess_hi > 0.0:
        m[0, 0] -= excess_hi
        g = bx @ m @ by.T
    deficit_lo = float(np.min(g - lo))
    if deficit_lo < -1e-7:
        # Scale AC gently around feasible DC midpoint so BOTH lo and hi hold strictly!
        dc = float(np.clip(m[0, 0], lo + 1e-6, hi - 1e-6))
        ac = m.copy(); ac[0, 0] = 0.0
        ac_g = bx @ ac @ by.T
        s = 1.0
        if np.min(ac_g) < 0.0:
            s = min(s, (dc - lo) / max(-float(np.min(ac_g)), 1e-12))
        if np.max(ac_g) > 0.0:
            s = min(s, (hi - dc) / max(float(np.max(ac_g)), 1e-12))
        s = max(0.0, min(1.0, s))
        m = ac * s
        m[0, 0] = dc
    return m


def eval_pin_arrays(params: PinParams, cfg: PinDesignConfig) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate per-pin (cx_grid, cy_grid, w_ij, h_ij) each of shape (nx_pin, ny_pin)."""
    xx, yy = np.meshgrid(params.cx, params.cy, indexing="ij")
    w_ij, _, _ = _eval_cosine_2d(params.w_modes, xx, yy, cfg.lx, cfg.ly)
    h_ij, _, _ = _eval_cosine_2d(params.h_modes, xx, yy, cfg.lx, cfg.ly)
    return xx, yy, w_ij, h_ij


def pin_volume_cm3(params: PinParams, cfg: PinDesignConfig) -> float:
    """Exact analytic copper volume [cm^3] of baseplate + all 15x15 vertical square pins."""
    _, _, w_ij, h_ij = eval_pin_arrays(params, cfg)
    v_base = cfg.lx * cfg.ly * cfg.h_base
    v_pins = float(np.sum((w_ij ** 2) * np.maximum(0.0, h_ij - cfg.h_base)))
    return (v_base + v_pins) * 1e6


def project_pin_params(
    params: PinParams,
    cfg: PinDesignConfig,
    *,
    max_volume_cm3: float | None = 21.600,
) -> PinParams:
    """Enforce exact width, height, straight-corridor gap >= g_min, and optional copper volume cap."""
    w_m = _project_2d_cosine_bounds(params.w_modes, cfg.lx, cfg.ly, cfg.w_min, cfg.w_max)
    h_m = _project_2d_cosine_bounds(params.h_modes, cfg.lx, cfg.ly, cfg.h_pin_min, cfg.h_max)
    cx = params.cx.copy()
    cy = params.cy.copy()

    # Iterate twice so row/col max widths & centers are mutually feasible!
    for _ in range(3):
        xx, yy = np.meshgrid(cx, cy, indexing="ij")
        w_ij, _, _ = _eval_cosine_2d(w_m, xx, yy, cfg.lx, cfg.ly)
        w_ij = np.clip(w_ij, cfg.w_min, cfg.w_max)
        # Ensure sum of column max-widths + gaps fits in lx (and row max-widths in ly)
        col_w = np.max(w_ij, axis=1)
        row_w = np.max(w_ij, axis=0)
        max_sum_x = cfg.lx - 2.0 * cfg.g_wall - (cfg.nx_pin - 1) * cfg.g_min
        max_sum_y = cfg.ly - 2.0 * cfg.g_wall - (cfg.ny_pin - 1) * cfg.g_min
        if np.sum(col_w) > max_sum_x or np.sum(row_w) > max_sum_y:
            # Gently scale w_modes down toward w_min until guaranteed corridor-feasible
            ratio = min(
                (max_sum_x - cfg.nx_pin * cfg.w_min) / max(float(np.sum(col_w) - cfg.nx_pin * cfg.w_min), 1e-12),
                (max_sum_y - cfg.ny_pin * cfg.w_min) / max(float(np.sum(row_w) - cfg.ny_pin * cfg.w_min), 1e-12),
            )
            ratio = max(0.0, min(0.99, ratio))
            w_anchor = np.zeros_like(w_m); w_anchor[0, 0] = cfg.w_min
            w_m = w_anchor + ratio * (w_m - w_anchor)
            w_ij, _, _ = _eval_cosine_2d(w_m, xx, yy, cfg.lx, cfg.ly)
            col_w = np.max(w_ij, axis=1)
            row_w = np.max(w_ij, axis=0)
        cx = _pava_project_centers(cx, col_w, cfg.lx, cfg.g_min, cfg.g_wall)
        cy = _pava_project_centers(cy, row_w, cfg.ly, cfg.g_min, cfg.g_wall)

    out = PinParams(cx=cx, cy=cy, w_modes=w_m, h_modes=h_m)

    if max_volume_cm3 is not None and pin_volume_cm3(out, cfg) > max_volume_cm3:
        # Shrink smoothly toward minimum-volume anchor keeping centers cx, cy intact!
        w_min_m = np.zeros_like(out.w_modes); w_min_m[0, 0] = cfg.w_min
        h_min_m = np.zeros_like(out.h_modes); h_min_m[0, 0] = cfg.h_pin_min
        lo_t, hi_t = 0.0, 1.0
        for _ in range(28):
            mid = 0.5 * (lo_t + hi_t)
            cand = PinParams(
                cx=out.cx, cy=out.cy,
                w_modes=w_min_m + mid * (out.w_modes - w_min_m),
                h_modes=h_min_m + mid * (out.h_modes - h_min_m),
            )
            if pin_volume_cm3(cand, cfg) <= max_volume_cm3:
                lo_t = mid
            else:
                hi_t = mid
        out = PinParams(
            cx=out.cx, cy=out.cy,
            w_modes=w_min_m + lo_t * (out.w_modes - w_min_m),
            h_modes=h_min_m + lo_t * (out.h_modes - h_min_m),
        )
    return out


# ---------------------------------------------------------------------------
# Conforming Watertight 3D Pin-Fin Surface Mesh, Exact Probes & VJP
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PinSurfaceGeometry:
    """Conforming 0-open-edge 3D surface mesh for 15x15 vertical square pins + exact analytic VJP."""

    cfg: PinDesignConfig
    params: PinParams
    verts_flat: np.ndarray        # (N_v, 3) physical [m]
    faces_int: np.ndarray         # (N_t, 3) inward-into-copper triangle winding
    n_inward_vert: np.ndarray     # (N_v, 3) exact analytic inward bisector/trisector unit normals
    inv_cos_half: np.ndarray      # (N_v,) exact corner Robin pullback factor
    volume_cm3: float
    area_ratio: float
    min_gap_x_mm: float
    min_gap_y_mm: float
    min_w_mm: float
    max_w_mm: float
    min_h_mm: float
    max_h_mm: float
    # Precomputed geometry tables for exact VJP pullback
    tile_x: np.ndarray            # (nx_pin + 1,) tile boundary x [m]
    tile_y: np.ndarray            # (ny_pin + 1,) tile boundary y [m]
    w_ij: np.ndarray              # (nx_pin, ny_pin)
    h_ij: np.ndarray              # (nx_pin, ny_pin)


def compute_pin_geometry(params: PinParams, cfg: PinDesignConfig) -> PinSurfaceGeometry:
    """Build exact conforming watertight 3D triangle mesh for all nx_pin x ny_pin vertical pins."""
    nx, ny = cfg.nx_pin, cfg.ny_pin
    nz = cfg.nz_wall
    cx, cy = params.cx, params.cy
    xx, yy, w_ij, h_ij = eval_pin_arrays(params, cfg)

    # Tile grid lines X_0..X_nx, Y_0..Y_ny midway between adjacent pin centerlines (guaranteed strictly
    # inside the air gap between adjacent pins because gap >= g_min!)
    tile_x = np.empty(nx + 1, dtype=np.float64)
    tile_x[0] = 0.0
    tile_x[1:-1] = 0.5 * (cx[:-1] + cx[1:])
    tile_x[-1] = cfg.lx

    tile_y = np.empty(ny + 1, dtype=np.float64)
    tile_y[0] = 0.0
    tile_y[1:-1] = 0.5 * (cy[:-1] + cy[1:])
    tile_y[-1] = cfg.ly

    # Verify every pin sits strictly inside its tile!
    x_l = xx - 0.5 * w_ij
    x_r = xx + 0.5 * w_ij
    y_b = yy - 0.5 * w_ij
    y_t = yy + 0.5 * w_ij
    if (
        np.any(x_l <= tile_x[:-1, None] + 1e-6)
        or np.any(x_r >= tile_x[1:, None] - 1e-6)
        or np.any(y_b <= tile_y[None, :-1] + 1e-6)
        or np.any(y_t >= tile_y[None, 1:] - 1e-6)
    ):
        raise ValueError("Pin footprint crosses tile boundary; check project_pin_params!")

    # Vertex Layout:
    #   [0 .. (nx+1)*(ny+1)-1]: outer tile corners (tile_x[I], tile_y[J], h_base)
    #   For each pin p = i*ny + j:
    #     (nz + 1) vertical rings of 4 corners ordered CCW around pin in xy:
    #       c=0: (x_L, y_B)  c=1: (x_R, y_B)  c=2: (x_R, y_T)  c=3: (x_L, y_T)
    #     ring r = 0..nz at z = h_base + (r / nz) * (h_ij - h_base)
    n_tile_v = (nx + 1) * (ny + 1)
    v_per_pin = 4 * (nz + 1)
    n_vert = n_tile_v + nx * ny * v_per_pin

    verts = np.empty((n_vert, 3), dtype=np.float64)
    nin = np.empty((n_vert, 3), dtype=np.float64)
    inv_cos = np.ones(n_vert, dtype=np.float64)

    # 1. Tile boundary corner vertices on flat baseplate (inward normal = (0, 0, -1))
    tx_g, ty_g = np.meshgrid(tile_x, tile_y, indexing="ij")
    verts[:n_tile_v, 0] = tx_g.ravel()
    verts[:n_tile_v, 1] = ty_g.ravel()
    verts[:n_tile_v, 2] = cfg.h_base
    nin[:n_tile_v] = (0.0, 0.0, -1.0)
    inv_cos[:n_tile_v] = 1.0

    # Exact inward bisector/trisector unit vectors for the 4 CCW pin corners:
    # c=0 (x_L,y_B): inside pin is (+x,+y); c=1 (x_R,y_B): (-x,+y); c=2 (x_R,y_T): (-x,-y); c=3 (x_L,y_T): (+x,-y)
    sx_c = np.array([+1.0, -1.0, -1.0, +1.0])
    sy_c = np.array([+1.0, +1.0, -1.0, -1.0])
    s2 = 1.0 / math.sqrt(2.0)
    s3 = 1.0 / math.sqrt(3.0)

    def tile_vid(I: int, J: int) -> int:
        return I * (ny + 1) + J

    def pin_vid(i: int, j: int, r: int, c: int) -> int:
        return n_tile_v + (i * ny + j) * v_per_pin + r * 4 + c

    faces: list[tuple[int, int, int]] = []

    for i in range(nx):
        for j in range(ny):
            xl, xr = float(x_l[i, j]), float(x_r[i, j])
            yb, yt = float(y_b[i, j]), float(y_t[i, j])
            ht = float(h_ij[i, j])
            px = (xl, xr, xr, xl)
            py = (yb, yb, yt, yt)

            for r in range(nz + 1):
                z_r = cfg.h_base + (r / nz) * (ht - cfg.h_base)
                for c in range(4):
                    vid = pin_vid(i, j, r, c)
                    verts[vid] = (px[c], py[c], z_r)
                    if r == 0 or r == nz:
                        # Concave pin-base corner (r=0) and convex pin-top corner (r=nz):
                        # exact 3-face inward trisector (+-1, +-1, -1) / sqrt(3)!
                        nin[vid] = (sx_c[c] * s3, sy_c[c] * s3, -s3)
                        inv_cos[vid] = math.sqrt(3.0)
                    else:
                        # Vertical pin edge (0 < r < nz): exact 2-face inward bisector (+-1, +-1, 0) / sqrt(2)!
                        nin[vid] = (sx_c[c] * s2, sy_c[c] * s2, 0.0)
                        inv_cos[vid] = math.sqrt(2.0)

            # Floor ring: 4 trapezoids around pin with INWARD normal (0, 0, -1)!
            # Note: cross(b-a, c-a).z < 0 for clockwise order in xy!
            t0 = tile_vid(i, j)         # (X0, Y0)
            t1 = tile_vid(i + 1, j)     # (X1, Y0)
            t2 = tile_vid(i + 1, j + 1) # (X1, Y1)
            t3 = tile_vid(i, j + 1)     # (X0, Y1)
            b0 = pin_vid(i, j, 0, 0)    # (xL, yB)
            b1 = pin_vid(i, j, 0, 1)    # (xR, yB)
            b2 = pin_vid(i, j, 0, 2)    # (xR, yT)
            b3 = pin_vid(i, j, 0, 3)    # (xL, yT)
            # Outer CW -> Inner CCW gives downward (0,0,-1) normal:
            # e.g. bottom trap: (t0, b0, b1) & (t0, b1, t1)
            # Check (t0->b0) x (t0->b1): (+dx, +dy, 0) x (+dx2, +dy, 0) = (0, 0, (dx-dx2)*dy) < 0! EXACT!
            for (o0, o1, i0, i1) in ((t0, t1, b0, b1), (t1, t2, b1, b2), (t2, t3, b2, b3), (t3, t0, b3, b0)):
                faces.append((o0, i0, i1))
                faces.append((o0, i1, o1))

            # 4 vertical pin walls (nz strips each) with INWARD-INTO-PIN normals!
            # Side s: corner c0=s -> c1=(s+1)%4 (CCW around pin), going up r -> r+1:
            # Check side 0 (front y=yB, inward +y): (p00, p01, p11) where p00=(xL,z0), p01=(xR,z0), p11=(xR,z1):
            # (p01-p00) x (p11-p00) = (+x,0,0) x (+x,0,+z) = (0, -xz, 0) -> OUTWARD (-y)!
            # So reverse winding: (p00, p11, p01) and (p00, p10, p11) -> INWARD (+y)!
            for r in range(nz):
                for s in range(4):
                    c0 = s
                    c1 = (s + 1) % 4
                    p00 = pin_vid(i, j, r, c0)
                    p01 = pin_vid(i, j, r, c1)
                    p10 = pin_vid(i, j, r + 1, c0)
                    p11 = pin_vid(i, j, r + 1, c1)
                    faces.append((p00, p11, p01))
                    faces.append((p00, p10, p11))

            # Pin top cap at r = nz with INWARD normal (0, 0, -1): CW order (u0, u3, u2) & (u0, u2, u1)
            u0 = pin_vid(i, j, nz, 0)
            u1 = pin_vid(i, j, nz, 1)
            u2 = pin_vid(i, j, nz, 2)
            u3 = pin_vid(i, j, nz, 3)
            faces.append((u0, u3, u2))
            faces.append((u0, u2, u1))

    faces_int = np.asarray(faces, dtype=np.int64)
    p = verts[faces_int]
    cr = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    cr_len = np.linalg.norm(cr, axis=1)
    if np.any(~(cr_len > 1e-16)):
        raise ValueError("Degenerate triangle in PinSurfaceGeometry")
    tri_areas = 0.5 * cr_len
    tri_normals = cr / cr_len[:, None]

    vol_m3 = float(np.sum(np.mean(p[:, :, 2], axis=1) * (-tri_normals[:, 2]) * tri_areas))
    area_ratio = float(np.sum(tri_areas) / (cfg.lx * cfg.ly))

    gx = np.min(x_l[1:, :] - x_r[:-1, :])
    gy = np.min(y_b[:, 1:] - y_t[:, :-1])
    gx = min(float(gx), float(np.min(x_l[0, :])), float(np.min(cfg.lx - x_r[-1, :])))
    gy = min(float(gy), float(np.min(y_b[:, 0])), float(np.min(cfg.ly - y_t[:, -1])))

    return PinSurfaceGeometry(
        cfg=cfg,
        params=params,
        verts_flat=verts,
        faces_int=faces_int,
        n_inward_vert=nin,
        inv_cos_half=inv_cos,
        volume_cm3=vol_m3 * 1e6,
        area_ratio=area_ratio,
        min_gap_x_mm=gx * 1e3,
        min_gap_y_mm=gy * 1e3,
        min_w_mm=float(np.min(w_ij) * 1e3),
        max_w_mm=float(np.max(w_ij) * 1e3),
        min_h_mm=float(np.min(h_ij) * 1e3),
        max_h_mm=float(np.max(h_ij) * 1e3),
        tile_x=tile_x,
        tile_y=tile_y,
        w_ij=w_ij,
        h_ij=h_ij,
    )


def build_pin_lbvh(
    geom: PinSurfaceGeometry,
    *,
    skirt_width: float = 0.20,
) -> TopSurfaceLBVH:
    """Build watertight Metal TopSurfaceLBVH for the 15x15 pin array with horizontal perimeter skirt."""
    cfg = geom.cfg
    L = max(cfg.lx, cfg.ly)
    nx, ny = cfg.nx_pin, cfg.ny_pin
    lx_d = cfg.lx / L
    ly_d = cfg.ly / L
    zb_d = cfg.h_base / L

    verts_list = [geom.verts_flat / L]
    tx_d = geom.tile_x / L
    ty_d = geom.tile_y / L

    # Add exterior horizontal skirt ring at z = h_base around all 4 box edges so 100% of interior edges have adj >= 0!
    # Outer ring vertices matching tile_x (nx+1) and tile_y (ny+1) plus 4 outer corners:
    n_base = len(geom.verts_flat)
    sk_verts: list[tuple[float, float, float]] = []

    def add_sv(x: float, y: float) -> int:
        idx = n_base + len(sk_verts)
        sk_verts.append((x, y, zb_d))
        return idx

    bot_out = [add_sv(float(tx_d[I]), -skirt_width) for I in range(nx + 1)]
    top_out = [add_sv(float(tx_d[I]), ly_d + skirt_width) for I in range(nx + 1)]
    lft_out = [add_sv(-skirt_width, float(ty_d[J])) for J in range(ny + 1)]
    rgt_out = [add_sv(lx_d + skirt_width, float(ty_d[J])) for J in range(ny + 1)]
    c_bl = add_sv(-skirt_width, -skirt_width)
    c_br = add_sv(lx_d + skirt_width, -skirt_width)
    c_tr = add_sv(lx_d + skirt_width, ly_d + skirt_width)
    c_tl = add_sv(-skirt_width, ly_d + skirt_width)

    def tvid(I: int, J: int) -> int:
        return I * (ny + 1) + J

    sk_faces: list[tuple[int, int, int]] = []
    # Every skirt quad uses inward downward normal (0, 0, -1): CW in xy!
    # Bottom edge (y=0 -> y=-skirt):
    for I in range(nx):
        a, b, c, d = bot_out[I], bot_out[I + 1], tvid(I + 1, 0), tvid(I, 0)
        sk_faces.append((a, d, c)); sk_faces.append((a, c, b))
    # Top edge (y=ly -> y=ly+skirt):
    for I in range(nx):
        a, b, c, d = tvid(I, ny), tvid(I + 1, ny), top_out[I + 1], top_out[I]
        sk_faces.append((a, d, c)); sk_faces.append((a, c, b))
    # Left edge (x=-skirt -> x=0):
    for J in range(ny):
        a, b, c, d = lft_out[J], tvid(0, J), tvid(0, J + 1), lft_out[J + 1]
        sk_faces.append((a, d, c)); sk_faces.append((a, c, b))
    # Right edge (x=lx -> x=lx+skirt):
    for J in range(ny):
        a, b, c, d = tvid(nx, J), rgt_out[J], rgt_out[J + 1], tvid(nx, J + 1)
        sk_faces.append((a, d, c)); sk_faces.append((a, c, b))
    # 4 corner squares:
    for a, b, c, d in (
        (c_bl, bot_out[0], tvid(0, 0), lft_out[0]),
        (bot_out[nx], c_br, rgt_out[0], tvid(nx, 0)),
        (tvid(nx, ny), rgt_out[ny], c_tr, top_out[nx]),
        (lft_out[ny], tvid(0, ny), top_out[0], c_tl),
    ):
        sk_faces.append((a, d, c)); sk_faces.append((a, c, b))

    verts = np.vstack([verts_list[0], np.asarray(sk_verts, dtype=np.float64)]).astype(np.float32)
    interior_tri_count = len(geom.faces_int)
    f = np.vstack([geom.faces_int, np.asarray(sk_faces, dtype=np.int64)])
    count = len(f)

    positions = verts[f]
    p64 = positions.astype(np.float64)
    cr = np.cross(p64[:, 1] - p64[:, 0], p64[:, 2] - p64[:, 0])
    nlen = np.linalg.norm(cr, axis=1)
    if np.any(~(nlen > 0.0)):
        raise ValueError("Pin LBVH has degenerate triangles")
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

    if np.any(adjacent[:interior_tri_count] < 0):
        n_open = int(np.sum(adjacent[:interior_tri_count] < 0))
        raise RuntimeError(f"Pin LBVH interior has {n_open} open boundary edges!")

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


def pullback_pin_vertex_grad(geom: PinSurfaceGeometry, grad_verts: np.ndarray) -> PinParams:
    """Exact analytic vector-Jacobian product pulling dJ/dverts [K/m] back to PinParams."""
    cfg = geom.cfg
    params = geom.params
    nx, ny, nz = cfg.nx_pin, cfg.ny_pin, cfg.nz_wall
    n_tile_v = (nx + 1) * (ny + 1)
    v_per_pin = 4 * (nz + 1)

    grad_cx = np.zeros(nx, dtype=np.float64)
    grad_cy = np.zeros(ny, dtype=np.float64)
    grad_w_ij = np.zeros((nx, ny), dtype=np.float64)
    grad_h_ij = np.zeros((nx, ny), dtype=np.float64)

    # 1. Tile corner vertices: tile_x[I] = 0.5*(cx[I-1] + cx[I]) for 1 <= I <= nx-1 (and similarly tile_y)
    gv_tile = grad_verts[:n_tile_v].reshape(nx + 1, ny + 1, 3)
    for I in range(1, nx):
        s_x = float(np.sum(gv_tile[I, :, 0]))
        grad_cx[I - 1] += 0.5 * s_x
        grad_cx[I] += 0.5 * s_x
    for J in range(1, ny):
        s_y = float(np.sum(gv_tile[:, J, 1]))
        grad_cy[J - 1] += 0.5 * s_y
        grad_cy[J] += 0.5 * s_y

    # 2. Pin vertices: x_c = cx[i] +- 0.5*w[i,j], y_c = cy[j] +- 0.5*w[i,j], z_r = h_base + (r/nz)*(h[i,j]-h_base)
    gv_pins = grad_verts[n_tile_v:].reshape(nx, ny, nz + 1, 4, 3)
    sign_x = np.array([-0.5, +0.5, +0.5, -0.5])[None, None, None, :]
    sign_y = np.array([-0.5, -0.5, +0.5, +0.5])[None, None, None, :]
    frac_r = (np.arange(nz + 1, dtype=np.float64) / nz)[None, None, :, None]

    # Direct cx, cy, w_ij, h_ij contributions from pin vertices
    grad_cx_pin = np.sum(gv_pins[:, :, :, :, 0], axis=(1, 2, 3))
    grad_cy_pin = np.sum(gv_pins[:, :, :, :, 1], axis=(0, 2, 3))
    grad_cx += grad_cx_pin
    grad_cy += grad_cy_pin

    grad_w_ij = np.sum(gv_pins[:, :, :, :, 0] * sign_x + gv_pins[:, :, :, :, 1] * sign_y, axis=(2, 3))
    grad_h_ij = np.sum(gv_pins[:, :, :, :, 2] * frac_r, axis=(2, 3))

    # 3. Pull (grad_w_ij, grad_h_ij) through w(cx[i], cy[j]) and h(cx[i], cy[j]) to (w_modes, h_modes, cx, cy)!
    xx, yy = np.meshgrid(params.cx, params.cy, indexing="ij")

    def _pull_cosine_2d(
        modes: np.ndarray,
        g_val: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        kx, ky = modes.shape
        px = np.arange(kx, dtype=np.float64)
        qy = np.arange(ky, dtype=np.float64)
        cx_b = np.cos(math.pi * (xx[:, :, None] / cfg.lx) * px)
        sx_b = -np.sin(math.pi * (xx[:, :, None] / cfg.lx) * px) * (math.pi * px / cfg.lx)
        cy_b = np.cos(math.pi * (yy[:, :, None] / cfg.ly) * qy)
        sy_b = -np.sin(math.pi * (yy[:, :, None] / cfg.ly) * qy) * (math.pi * qy / cfg.ly)
        g_modes = np.einsum("ij,ijp,ijq->pq", g_val, cx_b, cy_b)
        dfdx = np.sum(np.tensordot(sx_b, modes, axes=([-1], [0])) * cy_b, axis=-1)
        dfdy = np.sum(np.tensordot(cx_b, modes, axes=([-1], [0])) * sy_b, axis=-1)
        g_x_imp = np.sum(g_val * dfdx, axis=1)
        g_y_imp = np.sum(g_val * dfdy, axis=0)
        return g_modes, g_x_imp, g_y_imp

    g_wm, gcx_w, gcy_w = _pull_cosine_2d(params.w_modes, grad_w_ij)
    g_hm, gcx_h, gcy_h = _pull_cosine_2d(params.h_modes, grad_h_ij)
    grad_cx += gcx_w + gcx_h
    grad_cy += gcy_w + gcy_h

    return PinParams(cx=grad_cx, cy=grad_cy, w_modes=g_wm, h_modes=g_hm)


def build_pin_surface_probes(
    geom: PinSurfaceGeometry,
    mesh: TopSurfaceLBVH,
    *,
    delta_n: float = 1.5e-4,
    wall_eps: float = 1.5e-4,
    backend: str = "metal",
) -> tuple[np.ndarray, np.ndarray]:
    """Construct verified interior probes strictly beneath every vertex of the 15x15 pin surface."""
    cfg = geom.cfg
    L = mesh.scale_l
    lx_d, ly_d = cfg.lx / L, cfg.ly / L
    vd = geom.verts_flat / L
    nin = geom.n_inward_vert

    pts = vd + delta_n * nin
    pts[:, 0] = np.clip(pts[:, 0], wall_eps, lx_d - wall_eps)
    pts[:, 1] = np.clip(pts[:, 1], wall_eps, ly_d - wall_eps)
    pts[:, 2] = np.maximum(pts[:, 2], wall_eps)

    out_dir = (-nin).astype(np.float32)
    d_out = lbvh_ray_dist(mesh, pts.astype(np.float32), out_dir, limit=0.05, ignore_tri=-1, backend=backend)
    bad = (~np.isfinite(d_out)) | (d_out <= 1e-6) | (d_out > 0.01)
    if np.any(bad):
        pts[bad] = vd[bad] + (0.4 * delta_n) * nin[bad]
        pts[bad, 0] = np.clip(pts[bad, 0], wall_eps, lx_d - wall_eps)
        pts[bad, 1] = np.clip(pts[bad, 1], wall_eps, ly_d - wall_eps)
        pts[bad, 2] = np.maximum(pts[bad, 2], wall_eps)
        d_out2 = lbvh_ray_dist(mesh, pts.astype(np.float32), out_dir, limit=0.05, ignore_tri=-1, backend=backend)
        bad2 = (~np.isfinite(d_out2)) | (d_out2 <= 1e-6) | (d_out2 > 0.01)
        if np.any(bad2):
            raise RuntimeError(f"{int(np.sum(bad2))} pin surface probes failed interior check!")

    return pts.astype(np.float32), (delta_n * geom.inv_cos_half)


def build_homogenized_pin_spline(
    geom: PinSurfaceGeometry,
    spec: HeatsinkSpec,
    *,
    bot_flux_grid: np.ndarray | None = None,
    nx: int = 25,
    ny: int = 25,
    nz: int = 13,
) -> BSpline3D:
    """Fast (<5 ms) homogenized 3D thermal prior for DR.Walk control variates on pin-fin heatsinks."""
    from scipy.fft import dctn, idctn

    L = max(spec.lx, spec.ly)
    lx_d, ly_d = spec.lx / L, spec.ly / L
    z_hi_d = (geom.cfg.h_max + 0.004) / L

    xs = np.linspace(0.0, spec.lx, nx)
    ys = np.linspace(0.0, spec.ly, ny)
    zs = np.linspace(0.0, geom.cfg.h_max + 0.004, nz)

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

    mu_d = spec.mu_top * L
    mu_eff = mu_d * geom.area_ratio * 0.72
    h_eff_d = (geom.volume_cm3 * 1e-6 / (spec.lx * spec.ly)) / L

    q_hat = dctn(q_bot, type=2, norm="ortho")
    kx = np.pi * np.arange(nx) / lx_d
    ky = np.pi * np.arange(ny) / ly_d
    lam = np.sqrt(kx[:, None] ** 2 + ky[None, :] ** 2)
    lam_safe = np.where(lam > 1e-12, lam, 1.0)

    u_zyx = np.empty((nz, ny, nx), dtype=np.float64)
    for iz, z_val in enumerate(zs / L):
        dz = h_eff_d - z_val
        num = np.cosh(lam_safe * np.maximum(dz, 0.0)) + (mu_eff / lam_safe) * np.sinh(lam_safe * np.maximum(dz, 0.0))
        den = lam_safe * np.sinh(lam_safe * h_eff_d) + mu_eff * np.cosh(lam_safe * h_eff_d)
        u_hat = np.where(
            lam > 1e-12,
            q_hat * (num / np.maximum(den, 1e-12)),
            q_hat * (1.0 / mu_eff + np.maximum(dz, 0.0)),
        )
        if dz < 0.0:
            u_hat = u_hat * math.exp(dz * math.sqrt(max(mu_eff / max(h_eff_d, 0.05), 0.1)))
        u_zyx[iz] = idctn(u_hat, type=2, norm="ortho").T

    return BSpline3D.from_samples(
        u_zyx,
        x_bounds=(0.0, lx_d),
        y_bounds=(0.0, ly_d),
        z_bounds=(0.0, z_hi_d),
        sobolev_alpha_xy=0.05,
        sobolev_alpha_z=0.02,
        neumann_xy=True,
    )


def compute_pin_shape_gradient(
    params: PinParams,
    cfg: PinDesignConfig,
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
    """Compute exact 3-stream-isolated Mode B Moving-Robin gradient dJ/dPinParams on Metal GPU."""
    t0 = time.perf_counter()
    geom = compute_pin_geometry(params, cfg)
    mesh = build_pin_lbvh(geom)
    prob = HeatsinkProblem.from_spec(spec, **(problem_kwargs or {}))
    macros_buf = pack_macros(spec.macros(), spec)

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
            raise RuntimeError(f"Pin bottom WoSt had {rb.bad_weights} bad weights")
        lse_k, tmax_k, bot_grid_adj = obs_grid.lse_and_adjoint_grid(theta_bot, spec.lse_tau)
    s1_s = time.perf_counter() - t_s1

    probes_3d, delta_eff = build_pin_surface_probes(geom, mesh, backend=backend)
    pull_scale = 1.0 / (1.0 + delta_eff * prob.mu_top)

    k_splits = max(1, int(n_se_splits))
    w_adj_k = max(1, walks_top_adj // k_splits)
    w_pri_k = max(1, walks_top_pri // k_splits)

    th_list, la_list = [], []
    grad_splits: list[PinParams] = []
    steps_sum, trunc_sum = 0.0, 0
    vr_pri_list, vr_adj_list = [], []
    s2_s, s3_s = 0.0, 0.0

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
            raise RuntimeError(f"Adjoint pin probes had {ra.bad_weights} bad weights")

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
            raise RuntimeError(f"Primal pin probes had {rp.bad_weights} bad weights")

        th_list.append(th_v)
        la_list.append(la_v)
        steps_sum += float(rp.mean_steps)
        trunc_sum += int(ra.truncations) + int(rp.truncations)
        vr_adj_list.append(vr_a)
        vr_pri_list.append(vr_p)

        gv_k, _, _ = assemble_general_mesh_shape_grad(
            geom.verts_flat, geom.faces_int, th_v, la_v, prob.mu_top, mesh.scale_l
        )
        grad_splits.append(pullback_pin_vertex_grad(geom, gv_k))

    th_mean = np.mean(th_list, axis=0)
    la_mean = np.mean(la_list, axis=0)
    gv_tot, _, _ = assemble_general_mesh_shape_grad(
        geom.verts_flat, geom.faces_int, th_mean, la_mean, prob.mu_top, mesh.scale_l
    )
    grad_params = pullback_pin_vertex_grad(geom, gv_tot)

    return {
        "grad_params": grad_params,
        "grad_splits": grad_splits,
        "geom": geom,
        "mesh": mesh,
        "lse_est_k": lse_k,
        "tmax_est_k": tmax_k,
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
