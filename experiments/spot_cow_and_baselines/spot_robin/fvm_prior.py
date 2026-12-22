"""Fast area-conserving coarse immersed-Robin 3D FVM prior and two-layer spline lift."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import math
import time

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import LinearOperator, cg, spilu, splu

from drwalk.sobolev_lift import dct2_filter_3d

from .metal import BSpline2Layer, LBVH, mesh_signed_distance
from .scene import RobinCowScene

DEFAULT_FVM_GRID: tuple[int, int, int, int] = (44, 28, 8, 42)
CEILING_FVM_GRID: tuple[int, int, int, int] = (48, 32, 10, 46)


def _cylinder_area_fraction(
    x_centers: np.ndarray,
    y_centers: np.ndarray,
    dx: float,
    dy: float,
    cx: float,
    cy: float,
    r: float,
    sub: int = 16,
) -> np.ndarray:
    """Compute antialiased 2D area fraction of disk (x-cx)^2+(y-cy)^2 <= r^2 per (nx, ny) cell."""
    offsets = (np.arange(sub, dtype=np.float64) + 0.5) / sub - 0.5
    sx = x_centers[:, None] + offsets[None, :] * dx
    sy = y_centers[:, None] + offsets[None, :] * dy
    dx2 = (sx - cx) ** 2
    dy2 = (sy - cy) ** 2
    r2 = r * r
    frac = np.empty((len(x_centers), len(y_centers)), dtype=np.float64)
    for ix in range(len(x_centers)):
        inside = (dx2[ix, :, None, None] + dy2[None, :, :]) <= r2
        frac[ix] = inside.mean(axis=(0, 2))
    return frac


def _overlap_matrix_1d(edges: np.ndarray, lo: float, hi: float, n_bins: int) -> np.ndarray:
    """Exact fraction of each cell [edges[i], edges[i+1]] overlapping uniform bins on [lo, hi]."""
    bin_edges = np.linspace(lo, hi, n_bins + 1, dtype=np.float64)
    left = np.maximum(edges[:-1, None], bin_edges[None, :-1])
    right = np.minimum(edges[1:, None], bin_edges[None, 1:])
    widths = edges[1:, None] - edges[:-1, None]
    return np.maximum(0.0, right - left) / widths


def _resample_face_grid(
    face_2d: np.ndarray,
    edges_u: np.ndarray,
    edges_v: np.ndarray,
    lo_u: float,
    hi_u: float,
    lo_v: float,
    hi_v: float,
) -> np.ndarray:
    """Area-exact average of a piecewise-constant (ru, rv) face grid over FVM boundary faces."""
    wu = _overlap_matrix_1d(edges_u, lo_u, hi_u, face_2d.shape[0])
    wv = _overlap_matrix_1d(edges_v, lo_v, hi_v, face_2d.shape[1])
    return wu @ face_2d @ wv.T


def project_interface_continuity(
    u0: np.ndarray,
    u1: np.ndarray,
    k1: float,
    k2: float,
    *,
    blend_layers: int = 4,
) -> tuple[np.ndarray, np.ndarray]:
    """Project layer traces onto conductivity-weighted average and blend smoothly inward."""
    a0 = np.array(u0, dtype=np.float64, copy=True)
    a1 = np.array(u1, dtype=np.float64, copy=True)
    u_gam = (float(k1) * a0[-1] + float(k2) * a1[0]) / (float(k1) + float(k2))
    d0 = u_gam - a0[-1]
    d1 = u_gam - a1[0]
    b0 = max(1, min(int(blend_layers), a0.shape[0] - 1))
    b1 = max(1, min(int(blend_layers), a1.shape[0] - 1))
    w0 = 0.5 * (1.0 + np.cos(math.pi * np.arange(b0, dtype=np.float64) / b0))
    w1 = 0.5 * (1.0 + np.cos(math.pi * np.arange(b1, dtype=np.float64) / b1))
    for step, wt in enumerate(w0):
        a0[-1 - step] += wt * d0
    for step, wt in enumerate(w1):
        a1[step] += wt * d1
    a0[-1] = u_gam
    a1[0] = u_gam
    return a0, a1


def lift_two_layer_spline(
    u0: np.ndarray,
    u1: np.ndarray,
    scene: RobinCowScene,
    *,
    alpha: float | None = None,
    alpha_xy: float = 0.0,
    alpha_z: float = 0.0,
    blend_layers: int = 4,
) -> BSpline2Layer:
    """Apply optional DCT-II Sobolev smoothing (via drwalk.sobolev_lift), enforce [[u]]_Gamma = 0, and prefilter."""
    axy = float(alpha_xy if alpha is None else alpha)
    az = float(alpha_z if alpha is None else alpha)
    a0 = np.asarray(u0, dtype=np.float64)
    a1 = np.asarray(u1, dtype=np.float64)
    if a0.ndim != 3 or a1.ndim != 3 or a0.shape[1:] != a1.shape[1:]:
        raise ValueError(f"Expected matching (nz, ny, nx) layer shapes, got {a0.shape} and {a1.shape}")
    s0 = dct2_filter_3d(a0, alpha_xy=axy, alpha_z=az)
    s1 = dct2_filter_3d(a1, alpha_xy=axy, alpha_z=az)
    s0, s1 = project_interface_continuity(s0, s1, scene.k1, scene.k2, blend_layers=blend_layers)
    return BSpline2Layer.from_samples(s0, s1, scene, atol_continuity=0.0)


@dataclass(frozen=True)
class FVMPriorResult:
    """Inclusive equispaced nodal two-layer prior grids (nz_m + 1, ny + 1, nx + 1)."""

    grid_shape: tuple[int, int, int, int]
    u0_primal: np.ndarray | None
    u1_primal: np.ndarray | None
    u0_adjoint: np.ndarray | None
    u1_adjoint: np.ndarray | None
    x_primal_cells: np.ndarray | None
    x_adjoint_cells: np.ndarray | None
    delta_area: float
    sdf_s: float
    assemble_s: float
    solve_primal_s: float
    solve_adjoint_s: float
    iters_primal: int
    iters_adjoint: int

    @property
    def total_s(self) -> float:
        return self.sdf_s + self.assemble_s + self.solve_primal_s + self.solve_adjoint_s


@lru_cache(maxsize=16)
def _grid_cache(
    box_lo: tuple[float, float, float],
    box_hi: tuple[float, float, float],
    z_int: float,
    nx: int,
    ny: int,
    nz0: int,
    nz1: int,
) -> dict[str, object]:
    x0, y0, z0 = box_lo
    x1, y1, z1 = box_hi
    dx = (x1 - x0) / nx
    dy = (y1 - y0) / ny
    dz0 = (z_int - z0) / nz0
    dz1 = (z1 - z_int) / nz1
    nz = nz0 + nz1

    xe = np.linspace(x0, x1, nx + 1)
    ye = np.linspace(y0, y1, ny + 1)
    ze0 = np.linspace(z0, z_int, nz0 + 1)
    ze1 = np.linspace(z_int, z1, nz1 + 1)
    ze = np.concatenate([ze0[:-1], ze1])
    xc = 0.5 * (xe[:-1] + xe[1:])
    yc = 0.5 * (ye[:-1] + ye[1:])
    zc1 = 0.5 * (ze1[:-1] + ze1[1:])
    dz = np.concatenate([np.full(nz0, dz0), np.full(nz1, dz1)])

    xx, yy, zz = np.meshgrid(xc, yc, zc1, indexing="ij")
    pts_l1 = np.ascontiguousarray(
        np.column_stack([xx.ravel(), yy.ravel(), zz.ravel()]), dtype=np.float32
    )

    idx = np.arange(nx * ny * nz, dtype=np.int32).reshape(nx, ny, nz)
    lx0, lx1 = idx[:-1, :, :].ravel(), idx[1:, :, :].ravel()
    ly0, ly1 = idx[:, :-1, :].ravel(), idx[:, 1:, :].ravel()
    lz0, lz1 = idx[:, :, :-1].ravel(), idx[:, :, 1:].ravel()
    rows = np.concatenate([idx.ravel(), lx0, lx1, ly0, ly1, lz0, lz1])
    cols = np.concatenate([idx.ravel(), lx1, lx0, ly1, ly0, lz1, lz0])

    n_tot = nx * ny * nz
    marker = sparse.coo_matrix((np.arange(1, len(rows) + 1, dtype=np.int64), (rows, cols)), shape=(n_tot, n_tot)).tocsr()
    order = marker.data - 1
    assert len(order) == len(rows)

    return {
        "dx": dx,
        "dy": dy,
        "dz0": dz0,
        "dz1": dz1,
        "dz": dz,
        "nz": nz,
        "h1": (dx * dy * dz1) ** (1.0 / 3.0),
        "xe": xe,
        "ye": ye,
        "ze": ze,
        "xc": xc,
        "yc": yc,
        "pts_l1": pts_l1,
        "indptr": marker.indptr.copy(),
        "indices": marker.indices.copy(),
        "order": order.copy(),
        "vol": (dx * dy) * dz[None, None, :],
        "ax": dy * dz[None, :],
        "ay": dx * dz[None, :],
        "az": dx * dy,
    }


@lru_cache(maxsize=32)
def _cached_cyl_frac(
    box_lo: tuple[float, float],
    box_hi: tuple[float, float],
    nx: int,
    ny: int,
    cyl_cx: float,
    cyl_cy: float,
    cyl_r: float,
) -> np.ndarray:
    dx = (box_hi[0] - box_lo[0]) / nx
    dy = (box_hi[1] - box_lo[1]) / ny
    xc = box_lo[0] + (np.arange(nx, dtype=np.float64) + 0.5) * dx
    yc = box_lo[1] + (np.arange(ny, dtype=np.float64) + 0.5) * dy
    return _cylinder_area_fraction(xc, yc, dx, dy, cyl_cx, cyl_cy, cyl_r, sub=16)


def _cell_ext_to_nodal(u_ext: np.ndarray) -> np.ndarray:
    """Average (nx+2, ny+2, nz+2) face-bordered field to inclusive (nz+1, ny+1, nx+1) corners."""
    ux = np.empty((u_ext.shape[0] - 1, u_ext.shape[1], u_ext.shape[2]), dtype=np.float64)
    ux[0] = u_ext[0]
    ux[-1] = u_ext[-1]
    ux[1:-1] = 0.5 * (u_ext[1:-2] + u_ext[2:-1])

    uy = np.empty((ux.shape[0], ux.shape[1] - 1, ux.shape[2]), dtype=np.float64)
    uy[:, 0, :] = ux[:, 0, :]
    uy[:, -1, :] = ux[:, -1, :]
    uy[:, 1:-1, :] = 0.5 * (ux[:, 1:-2, :] + ux[:, 2:-1, :])

    uz = np.empty((uy.shape[0], uy.shape[1], uy.shape[2] - 1), dtype=np.float64)
    uz[:, :, 0] = uy[:, :, 0]
    uz[:, :, -1] = uy[:, :, -1]
    uz[:, :, 1:-1] = 0.5 * (uy[:, :, 1:-2] + uy[:, :, 2:-1])
    return np.ascontiguousarray(np.transpose(uz, (2, 1, 0)))


def _reconstruct_nodal_layers(
    u_vec: np.ndarray,
    k_cell: np.ndarray,
    h_box: np.ndarray,
    flux_faces: dict[str, np.ndarray] | None,
    nx: int,
    ny: int,
    nz0: int,
    nz1: int,
    dx: float,
    dy: float,
    dz0: float,
    dz1: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Reconstruct Robin face traces & exact flux-continuous z_int plane onto inclusive nodes."""
    u = u_vec.reshape(nx, ny, nz0 + nz1)
    u_l0 = u[:, :, :nz0]
    u_l1 = u[:, :, nz0:]
    k_l0 = k_cell[:, :, :nz0]
    k_l1 = k_cell[:, :, nz0:]

    g0 = k_l0[:, :, -1] / dz0
    g1 = k_l1[:, :, 0] / dz1
    u_int = (g0 * u_l0[:, :, -1] + g1 * u_l1[:, :, 0]) / (g0 + g1)

    def _face_trace(u_adj: np.ndarray, k_adj: np.ndarray, hb: np.ndarray, dn: float, qf: np.ndarray | None) -> np.ndarray:
        c = (0.5 * dn) / k_adj
        num = u_adj if qf is None else (u_adj + c * qf)
        return num / (1.0 + c * hb)

    def _build_ext(u_sub: np.ndarray, k_sub: np.ndarray, hb_sub: np.ndarray, z_lo_face: np.ndarray, z_hi_face: np.ndarray, sl_z: slice) -> np.ndarray:
        nsz = u_sub.shape[2]
        ext = np.empty((nx + 2, ny + 2, nsz + 2), dtype=np.float64)
        ext[1:-1, 1:-1, 1:-1] = u_sub
        fxm = None if flux_faces is None else flux_faces["x-"][:, sl_z]
        fxp = None if flux_faces is None else flux_faces["x+"][:, sl_z]
        fym = None if flux_faces is None else flux_faces["y-"][:, sl_z]
        fyp = None if flux_faces is None else flux_faces["y+"][:, sl_z]
        ext[0, 1:-1, 1:-1] = _face_trace(u_sub[0, :, :], k_sub[0, :, :], hb_sub[None, :], dx, fxm)
        ext[-1, 1:-1, 1:-1] = _face_trace(u_sub[-1, :, :], k_sub[-1, :, :], hb_sub[None, :], dx, fxp)
        ext[1:-1, 0, 1:-1] = _face_trace(u_sub[:, 0, :], k_sub[:, 0, :], hb_sub[None, :], dy, fym)
        ext[1:-1, -1, 1:-1] = _face_trace(u_sub[:, -1, :], k_sub[:, -1, :], hb_sub[None, :], dy, fyp)
        ext[1:-1, 1:-1, 0] = z_lo_face
        ext[1:-1, 1:-1, -1] = z_hi_face
        for iz in (0, -1):
            ext[0, 1:-1, iz] = 0.5 * (ext[1, 1:-1, iz] + ext[0, 1:-1, 1 if iz == 0 else -2])
            ext[-1, 1:-1, iz] = 0.5 * (ext[-2, 1:-1, iz] + ext[-1, 1:-1, 1 if iz == 0 else -2])
            ext[1:-1, 0, iz] = 0.5 * (ext[1:-1, 1, iz] + ext[1:-1, 0, 1 if iz == 0 else -2])
            ext[1:-1, -1, iz] = 0.5 * (ext[1:-1, -2, iz] + ext[1:-1, -1, 1 if iz == 0 else -2])
        for ix in (0, -1):
            for iy in (0, -1):
                ext[ix, iy, :] = 0.5 * (ext[1 if ix == 0 else -2, iy, :] + ext[ix, 1 if iy == 0 else -2, :])
        return ext

    hb0 = h_box[:nz0]
    hb1 = h_box[nz0:]
    fz_lo = _face_trace(u_l0[:, :, 0], k_l0[:, :, 0], hb0[0], dz0, None if flux_faces is None else flux_faces["z-"])
    fz_hi = _face_trace(u_l1[:, :, -1], k_l1[:, :, -1], hb1[-1], dz1, None if flux_faces is None else flux_faces["z+"])

    ext0 = _build_ext(u_l0, k_l0, hb0, fz_lo, u_int, slice(0, nz0))
    ext1 = _build_ext(u_l1, k_l1, hb1, u_int, fz_hi, slice(nz0, nz0 + nz1))

    k_eff_xm = 0.5 * (k_l0[0, :, -1] + k_l1[0, :, 0])
    k_eff_xp = 0.5 * (k_l0[-1, :, -1] + k_l1[-1, :, 0])
    k_eff_ym = 0.5 * (k_l0[:, 0, -1] + k_l1[:, 0, 0])
    k_eff_yp = 0.5 * (k_l0[:, -1, -1] + k_l1[:, -1, 0])
    hb_eff = 0.5 * (hb0[-1] + hb1[0])
    fxm_i = None if flux_faces is None else 0.5 * (flux_faces["x-"][:, nz0 - 1] + flux_faces["x-"][:, nz0])
    fxp_i = None if flux_faces is None else 0.5 * (flux_faces["x+"][:, nz0 - 1] + flux_faces["x+"][:, nz0])
    fym_i = None if flux_faces is None else 0.5 * (flux_faces["y-"][:, nz0 - 1] + flux_faces["y-"][:, nz0])
    fyp_i = None if flux_faces is None else 0.5 * (flux_faces["y+"][:, nz0 - 1] + flux_faces["y+"][:, nz0])

    gam = np.empty((nx + 2, ny + 2), dtype=np.float64)
    gam[1:-1, 1:-1] = u_int
    gam[0, 1:-1] = _face_trace(u_int[0, :], k_eff_xm, hb_eff, dx, fxm_i)
    gam[-1, 1:-1] = _face_trace(u_int[-1, :], k_eff_xp, hb_eff, dx, fxp_i)
    gam[1:-1, 0] = _face_trace(u_int[:, 0], k_eff_ym, hb_eff, dy, fym_i)
    gam[1:-1, -1] = _face_trace(u_int[:, -1], k_eff_yp, hb_eff, dy, fyp_i)
    for ix in (0, -1):
        for iy in (0, -1):
            gam[ix, iy] = 0.5 * (gam[1 if ix == 0 else -2, iy] + gam[ix, 1 if iy == 0 else -2])
    ext0[:, :, -1] = gam
    ext1[:, :, 0] = gam

    n0 = _cell_ext_to_nodal(ext0)
    n1 = _cell_ext_to_nodal(ext1)
    n1[0] = n0[-1]
    return n0, n1


def _smooth_heaviside_delta(
    phi: np.ndarray,
    eps: float,
    dx: float,
    dy: float,
    dz1: float,
    delta_mode: str,
) -> tuple[np.ndarray, np.ndarray]:
    """C^2 cosine smoothed Heaviside H_eps (1 outside, 0 inside) and area-conserving delta_eps."""
    s = np.clip(phi / eps, -1.0, 1.0)
    h_eps = 0.5 * (1.0 + s + np.sin(math.pi * s) / math.pi)
    if delta_mode == "analytic":
        delta = np.where(np.abs(phi) < eps, 0.5 * (1.0 + np.cos(math.pi * s)) / eps, 0.0)
    elif delta_mode == "grad_h":
        gx = np.gradient(h_eps, dx, axis=0)
        gy = np.gradient(h_eps, dy, axis=1)
        gz = np.gradient(h_eps, dz1, axis=2)
        delta = np.sqrt(gx * gx + gy * gy + gz * gz)
    else:
        raise ValueError(f"Unsupported delta_mode {delta_mode!r}; expected 'analytic' or 'grad_h'")
    return h_eps, delta


class CoarseFVMOperator:
    """Assemble the coarse immersed-Robin CSR operator once per mesh; solve primal then adjoint."""

    def __init__(
        self,
        scene: RobinCowScene,
        mesh: LBVH,
        grid_shape: tuple[int, int, int, int] = DEFAULT_FVM_GRID,
        *,
        eps_factor: float = 1.25,
        k_in_ratio: float = 0.01,
        delta_mode: str = "grad_h",
        backend: str = "metal",
    ) -> None:
        nx, ny, nz0, nz1 = (int(v) for v in grid_shape)
        self.scene = scene
        self.grid_shape = (nx, ny, nz0, nz1)
        self.nx, self.ny, self.nz0, self.nz1 = nx, ny, nz0, nz1
        gc = _grid_cache(scene.box_lo, scene.box_hi, float(scene.z_int), nx, ny, nz0, nz1)
        self.gc = gc
        dx, dy, dz0, dz1 = gc["dx"], gc["dy"], gc["dz0"], gc["dz1"]
        dz = gc["dz"]
        nz = gc["nz"]
        n_tot = nx * ny * nz

        t0 = time.perf_counter()
        phi = mesh_signed_distance(mesh, gc["pts_l1"], backend=backend).astype(np.float64).reshape(nx, ny, nz1)
        self.sdf_s = time.perf_counter() - t0

        t1 = time.perf_counter()
        k_cell = np.empty((nx, ny, nz), dtype=np.float64)
        sig_cell = np.empty((nx, ny, nz), dtype=np.float64)
        k_cell[:, :, :nz0] = scene.k1
        sig_cell[:, :, :nz0] = scene.sigma1
        eps = float(eps_factor) * float(gc["h1"])
        h_eps, delta_l1 = _smooth_heaviside_delta(phi, eps, dx, dy, dz1, delta_mode)
        k_cell[:, :, nz0:] = scene.k2 * (h_eps + float(k_in_ratio) * (1.0 - h_eps))
        sig_cell[:, :, nz0:] = scene.sigma2 * h_eps
        self.delta_l1 = delta_l1
        self.delta_area = float(np.sum(delta_l1) * (dx * dy * dz1))

        ax, ay, az = gc["ax"], gc["ay"], gc["az"]
        tx = ax[None, :, :] * (2.0 * k_cell[:-1, :, :] * k_cell[1:, :, :]) / (dx * (k_cell[:-1, :, :] + k_cell[1:, :, :]))
        ty = ay[:, None, :] * (2.0 * k_cell[:, :-1, :] * k_cell[:, 1:, :]) / (dy * (k_cell[:, :-1, :] + k_cell[:, 1:, :]))
        dz_a = dz[None, None, :-1]
        dz_b = dz[None, None, 1:]
        tz = az * 2.0 / (dz_a / k_cell[:, :, :-1] + dz_b / k_cell[:, :, 1:])

        diag = gc["vol"] * sig_cell
        if scene.h_cow > 0.0:
            diag[:, :, nz0:] += (dx * dy * dz1 * scene.h_cow) * delta_l1
        diag[:-1, :, :] += tx
        diag[1:, :, :] += tx
        diag[:, :-1, :] += ty
        diag[:, 1:, :] += ty
        diag[:, :, :-1] += tz
        diag[:, :, 1:] += tz

        h_box = np.concatenate([np.full(nz0, scene.h_box_1), np.full(nz1, scene.h_box_2)])
        c_xm = 1.0 / (1.0 + (0.5 * dx * h_box[None, :]) / k_cell[0, :, :])
        c_xp = 1.0 / (1.0 + (0.5 * dx * h_box[None, :]) / k_cell[-1, :, :])
        c_ym = 1.0 / (1.0 + (0.5 * dy * h_box[None, :]) / k_cell[:, 0, :])
        c_yp = 1.0 / (1.0 + (0.5 * dy * h_box[None, :]) / k_cell[:, -1, :])
        c_zm = 1.0 / (1.0 + (0.5 * dz0 * h_box[0]) / k_cell[:, :, 0])
        c_zp = 1.0 / (1.0 + (0.5 * dz1 * h_box[-1]) / k_cell[:, :, -1])

        diag[0, :, :] += ax * h_box[None, :] * c_xm
        diag[-1, :, :] += ax * h_box[None, :] * c_xp
        diag[:, 0, :] += ay * h_box[None, :] * c_ym
        diag[:, -1, :] += ay * h_box[None, :] * c_yp
        diag[:, :, 0] += az * h_box[0] * c_zm
        diag[:, :, -1] += az * h_box[-1] * c_zp

        ntx, nty, ntz = -tx.ravel(), -ty.ravel(), -tz.ravel()
        vals = np.concatenate([diag.ravel(), ntx, ntx, nty, nty, ntz, ntz])
        self.mat = sparse.csr_matrix((vals[gc["order"]], gc["indices"], gc["indptr"]), shape=(n_tot, n_tot))
        inv_d = 1.0 / diag.ravel()
        self.precond = LinearOperator((n_tot, n_tot), matvec=lambda v: inv_d * v, dtype=np.float64)
        self.k_cell = k_cell
        self.h_box = h_box
        self.c_faces = (c_xm, c_xp, c_ym, c_yp, c_zm, c_zp)
        self.assemble_s = time.perf_counter() - t1

    def _cg_solve(self, rhs: np.ndarray, x0: np.ndarray | None, rtol: float, maxiter: int) -> tuple[np.ndarray, int, float]:
        ts = time.perf_counter()
        if x0 is not None and x0.shape != rhs.shape:
            x0 = None
        iters = 0

        def _cb(_xk: np.ndarray) -> None:
            nonlocal iters
            iters += 1

        sol, _info = cg(self.mat, rhs, x0=x0, rtol=rtol, atol=0.0, maxiter=maxiter, M=self.precond, callback=_cb)
        return sol, iters, time.perf_counter() - ts

    def solve_primal(
        self,
        *,
        x0: np.ndarray | None = None,
        rtol: float = 1e-6,
        maxiter: int = 500,
    ) -> tuple[BSpline2Layer, np.ndarray, int, float]:
        sc = self.scene
        gc = self.gc
        nx, ny, nz0, nz1 = self.nx, self.ny, self.nz0, self.nz1
        dx, dy, dz0, dz1 = gc["dx"], gc["dy"], gc["dz0"], gc["dz1"]
        ax, ay, az = gc["ax"], gc["ay"], gc["az"]
        c_xm, c_xp, c_ym, c_yp, c_zm, c_zp = self.c_faces

        rhs_p = np.zeros((nx, ny, nz0 + nz1), dtype=np.float64)
        if sc.q_cyl != 0.0:
            frac = _cached_cyl_frac(
                (sc.box_lo[0], sc.box_lo[1]),
                (sc.box_hi[0], sc.box_hi[1]),
                nx, ny, sc.cyl_cx, sc.cyl_cy, sc.cyl_r,
            )
            rhs_p[:, :, :nz0] += (dx * dy * dz0 * sc.q_cyl) * frac[:, :, None]
        if sc.h_cow > 0.0 and sc.u_cow != 0.0:
            rhs_p[:, :, nz0:] += (dx * dy * dz1 * sc.h_cow * sc.u_cow) * self.delta_l1
        flux_p = None
        if sc.outer_value != 0.0:
            uv = sc.outer_value
            hb = self.h_box
            rhs_p[0, :, :] += ax * hb[None, :] * uv * c_xm
            rhs_p[-1, :, :] += ax * hb[None, :] * uv * c_xp
            rhs_p[:, 0, :] += ay * hb[None, :] * uv * c_ym
            rhs_p[:, -1, :] += ay * hb[None, :] * uv * c_yp
            rhs_p[:, :, 0] += az * hb[0] * uv * c_zm
            rhs_p[:, :, -1] += az * hb[-1] * uv * c_zp
            nz = nz0 + nz1
            flux_p = {
                "x-": np.broadcast_to(hb[None, :] * uv, (ny, nz)),
                "x+": np.broadcast_to(hb[None, :] * uv, (ny, nz)),
                "y-": np.broadcast_to(hb[None, :] * uv, (nx, nz)),
                "y+": np.broadcast_to(hb[None, :] * uv, (nx, nz)),
                "z-": np.full((nx, ny), hb[0] * uv),
                "z+": np.full((nx, ny), hb[-1] * uv),
            }
        xp, it_p, dt_p = self._cg_solve(rhs_p.ravel(), x0, rtol=rtol, maxiter=maxiter)
        t_lift = time.perf_counter()
        u0_p, u1_p = _reconstruct_nodal_layers(
            xp, self.k_cell, self.h_box, flux_p, nx, ny, nz0, nz1, dx, dy, dz0, dz1
        )
        sp_p = lift_two_layer_spline(u0_p, u1_p, sc)
        return sp_p, xp, it_p, dt_p + (time.perf_counter() - t_lift)

    def solve_adjoint(
        self,
        e_box: np.ndarray,
        *,
        x0: np.ndarray | None = None,
        rtol: float = 1e-6,
        maxiter: int = 500,
    ) -> tuple[BSpline2Layer, np.ndarray, int, float]:
        sc = self.scene
        gc = self.gc
        nx, ny, nz0, nz1 = self.nx, self.ny, self.nz0, self.nz1
        dx, dy, dz0, dz1 = gc["dx"], gc["dy"], gc["dz0"], gc["dz1"]
        ax, ay, az = gc["ax"], gc["ay"], gc["az"]
        c_xm, c_xp, c_ym, c_yp, c_zm, c_zp = self.c_faces
        eb = np.asarray(e_box, dtype=np.float64)
        x0_b, y0_b, z0_b = sc.box_lo
        x1_b, y1_b, z1_b = sc.box_hi
        xe, ye, ze = gc["xe"], gc["ye"], gc["ze"]
        t_rhs = time.perf_counter()
        flux_a = {
            "x-": _resample_face_grid(eb[0], ye, ze, y0_b, y1_b, z0_b, z1_b),
            "x+": _resample_face_grid(eb[1], ye, ze, y0_b, y1_b, z0_b, z1_b),
            "y-": _resample_face_grid(eb[2], xe, ze, x0_b, x1_b, z0_b, z1_b),
            "y+": _resample_face_grid(eb[3], xe, ze, x0_b, x1_b, z0_b, z1_b),
            "z-": _resample_face_grid(eb[4], xe, ye, x0_b, x1_b, y0_b, y1_b),
            "z+": _resample_face_grid(eb[5], xe, ye, x0_b, x1_b, y0_b, y1_b),
        }
        rhs_a = np.zeros((nx, ny, nz0 + nz1), dtype=np.float64)
        rhs_a[0, :, :] += ax * flux_a["x-"] * c_xm
        rhs_a[-1, :, :] += ax * flux_a["x+"] * c_xp
        rhs_a[:, 0, :] += ay * flux_a["y-"] * c_ym
        rhs_a[:, -1, :] += ay * flux_a["y+"] * c_yp
        rhs_a[:, :, 0] += az * flux_a["z-"] * c_zm
        rhs_a[:, :, -1] += az * flux_a["z+"] * c_zp
        rhs_s = time.perf_counter() - t_rhs
        xa, it_a, dt_a = self._cg_solve(rhs_a.ravel(), x0, rtol=rtol, maxiter=maxiter)
        t_lift = time.perf_counter()
        u0_a, u1_a = _reconstruct_nodal_layers(
            xa, self.k_cell, self.h_box, flux_a, nx, ny, nz0, nz1, dx, dy, dz0, dz1
        )
        sp_a = lift_two_layer_spline(u0_a, u1_a, sc)
        return sp_a, xa, it_a, rhs_s + dt_a + (time.perf_counter() - t_lift)


def solve_coarse_fvm_prior(
    scene: RobinCowScene,
    mesh: LBVH | None,
    e_box: np.ndarray | None = None,
    *,
    nx: int = 44,
    ny: int = 28,
    nz0: int = 8,
    nz1: int = 42,
    eps_factor: float = 1.25,
    k_in_ratio: float = 0.01,
    delta_mode: str = "grad_h",
    solve_primal: bool = True,
    solver: str = "cg",
    rtol: float = 1e-6,
    maxiter: int = 500,
    x0_primal: np.ndarray | None = None,
    x0_adjoint: np.ndarray | None = None,
    backend: str = "metal",
) -> FVMPriorResult:
    """Assemble the coarse immersed-Robin 3D FVM operator once and solve primal and/or adjoint."""
    gc = _grid_cache(scene.box_lo, scene.box_hi, float(scene.z_int), int(nx), int(ny), int(nz0), int(nz1))
    dx, dy, dz0, dz1 = gc["dx"], gc["dy"], gc["dz0"], gc["dz1"]
    dz = gc["dz"]
    nz = gc["nz"]
    n_tot = nx * ny * nz

    t0 = time.perf_counter()
    if mesh is not None:
        phi = mesh_signed_distance(mesh, gc["pts_l1"], backend=backend).astype(np.float64).reshape(nx, ny, nz1)
    else:
        phi = None
    sdf_s = time.perf_counter() - t0

    t1 = time.perf_counter()
    k_cell = np.empty((nx, ny, nz), dtype=np.float64)
    sig_cell = np.empty((nx, ny, nz), dtype=np.float64)
    k_cell[:, :, :nz0] = scene.k1
    sig_cell[:, :, :nz0] = scene.sigma1
    delta_area = 0.0
    delta_l1 = None
    if phi is not None:
        eps = float(eps_factor) * float(gc["h1"])
        h_eps, delta_l1 = _smooth_heaviside_delta(phi, eps, dx, dy, dz1, delta_mode)
        k_cell[:, :, nz0:] = scene.k2 * (h_eps + float(k_in_ratio) * (1.0 - h_eps))
        sig_cell[:, :, nz0:] = scene.sigma2 * h_eps
        delta_area = float(np.sum(delta_l1) * (dx * dy * dz1))
    else:
        k_cell[:, :, nz0:] = scene.k2
        sig_cell[:, :, nz0:] = scene.sigma2

    ax, ay, az = gc["ax"], gc["ay"], gc["az"]
    tx = ax[None, :, :] * (2.0 * k_cell[:-1, :, :] * k_cell[1:, :, :]) / (dx * (k_cell[:-1, :, :] + k_cell[1:, :, :]))
    ty = ay[:, None, :] * (2.0 * k_cell[:, :-1, :] * k_cell[:, 1:, :]) / (dy * (k_cell[:, :-1, :] + k_cell[:, 1:, :]))
    dz_a = dz[None, None, :-1]
    dz_b = dz[None, None, 1:]
    tz = az * 2.0 / (dz_a / k_cell[:, :, :-1] + dz_b / k_cell[:, :, 1:])

    vol = gc["vol"]
    diag = vol * sig_cell
    if delta_l1 is not None and scene.h_cow > 0.0:
        diag[:, :, nz0:] += (dx * dy * dz1 * scene.h_cow) * delta_l1

    diag[:-1, :, :] += tx
    diag[1:, :, :] += tx
    diag[:, :-1, :] += ty
    diag[:, 1:, :] += ty
    diag[:, :, :-1] += tz
    diag[:, :, 1:] += tz

    h_box = np.concatenate([np.full(nz0, scene.h_box_1), np.full(nz1, scene.h_box_2)])
    c_xm = 1.0 / (1.0 + (0.5 * dx * h_box[None, :]) / k_cell[0, :, :])
    c_xp = 1.0 / (1.0 + (0.5 * dx * h_box[None, :]) / k_cell[-1, :, :])
    c_ym = 1.0 / (1.0 + (0.5 * dy * h_box[None, :]) / k_cell[:, 0, :])
    c_yp = 1.0 / (1.0 + (0.5 * dy * h_box[None, :]) / k_cell[:, -1, :])
    c_zm = 1.0 / (1.0 + (0.5 * dz0 * h_box[0]) / k_cell[:, :, 0])
    c_zp = 1.0 / (1.0 + (0.5 * dz1 * h_box[-1]) / k_cell[:, :, -1])

    diag[0, :, :] += ax * h_box[None, :] * c_xm
    diag[-1, :, :] += ax * h_box[None, :] * c_xp
    diag[:, 0, :] += ay * h_box[None, :] * c_ym
    diag[:, -1, :] += ay * h_box[None, :] * c_yp
    diag[:, :, 0] += az * h_box[0] * c_zm
    diag[:, :, -1] += az * h_box[-1] * c_zp

    ntx, nty, ntz = -tx.ravel(), -ty.ravel(), -tz.ravel()
    vals = np.concatenate([diag.ravel(), ntx, ntx, nty, nty, ntz, ntz])
    mat = sparse.csr_matrix((vals[gc["order"]], gc["indices"], gc["indptr"]), shape=(n_tot, n_tot))

    if solver == "cg":
        inv_d = 1.0 / diag.ravel()
        precond = LinearOperator((n_tot, n_tot), matvec=lambda v: inv_d * v, dtype=np.float64)
        factor = None
    elif solver == "ilu_cg":
        ilu = spilu(mat.tocsc(), drop_tol=1e-2, fill_factor=5)
        precond = LinearOperator((n_tot, n_tot), matvec=ilu.solve, dtype=np.float64)
        factor = None
    elif solver == "splu":
        factor = splu(mat.tocsc())
        precond = None
    else:
        raise ValueError(f"Unsupported solver {solver!r}; expected 'cg', 'ilu_cg', or 'splu'")
    assemble_s = time.perf_counter() - t1

    def _solve_rhs(rhs: np.ndarray, x0: np.ndarray | None) -> tuple[np.ndarray, int, float]:
        ts = time.perf_counter()
        if factor is not None:
            sol = factor.solve(rhs)
            return sol, 1, time.perf_counter() - ts
        iters = 0

        def _cb(_xk: np.ndarray) -> None:
            nonlocal iters
            iters += 1

        sol, _info = cg(mat, rhs, x0=x0, rtol=rtol, atol=0.0, maxiter=maxiter, M=precond, callback=_cb)
        return sol, iters, time.perf_counter() - ts

    u0_p = u1_p = xp_cells = None
    solve_p_s = 0.0
    it_p = 0
    if solve_primal:
        rhs_p = np.zeros((nx, ny, nz), dtype=np.float64)
        if scene.q_cyl != 0.0:
            frac = _cached_cyl_frac(
                (scene.box_lo[0], scene.box_lo[1]),
                (scene.box_hi[0], scene.box_hi[1]),
                nx, ny, scene.cyl_cx, scene.cyl_cy, scene.cyl_r,
            )
            rhs_p[:, :, :nz0] += (dx * dy * dz0 * scene.q_cyl) * frac[:, :, None]
        if delta_l1 is not None and scene.h_cow > 0.0 and scene.u_cow != 0.0:
            rhs_p[:, :, nz0:] += (dx * dy * dz1 * scene.h_cow * scene.u_cow) * delta_l1
        flux_p = None
        if scene.outer_value != 0.0:
            uv = scene.outer_value
            rhs_p[0, :, :] += ax * h_box[None, :] * uv * c_xm
            rhs_p[-1, :, :] += ax * h_box[None, :] * uv * c_xp
            rhs_p[:, 0, :] += ay * h_box[None, :] * uv * c_ym
            rhs_p[:, -1, :] += ay * h_box[None, :] * uv * c_yp
            rhs_p[:, :, 0] += az * h_box[0] * uv * c_zm
            rhs_p[:, :, -1] += az * h_box[-1] * uv * c_zp
            flux_p = {
                "x-": np.broadcast_to(h_box[None, :] * uv, (ny, nz)),
                "x+": np.broadcast_to(h_box[None, :] * uv, (ny, nz)),
                "y-": np.broadcast_to(h_box[None, :] * uv, (nx, nz)),
                "y+": np.broadcast_to(h_box[None, :] * uv, (nx, nz)),
                "z-": np.full((nx, ny), h_box[0] * uv),
                "z+": np.full((nx, ny), h_box[-1] * uv),
            }
        xp_cells, it_p, solve_p_s = _solve_rhs(rhs_p.ravel(), x0_primal)
        u0_p, u1_p = _reconstruct_nodal_layers(
            xp_cells, k_cell, h_box, flux_p, nx, ny, nz0, nz1, dx, dy, dz0, dz1
        )

    u0_a = u1_a = xa_cells = None
    solve_a_s = 0.0
    it_a = 0
    if e_box is not None:
        eb = np.asarray(e_box, dtype=np.float64)
        if eb.ndim != 3 or eb.shape[0] != 6:
            raise ValueError(f"Expected e_box with shape (6, ru, rv), got {eb.shape}")
        x0_b, y0_b, z0_b = scene.box_lo
        x1_b, y1_b, z1_b = scene.box_hi
        xe, ye, ze = gc["xe"], gc["ye"], gc["ze"]
        flux_a = {
            "x-": _resample_face_grid(eb[0], ye, ze, y0_b, y1_b, z0_b, z1_b),
            "x+": _resample_face_grid(eb[1], ye, ze, y0_b, y1_b, z0_b, z1_b),
            "y-": _resample_face_grid(eb[2], xe, ze, x0_b, x1_b, z0_b, z1_b),
            "y+": _resample_face_grid(eb[3], xe, ze, x0_b, x1_b, z0_b, z1_b),
            "z-": _resample_face_grid(eb[4], xe, ye, x0_b, x1_b, y0_b, y1_b),
            "z+": _resample_face_grid(eb[5], xe, ye, x0_b, x1_b, y0_b, y1_b),
        }
        rhs_a = np.zeros((nx, ny, nz), dtype=np.float64)
        rhs_a[0, :, :] += ax * flux_a["x-"] * c_xm
        rhs_a[-1, :, :] += ax * flux_a["x+"] * c_xp
        rhs_a[:, 0, :] += ay * flux_a["y-"] * c_ym
        rhs_a[:, -1, :] += ay * flux_a["y+"] * c_yp
        rhs_a[:, :, 0] += az * flux_a["z-"] * c_zm
        rhs_a[:, :, -1] += az * flux_a["z+"] * c_zp
        xa_cells, it_a, solve_a_s = _solve_rhs(rhs_a.ravel(), x0_adjoint)
        u0_a, u1_a = _reconstruct_nodal_layers(
            xa_cells, k_cell, h_box, flux_a, nx, ny, nz0, nz1, dx, dy, dz0, dz1
        )

    return FVMPriorResult(
        grid_shape=(nx, ny, nz0, nz1),
        u0_primal=u0_p,
        u1_primal=u1_p,
        u0_adjoint=u0_a,
        u1_adjoint=u1_a,
        x_primal_cells=xp_cells,
        x_adjoint_cells=xa_cells,
        delta_area=delta_area,
        sdf_s=sdf_s,
        assemble_s=assemble_s,
        solve_primal_s=solve_p_s,
        solve_adjoint_s=solve_a_s,
        iters_primal=it_p,
        iters_adjoint=it_a,
    )
