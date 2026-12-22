"""Unified area-conserving cut-cell 4-physics coarse FVM prior and verification solver.

Handles all four physics simultaneously in one sparse SPD matrix A on the panoramic box B:
  - Source (permeable): exact antialiased volume fraction
  - Robin obstacle: exact area-conserving cut-cell Robin on phi = 0
  - Neumann obstacle: exact area-conserving cut-cell Neumann flux on phi = 0
  - Dirichlet obstacle: exact 2nd-order Shortley-Weller cut-cell Dirichlet on phi = 0
  - Smooth C^1 ghost continuation into interior solid cells suppresses B-spline ringing
  - Outer box dB: exact 2nd-order Robin elimination with beta_box
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import math
import time
import warnings

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import LinearOperator, bicgstab, cg, spilu, splu

from drwalk.metal import BSpline3D, LBVH, mesh_contains, mesh_signed_distance
from drwalk.sobolev_lift import lift_spline3d

from ..scene import FourPhysicsScene, LETTER_NAMES, split_box_faces

DEFAULT_COARSE_FVM_GRID: tuple[int, int, int] = (108, 18, 36)


def _overlap_matrix_1d(edges: np.ndarray, lo: float, hi: float, n_bins: int) -> np.ndarray:
    """Exact fraction of each cell [edges[i], edges[i+1]] overlapping uniform bins on [lo, hi]."""
    bin_edges = np.linspace(lo, hi, n_bins + 1, dtype=np.float64)
    left = np.maximum(edges[:-1, None], bin_edges[None, :-1])
    right = np.minimum(edges[1:, None], bin_edges[None, 1:])
    widths = edges[1:, None] - edges[:-1, None]
    return np.maximum(0.0, right - left) / widths


def resample_face_grid(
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


@lru_cache(maxsize=16)
def _grid_cache(
    box_lo: tuple[float, float, float],
    box_hi: tuple[float, float, float],
    nx: int,
    ny: int,
    nz: int,
) -> dict[str, object]:
    x0, y0, z0 = box_lo
    x1, y1, z1 = box_hi
    dx = (x1 - x0) / nx
    dy = (y1 - y0) / ny
    dz = (z1 - z0) / nz

    xe = np.linspace(x0, x1, nx + 1, dtype=np.float64)
    ye = np.linspace(y0, y1, ny + 1, dtype=np.float64)
    ze = np.linspace(z0, z1, nz + 1, dtype=np.float64)
    xc = 0.5 * (xe[:-1] + xe[1:])
    yc = 0.5 * (ye[:-1] + ye[1:])
    zc = 0.5 * (ze[:-1] + ze[1:])

    xx, yy, zz = np.meshgrid(xc, yc, zc, indexing="ij")
    pts = np.ascontiguousarray(np.column_stack([xx.ravel(), yy.ravel(), zz.ravel()]), dtype=np.float32)

    idx = np.arange(nx * ny * nz, dtype=np.int32).reshape(nx, ny, nz)
    lx0, lx1 = idx[:-1, :, :].ravel(), idx[1:, :, :].ravel()
    ly0, ly1 = idx[:, :-1, :].ravel(), idx[:, 1:, :].ravel()
    lz0, lz1 = idx[:, :, :-1].ravel(), idx[:, :, 1:].ravel()
    rows = np.concatenate([idx.ravel(), lx0, lx1, ly0, ly1, lz0, lz1])
    cols = np.concatenate([idx.ravel(), lx1, lx0, ly1, ly0, lz1, lz0])

    n_tot = nx * ny * nz
    marker = sparse.coo_matrix(
        (np.arange(1, len(rows) + 1, dtype=np.int64), (rows, cols)),
        shape=(n_tot, n_tot),
    ).tocsr()
    order = marker.data - 1
    assert len(order) == len(rows)

    return {
        "dx": dx,
        "dy": dy,
        "dz": dz,
        "h": (dx * dy * dz) ** (1.0 / 3.0),
        "vol": dx * dy * dz,
        "ax": dy * dz,
        "ay": dx * dz,
        "az": dx * dy,
        "xe": xe,
        "ye": ye,
        "ze": ze,
        "xc": xc,
        "yc": yc,
        "zc": zc,
        "pts": pts,
        "indptr": marker.indptr.copy(),
        "indices": marker.indices.copy(),
        "order": order.copy(),
    }


def _sdf_unit_normal(phi: np.ndarray, dx: float, dy: float, dz: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    gx = np.gradient(phi, dx, axis=0)
    gy = np.gradient(phi, dy, axis=1)
    gz = np.gradient(phi, dz, axis=2)
    gn = np.maximum(np.sqrt(gx * gx + gy * gy + gz * gz), 1e-12)
    return gx / gn, gy / gn, gz / gn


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


_NEIGHBOR_PAIRS = (
    ((slice(1, None), slice(None), slice(None)), (slice(None, -1), slice(None), slice(None))),
    ((slice(None, -1), slice(None), slice(None)), (slice(1, None), slice(None), slice(None))),
    ((slice(None), slice(1, None), slice(None)), (slice(None), slice(None, -1), slice(None))),
    ((slice(None), slice(None, -1), slice(None)), (slice(None), slice(1, None), slice(None))),
    ((slice(None), slice(None), slice(1, None)), (slice(None), slice(None), slice(None, -1))),
    ((slice(None), slice(None), slice(None, -1)), (slice(None), slice(None), slice(1, None))),
)


def _harmonic_fill_deep(u: np.ndarray, deep_mask: np.ndarray, n_iters: int = 10) -> None:
    if not np.any(deep_mask):
        return
    m_in = deep_mask[1:-1, 1:-1, 1:-1]
    if not np.any(m_in):
        return
    for _ in range(int(n_iters)):
        nbr = (
            u[:-2, 1:-1, 1:-1]
            + u[2:, 1:-1, 1:-1]
            + u[1:-1, :-2, 1:-1]
            + u[1:-1, 2:, 1:-1]
            + u[1:-1, 1:-1, :-2]
            + u[1:-1, 1:-1, 2:]
        ) / 6.0
        u[1:-1, 1:-1, 1:-1][m_in] = nbr[m_in]


def _ghost_continue_solid(
    u_cells: np.ndarray,
    phi: np.ndarray,
    ext_all: np.ndarray,
    *,
    mode: str,
    h_robin: float = 0.0,
    target_val: float = 0.0,
    g_neumann: float = 0.0,
    h_cell: float = 0.02,
    n_rings: int = 2,
    n_harmonic_iters: int = 12,
) -> np.ndarray:
    """Exact 2-ring C^1 ghost continuation across phi = 0 into interior cells."""
    u = u_cells.copy()
    inside = phi <= 0.0
    if not np.any(inside):
        return u

    known = ext_all.copy()
    phi_floor = 0.25 * float(h_cell)

    for ring in range(int(n_rings)):
        val_sum = np.zeros_like(u)
        cnt = np.zeros_like(u)
        rem = inside & (~known)
        if not np.any(rem):
            break
        for sl_int, sl_ext in _NEIGHBOR_PAIRS:
            m = rem[sl_int] & known[sl_ext]
            if not np.any(m):
                continue
            p_ext = phi[sl_ext][m]
            p_int = phi[sl_int][m]
            u_ext = u[sl_ext][m]
            if mode == "neumann":
                u_cand = u_ext + (p_ext - p_int) * float(g_neumann)
            elif ring == 0 and mode == "dirichlet":
                slope = (u_ext - float(target_val)) / np.maximum(p_ext, phi_floor)
                u_cand = float(target_val) + p_int * slope
            elif ring == 0 and mode == "robin":
                hc = float(h_robin)
                u_bdy = (u_ext + p_ext * hc * float(target_val)) / (1.0 + p_ext * hc)
                slope = hc * (u_bdy - float(target_val))
                u_cand = u_bdy + p_int * slope
            else:
                if mode == "dirichlet":
                    slope = (u_ext - float(target_val)) / np.minimum(p_ext, -phi_floor)
                    u_cand = float(target_val) + p_int * slope
                else:
                    hc = float(h_robin)
                    slope = hc * (u_ext - float(target_val)) / (1.0 + np.abs(p_ext) * hc)
                    u_cand = u_ext + (p_int - p_ext) * slope
            val_sum[sl_int][m] += u_cand
            cnt[sl_int][m] += 1.0
        filled = rem & (cnt > 0.0)
        if not np.any(filled):
            break
        u[filled] = val_sum[filled] / cnt[filled]
        known |= filled

    deep = inside & (~known)
    if np.any(deep):
        last_ring = inside & known
        if np.any(last_ring):
            u[deep] = float(np.mean(u[last_ring]))
        _harmonic_fill_deep(u, deep, n_iters=n_harmonic_iters)
    return u


def _reconstruct_nodal_box(
    u_cells: np.ndarray,
    k_val: float,
    beta_box: float,
    flux_faces: dict[str, np.ndarray] | None,
    dx: float,
    dy: float,
    dz: float,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Reconstruct exact 2nd-order outer Robin face traces and inclusive (nz+1, ny+1, nx+1) nodes."""
    nx, ny, nz = u_cells.shape

    def _trace(u_adj: np.ndarray, dn: float, qf: np.ndarray | None) -> np.ndarray:
        c = (0.5 * dn) / k_val
        num = u_adj if qf is None else (u_adj + c * qf)
        return num / (1.0 + c * beta_box)

    ext = np.empty((nx + 2, ny + 2, nz + 2), dtype=np.float64)
    ext[1:-1, 1:-1, 1:-1] = u_cells

    fxm = None if flux_faces is None else flux_faces["x-"]
    fxp = None if flux_faces is None else flux_faces["x+"]
    fym = None if flux_faces is None else flux_faces["y-"]
    fyp = None if flux_faces is None else flux_faces["y+"]
    fzm = None if flux_faces is None else flux_faces["z-"]
    fzp = None if flux_faces is None else flux_faces["z+"]

    t_xm = _trace(u_cells[0, :, :], dx, fxm)
    t_xp = _trace(u_cells[-1, :, :], dx, fxp)
    t_ym = _trace(u_cells[:, 0, :], dy, fym)
    t_yp = _trace(u_cells[:, -1, :], dy, fyp)
    t_zm = _trace(u_cells[:, :, 0], dz, fzm)
    t_zp = _trace(u_cells[:, :, -1], dz, fzp)

    ext[0, 1:-1, 1:-1] = t_xm
    ext[-1, 1:-1, 1:-1] = t_xp
    ext[1:-1, 0, 1:-1] = t_ym
    ext[1:-1, -1, 1:-1] = t_yp
    ext[1:-1, 1:-1, 0] = t_zm
    ext[1:-1, 1:-1, -1] = t_zp

    for iz in (0, -1):
        iz_in = 1 if iz == 0 else -2
        ext[0, 1:-1, iz] = 0.5 * (ext[1, 1:-1, iz] + ext[0, 1:-1, iz_in])
        ext[-1, 1:-1, iz] = 0.5 * (ext[-2, 1:-1, iz] + ext[-1, 1:-1, iz_in])
        ext[1:-1, 0, iz] = 0.5 * (ext[1:-1, 1, iz] + ext[1:-1, 0, iz_in])
        ext[1:-1, -1, iz] = 0.5 * (ext[1:-1, -2, iz] + ext[1:-1, -1, iz_in])
    for ix in (0, -1):
        ix_in = 1 if ix == 0 else -2
        for iy in (0, -1):
            iy_in = 1 if iy == 0 else -2
            ext[ix, iy, :] = 0.5 * (ext[ix_in, iy, :] + ext[ix, iy_in, :])

    nodal = _cell_ext_to_nodal(ext)
    faces = {"x-": t_xm, "x+": t_xp, "y-": t_ym, "y+": t_yp, "z-": t_zm, "z+": t_zp}
    return nodal, faces


def _subcell_volume_fraction(
    mesh: LBVH,
    gc: dict[str, object],
    *,
    sub: int = 2,
    backend: str = "metal",
) -> np.ndarray:
    """Compute antialiased volume fraction of the source mesh on FVM cells via sub^3 sub-cell centers."""
    xc, yc, zc = gc["xc"], gc["yc"], gc["zc"]
    dx, dy, dz = gc["dx"], gc["dy"], gc["dz"]
    nx, ny, nz = len(xc), len(yc), len(zc)
    offs = (np.arange(sub, dtype=np.float64) + 0.5) / sub - 0.5
    acc = np.zeros(nx * ny * nz, dtype=np.float64)
    base = gc["pts"].astype(np.float64)
    for ox in offs:
        for oy in offs:
            for oz in offs:
                pts = np.ascontiguousarray(
                    base + np.array([[ox * dx, oy * dy, oz * dz]], dtype=np.float64),
                    dtype=np.float32,
                )
                acc += mesh_contains(mesh, pts, backend=backend).astype(np.float64)
    return (acc / float(sub**3)).reshape(nx, ny, nz)


def _lbvh_surface_area(mesh: LBVH) -> float:
    t = mesh.triangles
    a = t["a"].astype(np.float64)
    b = t["b"].astype(np.float64)
    c = t["c"].astype(np.float64)
    return float(0.5 * np.sum(np.linalg.norm(np.cross(b - a, c - a), axis=1)))


def _lbvh_signed_volume(mesh: LBVH) -> float:
    t = mesh.triangles
    a = t["a"].astype(np.float64)
    b = t["b"].astype(np.float64)
    c = t["c"].astype(np.float64)
    return float(np.sum(np.einsum("ij,ij->i", a, np.cross(b, c))) / 6.0)


def _resolve_physics_meshes(
    scene: FourPhysicsScene,
    *,
    meshes: dict[str, LBVH] | None,
    mesh_src: LBVH | None,
    mesh_robin: LBVH | None,
    mesh_neumann: LBVH | None,
    mesh_dirichlet: LBVH | None,
) -> tuple[LBVH | None, LBVH | None, LBVH | None, LBVH | None]:
    explicit = (mesh_src, mesh_robin, mesh_neumann, mesh_dirichlet)
    if meshes is not None:
        if any(m is not None for m in explicit):
            raise ValueError("Cannot pass both 'meshes' dict and explicit role mesh kwargs")
        unknown = set(meshes.keys()) - set(LETTER_NAMES)
        if unknown:
            raise ValueError(f"Unknown letter keys in meshes: {unknown}; expected subset of {LETTER_NAMES}")
        return (
            meshes.get(scene.letter_for("source")),
            meshes.get(scene.letter_for("robin")),
            meshes.get(scene.letter_for("neumann")),
            meshes.get(scene.letter_for("dirichlet")),
        )
    return mesh_src, mesh_robin, mesh_neumann, mesh_dirichlet


class CoarseFVMOperator:
    """Single-assembly cut-cell 4-physics SPD FVM operator for primal & adjoint CV lifting."""

    def __init__(
        self,
        scene: FourPhysicsScene,
        *,
        meshes: dict[str, LBVH] | None = None,
        mesh_src: LBVH | None = None,
        mesh_robin: LBVH | None = None,
        mesh_neumann: LBVH | None = None,
        mesh_dirichlet: LBVH | None = None,
        grid_shape: tuple[int, int, int] = DEFAULT_COARSE_FVM_GRID,
        eps_I_factor: float = 0.50,
        theta_min: float = 0.10,
        solver: str = "cg",
        exact_I_sub: int = 0,
        backend: str = "metal",
    ) -> None:
        m_src, m_rob, m_neu, m_dir = _resolve_physics_meshes(
            scene,
            meshes=meshes,
            mesh_src=mesh_src,
            mesh_robin=mesh_robin,
            mesh_neumann=mesh_neumann,
            mesh_dirichlet=mesh_dirichlet,
        )
        nx, ny, nz = (int(v) for v in grid_shape)
        self.scene = scene
        self.grid_shape = (nx, ny, nz)
        self.nx, self.ny, self.nz = nx, ny, nz
        self.solver = solver
        gc = _grid_cache(scene.box_lo, scene.box_hi, nx, ny, nz)
        self.gc = gc
        dx, dy, dz = gc["dx"], gc["dy"], gc["dz"]
        vol = gc["vol"]
        ax, ay, az = gc["ax"], gc["ay"], gc["az"]
        k_val = float(scene.k)
        n_tot = nx * ny * nz

        t0 = time.perf_counter()
        pts = gc["pts"]
        phi_I = mesh_signed_distance(m_src, pts, backend=backend).astype(np.float64).reshape(nx, ny, nz) if m_src is not None else None
        phi_C = mesh_signed_distance(m_rob, pts, backend=backend).astype(np.float64).reshape(nx, ny, nz) if m_rob is not None else None
        phi_M = mesh_signed_distance(m_neu, pts, backend=backend).astype(np.float64).reshape(nx, ny, nz) if m_neu is not None else None
        phi_L = mesh_signed_distance(m_dir, pts, backend=backend).astype(np.float64).reshape(nx, ny, nz) if m_dir is not None else None
        chi_I_exact = _subcell_volume_fraction(m_src, gc, sub=int(exact_I_sub), backend=backend) if (m_src is not None and exact_I_sub > 0) else None
        self.sdf_s = time.perf_counter() - t0

        t1 = time.perf_counter()
        self.chi_I: np.ndarray | None = None
        if chi_I_exact is not None:
            self.chi_I = chi_I_exact
        elif phi_I is not None:
            eps_I = float(eps_I_factor) * float(gc["h"])
            s_I = np.clip(phi_I / eps_I, -1.0, 1.0)
            self.chi_I = 1.0 - 0.5 * (1.0 + s_I + np.sin(math.pi * s_I) / math.pi)
        if self.chi_I is not None and m_src is not None:
            v_num = float(np.sum(self.chi_I)) * vol
            v_ex = _lbvh_signed_volume(m_src)
            if v_num > 0.0 and v_ex > 0.0:
                self.chi_I = self.chi_I * (v_ex / v_num)
        self.chi_src = self.chi_I

        # Role-based SDF attributes (robin, neumann, dirichlet)
        self.phi_robin = phi_C
        self.phi_neumann = phi_M
        self.phi_dirichlet = phi_L
        self.phi_C = phi_C
        self.phi_M = phi_M
        self.phi_L = phi_L

        ext_C = (phi_C > 0.0) if phi_C is not None else np.ones((nx, ny, nz), dtype=bool)
        ext_M = (phi_M > 0.0) if phi_M is not None else np.ones((nx, ny, nz), dtype=bool)
        ext_L = (phi_L > 0.0) if phi_L is not None else np.ones((nx, ny, nz), dtype=bool)
        ext_all = ext_C & ext_M & ext_L
        self.ext_all = ext_all

        tx = np.full((nx - 1, ny, nz), k_val * ax / dx, dtype=np.float64)
        ty = np.full((nx, ny - 1, nz), k_val * ay / dy, dtype=np.float64)
        tz = np.full((nx, ny, nz - 1), k_val * az / dz, dtype=np.float64)

        diag = np.full((nx, ny, nz), vol * float(scene.sigma), dtype=np.float64)
        rob_diag = np.zeros((nx, ny, nz), dtype=np.float64)
        neu_area = np.zeros((nx, ny, nz), dtype=np.float64)
        dir_diag = np.zeros((nx, ny, nz), dtype=np.float64)

        axis_specs = (
            (0, tx, ax, dx, (slice(None, -1), slice(None), slice(None)), (slice(1, None), slice(None), slice(None))),
            (1, ty, ay, dy, (slice(None), slice(None, -1), slice(None)), (slice(None), slice(1, None), slice(None))),
            (2, tz, az, dz, (slice(None), slice(None), slice(None, -1)), (slice(None), slice(None), slice(1, None))),
        )

        # Cut-cell Robin obstacle
        self.cut_area_robin = 0.0
        if phi_C is not None:
            n_C = _sdf_unit_normal(phi_C, dx, dy, dz)
            h_C = float(scene.h_C)
            for ax_i, t_arr, ax_area, _d_step, sl_a, sl_b in axis_specs:
                ea, eb = ext_all[sl_a], ext_all[sl_b]
                m_ab = ea & (~ext_C[sl_b])
                if np.any(m_ab):
                    pa = phi_C[sl_a][m_ab]
                    pb = phi_C[sl_b][m_ab]
                    wa, wb = np.abs(pb), pa
                    n_c = tuple(wa * n_C[k][sl_a][m_ab] + wb * n_C[k][sl_b][m_ab] for k in range(3))
                    nn = np.maximum(np.sqrt(n_c[0]**2 + n_c[1]**2 + n_c[2]**2), 1e-12)
                    dS = ax_area * (np.abs(n_c[ax_i]) / nn)
                    self.cut_area_robin += float(np.sum(dS))
                    rob_diag[sl_a][m_ab] += (h_C * dS) / (1.0 + (pa / k_val) * h_C)
                    t_arr[m_ab] = 0.0
                m_ba = eb & (~ext_C[sl_a])
                if np.any(m_ba):
                    pb = phi_C[sl_b][m_ba]
                    pa = phi_C[sl_a][m_ba]
                    wb, wa = np.abs(pa), pb
                    n_c = tuple(wa * n_C[k][sl_a][m_ba] + wb * n_C[k][sl_b][m_ba] for k in range(3))
                    nn = np.maximum(np.sqrt(n_c[0]**2 + n_c[1]**2 + n_c[2]**2), 1e-12)
                    dS = ax_area * (np.abs(n_c[ax_i]) / nn)
                    self.cut_area_robin += float(np.sum(dS))
                    rob_diag[sl_b][m_ba] += (h_C * dS) / (1.0 + (pb / k_val) * h_C)
                    t_arr[m_ba] = 0.0

        # Cut-cell Pure Neumann obstacle
        self.cut_area_neumann = 0.0
        if phi_M is not None:
            n_M = _sdf_unit_normal(phi_M, dx, dy, dz)
            for ax_i, t_arr, ax_area, _d_step, sl_a, sl_b in axis_specs:
                ea, eb = ext_all[sl_a], ext_all[sl_b]
                m_ab = ea & (~ext_M[sl_b])
                if np.any(m_ab):
                    pa = phi_M[sl_a][m_ab]
                    pb = phi_M[sl_b][m_ab]
                    wa, wb = np.abs(pb), pa
                    n_m = tuple(wa * n_M[k][sl_a][m_ab] + wb * n_M[k][sl_b][m_ab] for k in range(3))
                    nn = np.maximum(np.sqrt(n_m[0]**2 + n_m[1]**2 + n_m[2]**2), 1e-12)
                    dS = ax_area * (np.abs(n_m[ax_i]) / nn)
                    self.cut_area_neumann += float(np.sum(dS))
                    neu_area[sl_a][m_ab] += dS
                    t_arr[m_ab] = 0.0
                m_ba = eb & (~ext_M[sl_a])
                if np.any(m_ba):
                    pb = phi_M[sl_b][m_ba]
                    pa = phi_M[sl_a][m_ba]
                    wb, wa = np.abs(pa), pb
                    n_m = tuple(wa * n_M[k][sl_a][m_ba] + wb * n_M[k][sl_b][m_ba] for k in range(3))
                    nn = np.maximum(np.sqrt(n_m[0]**2 + n_m[1]**2 + n_m[2]**2), 1e-12)
                    dS = ax_area * (np.abs(n_m[ax_i]) / nn)
                    self.cut_area_neumann += float(np.sum(dS))
                    neu_area[sl_b][m_ba] += dS
                    t_arr[m_ba] = 0.0

        # Cut-cell Shortley-Weller 2nd-order Dirichlet obstacle
        if phi_L is not None:
            t_min = float(theta_min)
            for _ax_i, t_arr, ax_area, d_step, sl_a, sl_b in axis_specs:
                ea, eb = ext_all[sl_a], ext_all[sl_b]
                m_ab = ea & (~ext_L[sl_b])
                if np.any(m_ab):
                    pa = phi_L[sl_a][m_ab]
                    pb = phi_L[sl_b][m_ab]
                    theta = np.clip(pa / np.maximum(pa - pb, 1e-12), t_min, 1.0)
                    dir_diag[sl_a][m_ab] += k_val * ax_area / (theta * d_step)
                    t_arr[m_ab] = 0.0
                m_ba = eb & (~ext_L[sl_a])
                if np.any(m_ba):
                    pb = phi_L[sl_b][m_ba]
                    pa = phi_L[sl_a][m_ba]
                    theta = np.clip(pb / np.maximum(pb - pa, 1e-12), t_min, 1.0)
                    dir_diag[sl_b][m_ba] += k_val * ax_area / (theta * d_step)
                    t_arr[m_ba] = 0.0

        if phi_C is not None and m_rob is not None and self.cut_area_robin > 0.0:
            rob_diag *= _lbvh_surface_area(m_rob) / self.cut_area_robin
        if phi_M is not None and m_neu is not None and self.cut_area_neumann > 0.0:
            neu_area *= _lbvh_surface_area(m_neu) / self.cut_area_neumann

        for _ax_i, t_arr, _ax_area, _d_step, sl_a, sl_b in axis_specs:
            t_arr[(~ext_all[sl_a]) | (~ext_all[sl_b])] = 0.0

        self.rob_diag = rob_diag
        self.neu_area = neu_area
        self.dir_diag = dir_diag

        diag += rob_diag + dir_diag
        diag[:-1, :, :] += tx
        diag[1:, :, :] += tx
        diag[:, :-1, :] += ty
        diag[:, 1:, :] += ty
        diag[:, :, :-1] += tz
        diag[:, :, 1:] += tz

        hb = float(scene.beta_box)
        c_x = 1.0 / (1.0 + (0.5 * dx * hb) / k_val)
        c_y = 1.0 / (1.0 + (0.5 * dy * hb) / k_val)
        c_z = 1.0 / (1.0 + (0.5 * dz * hb) / k_val)

        diag[0, :, :] += ax * hb * c_x
        diag[-1, :, :] += ax * hb * c_x
        diag[:, 0, :] += ay * hb * c_y
        diag[:, -1, :] += ay * hb * c_y
        diag[:, :, 0] += az * hb * c_z
        diag[:, :, -1] += az * hb * c_z

        diag[~ext_all] = 1.0

        ntx, nty, ntz = -tx.ravel(), -ty.ravel(), -tz.ravel()
        vals = np.concatenate([diag.ravel(), ntx, ntx, nty, nty, ntz, ntz])
        self.mat = sparse.csr_matrix((vals[gc["order"]], gc["indices"], gc["indptr"]), shape=(n_tot, n_tot))

        self.factor = None
        self.precond = None
        if solver == "cg":
            inv_d = 1.0 / diag.ravel()
            self.precond = LinearOperator((n_tot, n_tot), matvec=lambda v: inv_d * v, dtype=np.float64)
        elif solver == "ilu_bicgstab":
            ilu = spilu(self.mat.tocsc(), drop_tol=1e-2, fill_factor=5)
            self.precond = LinearOperator((n_tot, n_tot), matvec=ilu.solve, dtype=np.float64)
        elif solver == "splu":
            self.factor = splu(self.mat.tocsc())
        else:
            raise ValueError(f"Unsupported solver {solver!r}; expected 'cg', 'ilu_bicgstab', or 'splu'")

        self.c_xyz = (c_x, c_y, c_z)
        self.assemble_s = time.perf_counter() - t1

    def _solve_vec(self, rhs: np.ndarray, x0: np.ndarray | None, rtol: float, maxiter: int) -> tuple[np.ndarray, int, float]:
        ts = time.perf_counter()
        if self.factor is not None:
            sol = self.factor.solve(rhs)
            return sol, 1, time.perf_counter() - ts
        if x0 is not None and x0.shape != rhs.shape:
            x0 = None
        iters = 0

        def _cb(_xk: np.ndarray) -> None:
            nonlocal iters
            iters += 1

        if self.solver == "ilu_bicgstab":
            sol, info = bicgstab(self.mat, rhs, x0=x0, rtol=rtol, atol=0.0, maxiter=maxiter, M=self.precond, callback=_cb)
        else:
            sol, info = cg(self.mat, rhs, x0=x0, rtol=rtol, atol=0.0, maxiter=maxiter, M=self.precond, callback=_cb)
        self.last_solver_info = int(info)
        if info != 0:
            warnings.warn(
                f"CoarseFVMOperator {self.solver} did not converge cleanly "
                f"(info={info}, iters={iters}, maxiter={maxiter}, rtol={rtol})",
                RuntimeWarning,
                stacklevel=2,
            )
        return sol, iters, time.perf_counter() - ts

    def _ghost_smooth_all(self, u_cells: np.ndarray, *, primal: bool) -> np.ndarray:
        sc = self.scene
        h_cell = float(self.gc["h"])
        u = u_cells
        if self.phi_C is not None:
            u = _ghost_continue_solid(
                u, self.phi_C, self.ext_all,
                mode="robin", h_robin=float(sc.h_C), target_val=float(sc.u_C) if primal else 0.0, h_cell=h_cell,
            )
        if self.phi_M is not None:
            u = _ghost_continue_solid(
                u, self.phi_M, self.ext_all,
                mode="neumann", g_neumann=float(sc.g_N) if primal else 0.0, h_cell=h_cell,
            )
        if self.phi_L is not None:
            u = _ghost_continue_solid(
                u, self.phi_L, self.ext_all,
                mode="dirichlet", target_val=float(sc.g_D) if primal else 0.0, h_cell=h_cell,
            )
        return u

    def solve_primal(
        self,
        *,
        x0: np.ndarray | None = None,
        rtol: float = 1e-6,
        maxiter: int = 800,
        alpha_lift: float = 0.0,
        return_faces: bool = False,
    ) -> tuple[BSpline3D, np.ndarray, int, float] | tuple[BSpline3D, np.ndarray, dict[str, np.ndarray], int, float]:
        sc = self.scene
        gc = self.gc
        nx, ny, nz = self.nx, self.ny, self.nz
        dx, dy, dz = gc["dx"], gc["dy"], gc["dz"]
        vol = gc["vol"]
        ax, ay, az = gc["ax"], gc["ay"], gc["az"]
        c_x, c_y, c_z = self.c_xyz

        rhs_p = np.zeros((nx, ny, nz), dtype=np.float64)
        if self.chi_I is not None and sc.q_I != 0.0:
            rhs_p += (vol * float(sc.q_I)) * self.chi_I
        if self.phi_C is not None and sc.u_C != 0.0:
            rhs_p += self.rob_diag * float(sc.u_C)
        if self.phi_M is not None and sc.g_N != 0.0:
            rhs_p += self.neu_area * float(sc.g_N)
        if self.phi_L is not None and sc.g_D != 0.0:
            rhs_p += self.dir_diag * float(sc.g_D)

        flux_p = None
        if sc.outer_value != 0.0:
            hb_uv = float(sc.beta_box) * float(sc.outer_value)
            rhs_p[0, :, :] += ax * hb_uv * c_x
            rhs_p[-1, :, :] += ax * hb_uv * c_x
            rhs_p[:, 0, :] += ay * hb_uv * c_y
            rhs_p[:, -1, :] += ay * hb_uv * c_y
            rhs_p[:, :, 0] += az * hb_uv * c_z
            rhs_p[:, :, -1] += az * hb_uv * c_z
            flux_p = {
                "x-": np.full((ny, nz), hb_uv),
                "x+": np.full((ny, nz), hb_uv),
                "y-": np.full((nx, nz), hb_uv),
                "y+": np.full((nx, nz), hb_uv),
                "z-": np.full((nx, ny), hb_uv),
                "z+": np.full((nx, ny), hb_uv),
            }
        rhs_p[~self.ext_all] = 0.0

        xp, it_p, dt_p = self._solve_vec(rhs_p.ravel(), x0, rtol=rtol, maxiter=maxiter)
        t_lift = time.perf_counter()
        u_smooth = self._ghost_smooth_all(xp.reshape(nx, ny, nz), primal=True)
        nodal, faces = _reconstruct_nodal_box(u_smooth, float(sc.k), float(sc.beta_box), flux_p, dx, dy, dz)
        sp_p = lift_spline3d(nodal, sc, alpha=alpha_lift)
        total_t = dt_p + (time.perf_counter() - t_lift)
        if return_faces:
            return sp_p, xp, faces, it_p, total_t
        return sp_p, xp, it_p, total_t

    def solve_adjoint(
        self,
        e_box: np.ndarray | list[np.ndarray],
        *,
        x0: np.ndarray | None = None,
        rtol: float = 1e-6,
        maxiter: int = 800,
        alpha_lift: float = 0.0,
    ) -> tuple[BSpline3D, np.ndarray, int, float]:
        sc = self.scene
        gc = self.gc
        nx, ny, nz = self.nx, self.ny, self.nz
        dx, dy, dz = gc["dx"], gc["dy"], gc["dz"]
        ax, ay, az = gc["ax"], gc["ay"], gc["az"]
        c_x, c_y, c_z = self.c_xyz

        t_rhs = time.perf_counter()
        eb_faces = (
            [np.asarray(f, dtype=np.float64) for f in e_box]
            if isinstance(e_box, (list, tuple))
            else split_box_faces(np.asarray(e_box, dtype=np.float64), sc)
        )
        x0_b, y0_b, z0_b = sc.box_lo
        x1_b, y1_b, z1_b = sc.box_hi
        xe, ye, ze = gc["xe"], gc["ye"], gc["ze"]
        flux_a = {
            "x-": resample_face_grid(eb_faces[0], ye, ze, y0_b, y1_b, z0_b, z1_b),
            "x+": resample_face_grid(eb_faces[1], ye, ze, y0_b, y1_b, z0_b, z1_b),
            "y-": resample_face_grid(eb_faces[2], xe, ze, x0_b, x1_b, z0_b, z1_b),
            "y+": resample_face_grid(eb_faces[3], xe, ze, x0_b, x1_b, z0_b, z1_b),
            "z-": resample_face_grid(eb_faces[4], xe, ye, x0_b, x1_b, y0_b, y1_b),
            "z+": resample_face_grid(eb_faces[5], xe, ye, x0_b, x1_b, y0_b, y1_b),
        }
        rhs_a = np.zeros((nx, ny, nz), dtype=np.float64)
        rhs_a[0, :, :] += ax * flux_a["x-"] * c_x
        rhs_a[-1, :, :] += ax * flux_a["x+"] * c_x
        rhs_a[:, 0, :] += ay * flux_a["y-"] * c_y
        rhs_a[:, -1, :] += ay * flux_a["y+"] * c_y
        rhs_a[:, :, 0] += az * flux_a["z-"] * c_z
        rhs_a[:, :, -1] += az * flux_a["z+"] * c_z
        rhs_a[~self.ext_all] = 0.0
        rhs_s = time.perf_counter() - t_rhs

        xa, it_a, dt_a = self._solve_vec(rhs_a.ravel(), x0, rtol=rtol, maxiter=maxiter)
        t_lift = time.perf_counter()
        lam_smooth = self._ghost_smooth_all(xa.reshape(nx, ny, nz), primal=False)
        nodal, _ = _reconstruct_nodal_box(lam_smooth, float(sc.k), float(sc.beta_box), flux_a, dx, dy, dz)
        sp_a = lift_spline3d(nodal, sc, alpha=alpha_lift)
        return sp_a, xa, it_a, rhs_s + dt_a + (time.perf_counter() - t_lift)


@dataclass(frozen=True)
class FVMVerifyResult:
    """High-resolution independent 3D FVM verification solution on the observation box faces."""

    grid_shape: tuple[int, int, int]
    box_faces_flat: np.ndarray
    box_faces_list: list[np.ndarray]
    spline: BSpline3D
    iters: int
    total_s: float


def solve_fvm_verify(
    scene: FourPhysicsScene,
    *,
    meshes: dict[str, LBVH] | None = None,
    mesh_src: LBVH | None = None,
    mesh_robin: LBVH | None = None,
    mesh_neumann: LBVH | None = None,
    mesh_dirichlet: LBVH | None = None,
    grid_shape: tuple[int, int, int] = (144, 24, 48),
    solver: str = "cg",
    rtol: float = 1e-10,
    maxiter: int = 3000,
    backend: str = "metal",
) -> FVMVerifyResult:
    """High-resolution independent cut-cell 3D FVM verification solver."""
    t0 = time.perf_counter()
    op = CoarseFVMOperator(
        scene,
        meshes=meshes,
        mesh_src=mesh_src,
        mesh_robin=mesh_robin,
        mesh_neumann=mesh_neumann,
        mesh_dirichlet=mesh_dirichlet,
        grid_shape=grid_shape,
        solver=solver,
        exact_I_sub=2,
        backend=backend,
    )
    sp_p, _xp, faces_fvm, it_p, _dt_p = op.solve_primal(rtol=rtol, maxiter=maxiter, return_faces=True)

    x0, y0, z0 = scene.box_lo
    x1, y1, z1 = scene.box_hi
    face_specs = [
        ("x-", y0, y1, z0, z1),
        ("x+", y0, y1, z0, z1),
        ("y-", x0, x1, z0, z1),
        ("y+", x0, x1, z0, z1),
        ("z-", x0, x1, y0, y1),
        ("z+", x0, x1, y0, y1),
    ]
    obs_faces: list[np.ndarray] = []
    for (fname, u0, u1, v0, v1), (ru, rv) in zip(face_specs, scene.face_res):
        eu = np.linspace(u0, u1, int(ru) + 1, dtype=np.float64)
        ev = np.linspace(v0, v1, int(rv) + 1, dtype=np.float64)
        obs_faces.append(resample_face_grid(faces_fvm[fname], eu, ev, u0, u1, v0, v1))
    flat = np.concatenate([f.ravel() for f in obs_faces])
    return FVMVerifyResult(
        grid_shape=grid_shape,
        box_faces_flat=flat,
        box_faces_list=obs_faces,
        spline=sp_p,
        iters=it_p,
        total_s=time.perf_counter() - t0,
    )
