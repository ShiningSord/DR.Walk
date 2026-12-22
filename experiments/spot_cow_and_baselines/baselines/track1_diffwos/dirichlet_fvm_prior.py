"""Coarse cut-cell 3D FVM prior for Track 1 (Tight Anisotropic Box Moving Dirichlet)."""

from __future__ import annotations

from functools import lru_cache
import time

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import LinearOperator, cg

from drwalk.metal import LBVH, mesh_signed_distance

from .metal import AnisoBSpline3D, AnisoDirichletProblem


@lru_cache(maxsize=8)
def _aniso_grid_cache(
    box_half: tuple[float, float, float],
    grid_shape: tuple[int, int, int],
) -> dict[str, object]:
    hx, hy, hz = [float(v) for v in box_half]
    nx, ny, nz = [int(v) for v in grid_shape]
    dx, dy, dz = 2.0 * hx / nx, 2.0 * hy / ny, 2.0 * hz / nz
    ex = np.linspace(-hx, hx, nx + 1, dtype=np.float64)
    ey = np.linspace(-hy, hy, ny + 1, dtype=np.float64)
    ez = np.linspace(-hz, hz, nz + 1, dtype=np.float64)
    cx = 0.5 * (ex[:-1] + ex[1:])
    cy = 0.5 * (ey[:-1] + ey[1:])
    cz = 0.5 * (ez[:-1] + ez[1:])
    xx, yy, zz = np.meshgrid(cx, cy, cz, indexing="ij")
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
    return {
        "shape": (nx, ny, nz),
        "box_half": (hx, hy, hz),
        "d": (dx, dy, dz),
        "areas": (dy * dz, dx * dz, dx * dy),
        "vol": dx * dy * dz,
        "edges": (ex, ey, ez),
        "centers": (cx, cy, cz),
        "pts": pts,
        "indptr": marker.indptr.copy(),
        "indices": marker.indices.copy(),
        "order": (marker.data - 1).copy(),
    }


def _overlap_1d(edges: np.ndarray, lo: float, hi: float, m: int) -> np.ndarray:
    bins = np.linspace(lo, hi, m + 1, dtype=np.float64)
    left = np.maximum(edges[:-1, None], bins[None, :-1])
    right = np.minimum(edges[1:, None], bins[None, 1:])
    return np.maximum(0.0, right - left)


@lru_cache(maxsize=8)
def _box_face_overlaps(
    box_half: tuple[float, float, float],
    grid_shape: tuple[int, int, int],
    res: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    gc = _aniso_grid_cache(box_half, grid_shape)
    ex, ey, ez = gc["edges"]
    hx, hy, hz = box_half
    return (
        _overlap_1d(ex, -hx, hx, res),
        _overlap_1d(ey, -hy, hy, res),
        _overlap_1d(ez, -hz, hz, res),
    )


_NBR_PAIRS = (
    ((slice(1, None), slice(None), slice(None)), (slice(None, -1), slice(None), slice(None))),
    ((slice(None, -1), slice(None), slice(None)), (slice(1, None), slice(None), slice(None))),
    ((slice(None), slice(1, None), slice(None)), (slice(None), slice(None, -1), slice(None))),
    ((slice(None), slice(None, -1), slice(None)), (slice(None), slice(1, None), slice(None))),
    ((slice(None), slice(None), slice(1, None)), (slice(None), slice(None), slice(None, -1))),
    ((slice(None), slice(None), slice(None, -1)), (slice(None), slice(None), slice(1, None))),
)


def _ghost_continue_dirichlet(
    u_cells: np.ndarray,
    phi: np.ndarray,
    ext_mask: np.ndarray,
    g_val: float,
    n_rings: int = 2,
    n_harm: int = 12,
) -> np.ndarray:
    """Smooth C^1 linear normal reflection across phi = 0 for Dirichlet BC u(0) = g_val."""
    u = u_cells.copy()
    inside = ~ext_mask
    if not np.any(inside):
        return u
    known = ext_mask.copy()
    for _ in range(n_rings):
        vsum = np.zeros_like(u)
        cnt = np.zeros_like(u)
        rem = inside & (~known)
        if not np.any(rem):
            break
        for sl_in, sl_ex in _NBR_PAIRS:
            m = rem[sl_in] & known[sl_ex]
            if not np.any(m):
                continue
            p_ex = np.maximum(phi[sl_ex][m], 1e-4)
            p_in = phi[sl_in][m]
            ratio = np.clip(p_in / p_ex, -1.5, 0.0)
            cand = float(g_val) + (u[sl_ex][m] - float(g_val)) * ratio
            vsum[sl_in][m] += cand
            cnt[sl_in][m] += 1.0
        filled = rem & (cnt > 0.0)
        if not np.any(filled):
            break
        u[filled] = vsum[filled] / cnt[filled]
        known |= filled

    deep = inside & (~known)
    if np.any(deep):
        u[deep] = float(g_val)
        m_in = deep[1:-1, 1:-1, 1:-1]
        if np.any(m_in):
            for _ in range(n_harm):
                nbr = (
                    u[:-2, 1:-1, 1:-1] + u[2:, 1:-1, 1:-1]
                    + u[1:-1, :-2, 1:-1] + u[1:-1, 2:, 1:-1]
                    + u[1:-1, 1:-1, :-2] + u[1:-1, 1:-1, 2:]
                ) / 6.0
                u[1:-1, 1:-1, 1:-1][m_in] = nbr[m_in]
    return u


def _cells_to_nodal_robin(
    u_cells: np.ndarray,
    d_xyz: tuple[float, float, float],
    k: float,
    h_rob: float,
    e_faces_on_cells: tuple[np.ndarray, ...] | None = None,
) -> np.ndarray:
    """Convert cell-centered (nx, ny, nz) field to inclusive (nz+1, ny+1, nx+1) nodal grid."""
    nx, ny, nz = u_cells.shape
    dx, dy, dz = d_xyz

    def _face_val(u0: np.ndarray, step: float, g_rob: np.ndarray | None) -> np.ndarray:
        c0 = 2.0 * k / step
        num = c0 * u0 if g_rob is None else (c0 * u0 + g_rob)
        return num / (c0 + h_rob)

    g0 = None if e_faces_on_cells is None else e_faces_on_cells
    ux = np.empty((nx + 1, ny, nz), dtype=np.float64)
    ux[0] = _face_val(u_cells[0], dx, None if g0 is None else g0[0])
    ux[-1] = _face_val(u_cells[-1], dx, None if g0 is None else g0[1])
    ux[1:-1] = 0.5 * (u_cells[:-1] + u_cells[1:])

    def _pad_x(face_arr: np.ndarray | None) -> np.ndarray | None:
        if face_arr is None:
            return None
        out = np.empty((nx + 1, face_arr.shape[1]), dtype=np.float64)
        out[0], out[-1] = face_arr[0], face_arr[-1]
        out[1:-1] = 0.5 * (face_arr[:-1] + face_arr[1:])
        return out

    uy = np.empty((nx + 1, ny + 1, nz), dtype=np.float64)
    uy[:, 0, :] = _face_val(ux[:, 0, :], dy, None if g0 is None else _pad_x(g0[2]))
    uy[:, -1, :] = _face_val(ux[:, -1, :], dy, None if g0 is None else _pad_x(g0[3]))
    uy[:, 1:-1, :] = 0.5 * (ux[:, :-1, :] + ux[:, 1:, :])

    def _pad_xy(face_arr: np.ndarray | None) -> np.ndarray | None:
        if face_arr is None:
            return None
        tmp = np.empty((nx + 1, ny), dtype=np.float64)
        tmp[0], tmp[-1] = face_arr[0], face_arr[-1]
        tmp[1:-1] = 0.5 * (face_arr[:-1] + face_arr[1:])
        out = np.empty((nx + 1, ny + 1), dtype=np.float64)
        out[:, 0], out[:, -1] = tmp[:, 0], tmp[:, -1]
        out[:, 1:-1] = 0.5 * (tmp[:, :-1] + tmp[:, 1:])
        return out

    uz = np.empty((nx + 1, ny + 1, nz + 1), dtype=np.float64)
    uz[:, :, 0] = _face_val(uy[:, :, 0], dz, None if g0 is None else _pad_xy(g0[4]))
    uz[:, :, -1] = _face_val(uy[:, :, -1], dz, None if g0 is None else _pad_xy(g0[5]))
    uz[:, :, 1:-1] = 0.5 * (uy[:, :, :-1] + uy[:, :, 1:])
    return np.ascontiguousarray(np.transpose(uz, (2, 1, 0)))


class DirichletFVMOperator:
    """Cut-cell 3D FVM operator for Track 1 (tight anisotropic Robin box, interior Dirichlet obstacle)."""

    def __init__(
        self,
        problem: AnisoDirichletProblem,
        vertices: np.ndarray,
        faces: np.ndarray,
        *,
        grid_shape: tuple[int, int, int] = (36, 22, 36),
        backend: str = "metal",
    ) -> None:
        t0 = time.perf_counter()
        self.problem = problem
        self.shape = tuple(int(s) for s in grid_shape)
        gc = _aniso_grid_cache(problem.box_half, self.shape)
        self.gc = gc
        nx, ny, nz = self.shape
        dx, dy, dz = gc["d"]
        ax, ay, az = gc["areas"]
        vol = float(gc["vol"])
        n_tot = nx * ny * nz
        k = float(problem.k)
        sigma = float(problem.sigma)
        h_rob = float(problem.h)

        sdf_bvh = LBVH.build(vertices, faces)
        phi = mesh_signed_distance(sdf_bvh, gc["pts"], backend=backend).astype(np.float64).reshape(nx, ny, nz)
        self.phi = phi
        ext = phi > 0.0
        self.ext = ext

        tx = np.full((nx - 1, ny, nz), k * ax / dx, dtype=np.float64)
        ty = np.full((nx, ny - 1, nz), k * ay / dy, dtype=np.float64)
        tz = np.full((nx, ny, nz - 1), k * az / dz, dtype=np.float64)
        cut_diag = np.zeros((nx, ny, nz), dtype=np.float64)

        axis_specs = (
            (tx, k * ax / dx, (slice(None, -1), slice(None), slice(None)), (slice(1, None), slice(None), slice(None))),
            (ty, k * ay / dy, (slice(None), slice(None, -1), slice(None)), (slice(None), slice(1, None), slice(None))),
            (tz, k * az / dz, (slice(None), slice(None), slice(None, -1)), (slice(None), slice(None), slice(1, None))),
        )
        for t_arr, t_base, sl_a, sl_b in axis_specs:
            ea, eb = ext[sl_a], ext[sl_b]
            cut_ab = ea & (~eb)
            cut_ba = (~ea) & eb
            if np.any(cut_ab):
                pa, pb = phi[sl_a][cut_ab], phi[sl_b][cut_ab]
                theta = np.clip(pa / np.maximum(pa - pb, 1e-12), 0.10, 1.0)
                cut_diag[sl_a][cut_ab] += t_base / theta
                t_arr[cut_ab] = 0.0
            if np.any(cut_ba):
                pa, pb = phi[sl_a][cut_ba], phi[sl_b][cut_ba]
                theta = np.clip(pb / np.maximum(pb - pa, 1e-12), 0.10, 1.0)
                cut_diag[sl_b][cut_ba] += t_base / theta
                t_arr[cut_ba] = 0.0
            t_arr[(~ea) | (~eb)] = 0.0

        self.cut_diag = cut_diag
        diag = cut_diag + sigma * vol
        diag[:-1, :, :] += tx
        diag[1:, :, :] += tx
        diag[:, :-1, :] += ty
        diag[:, 1:, :] += ty
        diag[:, :, :-1] += tz
        diag[:, :, 1:] += tz

        self.rob_scale = (
            1.0 / (1.0 + h_rob * dx / (2.0 * k)),
            1.0 / (1.0 + h_rob * dy / (2.0 * k)),
            1.0 / (1.0 + h_rob * dz / (2.0 * k)),
        )
        diag[0, :, :] += h_rob * ax * self.rob_scale[0]
        diag[-1, :, :] += h_rob * ax * self.rob_scale[0]
        diag[:, 0, :] += h_rob * ay * self.rob_scale[1]
        diag[:, -1, :] += h_rob * ay * self.rob_scale[1]
        diag[:, :, 0] += h_rob * az * self.rob_scale[2]
        diag[:, :, -1] += h_rob * az * self.rob_scale[2]

        diag[~ext] = 1.0
        ntx, nty, ntz = -tx.ravel(), -ty.ravel(), -tz.ravel()
        vals = np.concatenate([diag.ravel(), ntx, ntx, nty, nty, ntz, ntz])
        self.mat = sparse.csr_matrix((vals[gc["order"]], gc["indices"], gc["indptr"]), shape=(n_tot, n_tot))
        inv_d = 1.0 / diag.ravel()
        self.precond = LinearOperator((n_tot, n_tot), matvec=lambda v: inv_d * v, dtype=np.float64)
        self.assemble_s = time.perf_counter() - t0

    def solve_primal(self, *, x0: np.ndarray | None = None, rtol: float = 1e-6) -> tuple[AnisoBSpline3D, np.ndarray, float]:
        t0 = time.perf_counter()
        g_d = float(self.problem.inner_value)
        rhs = (self.cut_diag * g_d).copy()
        rhs[~self.ext] = g_d
        sol, _ = cg(self.mat, rhs.ravel(), x0=x0, rtol=rtol, atol=0.0, maxiter=500, M=self.precond)
        u_cells = sol.reshape(self.shape)
        u_smooth = _ghost_continue_dirichlet(u_cells, self.phi, self.ext, g_d)
        nodal = _cells_to_nodal_robin(u_smooth, self.gc["d"], float(self.problem.k), float(self.problem.h))
        sp = AnisoBSpline3D.from_nodal(nodal, self.problem.box_half)
        return sp, sol, time.perf_counter() - t0

    def solve_adjoint(
        self,
        e_box_grid: np.ndarray,
        *,
        x0: np.ndarray | None = None,
        rtol: float = 1e-6,
    ) -> tuple[AnisoBSpline3D, np.ndarray, float]:
        t0 = time.perf_counter()
        p = self.problem
        m = p.resolution
        e_faces = np.asarray(e_box_grid, dtype=np.float64).reshape(6, m, m)
        wx, wy, wz = _box_face_overlaps(p.box_half, self.shape, m)
        ax, ay, az = self.gc["areas"]
        rhs = np.zeros(self.shape, dtype=np.float64)

        int_xm = wy @ e_faces[0] @ wz.T
        int_xp = wy @ e_faces[1] @ wz.T
        int_ym = wx @ e_faces[2] @ wz.T
        int_yp = wx @ e_faces[3] @ wz.T
        int_zm = wx @ e_faces[4] @ wy.T
        int_zp = wx @ e_faces[5] @ wy.T

        rhs[0, :, :] += self.rob_scale[0] * int_xm
        rhs[-1, :, :] += self.rob_scale[0] * int_xp
        rhs[:, 0, :] += self.rob_scale[1] * int_ym
        rhs[:, -1, :] += self.rob_scale[1] * int_yp
        rhs[:, :, 0] += self.rob_scale[2] * int_zm
        rhs[:, :, -1] += self.rob_scale[2] * int_zp
        rhs[~self.ext] = 0.0

        sol, _ = cg(self.mat, rhs.ravel(), x0=x0, rtol=rtol, atol=0.0, maxiter=500, M=self.precond)
        lam_cells = sol.reshape(self.shape)
        lam_smooth = _ghost_continue_dirichlet(lam_cells, self.phi, self.ext, 0.0)
        e_on_cells = (int_xm / ax, int_xp / ax, int_ym / ay, int_yp / ay, int_zm / az, int_zp / az)
        nodal = _cells_to_nodal_robin(lam_smooth, self.gc["d"], float(p.k), float(p.h), e_on_cells)
        sp = AnisoBSpline3D.from_nodal(nodal, p.box_half)
        return sp, sol, time.perf_counter() - t0
