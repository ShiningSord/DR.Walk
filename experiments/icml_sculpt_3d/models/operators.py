"""Shared differentiable operators and Fast-SDF surrogate evaluator for the 3D four-physics scene."""

from __future__ import annotations

from typing import Sequence

import numpy as np
from scipy.linalg import eigh_tridiagonal
import torch
import torch.nn as nn

from drwalk.fast_sdf import diff_mesh_sdf_on_grid, mps_lbvh_sdf, pullback_sdf_grad
from drwalk.metal import BSpline3D
from drwalk.sobolev_lift import lift_spline3d

from ..scene import FourPhysicsScene, LETTER_NAMES, face_cell_areas, split_box_faces
from .fvm_prior import _grid_cache, _overlap_matrix_1d, _reconstruct_nodal_box

DEFAULT_GRID_SHAPE: tuple[int, int, int] = (108, 18, 36)
SDF_NORM_SCALE: float = 0.15


def get_grid_geometry(
    scene: FourPhysicsScene,
    grid_shape: tuple[int, int, int] = DEFAULT_GRID_SHAPE,
) -> dict[str, object]:
    """Return cached FVM grid metadata (cell centers, edges, spacings, pts)."""
    nx, ny, nz = (int(v) for v in grid_shape)
    return _grid_cache(scene.box_lo, scene.box_hi, nx, ny, nz)


def normalized_coord_channels(
    scene: FourPhysicsScene,
    grid_shape: tuple[int, int, int] = DEFAULT_GRID_SHAPE,
) -> np.ndarray:
    """Return (3, nx, ny, nz) float32 normalized coordinate grid [x/0.72, y/0.08, z/0.23]."""
    gc = get_grid_geometry(scene, grid_shape)
    xc = gc["xc"] / max(abs(scene.box_lo[0]), abs(scene.box_hi[0]))
    yc = gc["yc"] / max(abs(scene.box_lo[1]), abs(scene.box_hi[1]))
    zc = gc["zc"] / max(abs(scene.box_lo[2]), abs(scene.box_hi[2]))
    xx, yy, zz = np.meshgrid(xc, yc, zc, indexing="ij")
    return np.ascontiguousarray(np.stack([xx, yy, zz], axis=0), dtype=np.float32)


def _build_1d_robin_laplacian_eig(
    n: int,
    d: float,
    k_val: float,
    beta_box: float,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Exact eigendecomposition of 1D FVM Robin Laplacian (per unit volume)."""
    c = 1.0 / (1.0 + (0.5 * d * beta_box) / k_val)
    inv_d2 = k_val / (d * d)
    diag = np.full(n, 2.0 * inv_d2, dtype=np.float64)
    if n == 1:
        diag[0] = 2.0 * (beta_box * c) / d
        return diag.copy(), np.ones((1, 1), dtype=np.float64), c
    diag[0] = inv_d2 + (beta_box * c) / d
    diag[-1] = inv_d2 + (beta_box * c) / d
    off = np.full(n - 1, -inv_d2, dtype=np.float64)
    mu, q = eigh_tridiagonal(diag, off)
    return np.ascontiguousarray(mu, dtype=np.float64), np.ascontiguousarray(q, dtype=np.float64), c


class EmptyBoxAdjointOperator:
    """Exact separable eigendecomposition solver for the empty-box adjoint PDE A_0 lam_0 = rhs_a."""

    def __init__(
        self,
        scene: FourPhysicsScene,
        grid_shape: tuple[int, int, int] = DEFAULT_GRID_SHAPE,
    ) -> None:
        self.scene = scene
        self.grid_shape = tuple(int(v) for v in grid_shape)
        nx, ny, nz = self.grid_shape
        self.nx, self.ny, self.nz = nx, ny, nz

        gc = get_grid_geometry(scene, self.grid_shape)
        self.gc = gc
        dx, dy, dz = float(gc["dx"]), float(gc["dy"]), float(gc["dz"])
        self.dx, self.dy, self.dz = dx, dy, dz
        self.vol = float(gc["vol"])
        self.ax, self.ay, self.az = float(gc["ax"]), float(gc["ay"]), float(gc["az"])

        k_val = float(scene.k)
        hb = float(scene.beta_box)
        sigma = float(scene.sigma)

        self.mu_x, self.q_x, self.c_x = _build_1d_robin_laplacian_eig(nx, dx, k_val, hb)
        self.mu_y, self.q_y, self.c_y = _build_1d_robin_laplacian_eig(ny, dy, k_val, hb)
        self.mu_z, self.q_z, self.c_z = _build_1d_robin_laplacian_eig(nz, dz, k_val, hb)
        self.q_x_t = np.ascontiguousarray(self.q_x.T)
        self.q_y_t = np.ascontiguousarray(self.q_y.T)
        self.q_z_t = np.ascontiguousarray(self.q_z.T)

        eig_sum = (
            self.mu_x[:, None, None]
            + self.mu_y[None, :, None]
            + self.mu_z[None, None, :]
            + sigma
        )
        self.inv_denom = np.ascontiguousarray(1.0 / (self.vol * eig_sum), dtype=np.float64)

        x0, y0, z0 = scene.box_lo
        x1, y1, z1 = scene.box_hi
        xe, ye, ze = gc["xe"], gc["ye"], gc["ze"]
        face_specs = [
            ("x-", ye, ze, y0, y1, z0, z1),
            ("x+", ye, ze, y0, y1, z0, z1),
            ("y-", xe, ze, x0, x1, z0, z1),
            ("y+", xe, ze, x0, x1, z0, z1),
            ("z-", xe, ye, x0, x1, y0, y1),
            ("z+", xe, ye, x0, x1, y0, y1),
        ]
        self._obs_to_fvm: list[tuple[str, np.ndarray, np.ndarray]] = []
        for (fname, eu, ev, u0, u1, v0, v1), (ru, rv) in zip(face_specs, scene.face_res):
            wu = np.ascontiguousarray(_overlap_matrix_1d(eu, u0, u1, int(ru)), dtype=np.float64)
            wv_t = np.ascontiguousarray(_overlap_matrix_1d(ev, v0, v1, int(rv)).T, dtype=np.float64)
            self._obs_to_fvm.append((fname, wu, wv_t))

    def flux_and_rhs(
        self,
        e_box: np.ndarray | Sequence[np.ndarray],
    ) -> tuple[dict[str, np.ndarray], np.ndarray]:
        if isinstance(e_box, (list, tuple)):
            eb_faces = [np.asarray(f, dtype=np.float64) for f in e_box]
        else:
            eb_faces = split_box_faces(np.asarray(e_box, dtype=np.float64).ravel(), self.scene)

        flux_a: dict[str, np.ndarray] = {}
        for (fname, wu, wv_t), f_arr in zip(self._obs_to_fvm, eb_faces):
            flux_a[fname] = wu @ f_arr @ wv_t

        rhs = np.zeros(self.grid_shape, dtype=np.float64)
        rhs[0, :, :] += (self.ax * self.c_x) * flux_a["x-"]
        rhs[-1, :, :] += (self.ax * self.c_x) * flux_a["x+"]
        rhs[:, 0, :] += (self.ay * self.c_y) * flux_a["y-"]
        rhs[:, -1, :] += (self.ay * self.c_y) * flux_a["y+"]
        rhs[:, :, 0] += (self.az * self.c_z) * flux_a["z-"]
        rhs[:, :, -1] += (self.az * self.c_z) * flux_a["z+"]
        return flux_a, rhs

    def solve_rhs(self, rhs: np.ndarray) -> np.ndarray:
        arr = np.asarray(rhs, dtype=np.float64)
        single = arr.ndim == 3
        if single:
            nx, ny, nz = self.nx, self.ny, self.nz
            if arr.shape != self.grid_shape:
                raise ValueError(f"Expected grid shape {self.grid_shape}, got {arr.shape}")
            t1 = (self.q_x_t @ arr.reshape(nx, ny * nz)).reshape(nx, ny, nz)
            t2 = np.matmul(self.q_y_t, t1)
            t3 = (t2.reshape(nx * ny, nz) @ self.q_z).reshape(nx, ny, nz)
            t3 *= self.inv_denom
            s2 = (t3.reshape(nx * ny, nz) @ self.q_z_t).reshape(nx, ny, nz)
            s1 = np.matmul(self.q_y, s2)
            return (self.q_x @ s1.reshape(nx, ny * nz)).reshape(nx, ny, nz)

        b, nx, ny, nz = arr.shape
        if (nx, ny, nz) != self.grid_shape:
            raise ValueError(f"Expected grid shape {self.grid_shape}, got {(nx, ny, nz)}")
        t1 = np.matmul(self.q_x_t, arr.reshape(b, nx, ny * nz)).reshape(b, nx, ny, nz)
        t2 = np.matmul(self.q_y_t, t1)
        t3 = (t2.reshape(b * nx * ny, nz) @ self.q_z).reshape(b, nx, ny, nz)
        t3 *= self.inv_denom[None, ...]
        s2 = (t3.reshape(b * nx * ny, nz) @ self.q_z_t).reshape(b, nx, ny, nz)
        s1 = np.matmul(self.q_y, s2)
        return np.matmul(self.q_x, s1.reshape(b, nx, ny * nz)).reshape(b, nx, ny, nz)

    def _inverse_eig_transform_single(self, spec: np.ndarray) -> np.ndarray:
        nx, ny, nz = self.nx, self.ny, self.nz
        s2 = (spec.reshape(nx * ny, nz) @ self.q_z_t).reshape(nx, ny, nz)
        s1 = np.matmul(self.q_y, s2)
        return (self.q_x @ s1.reshape(nx, ny * nz)).reshape(nx, ny, nz)

    def solve(
        self,
        e_box: np.ndarray | Sequence[np.ndarray],
    ) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        """Solve A_0 lam_0 = rhs_a(e_box) directly from the 6 boundary faces."""
        if isinstance(e_box, (list, tuple)):
            eb_faces = [np.asarray(f, dtype=np.float64) for f in e_box]
        else:
            eb_faces = split_box_faces(np.asarray(e_box, dtype=np.float64).ravel(), self.scene)

        flux_a: dict[str, np.ndarray] = {}
        for (fname, wu, wv_t), f_arr in zip(self._obs_to_fvm, eb_faces):
            flux_a[fname] = wu @ f_arr @ wv_t

        fxm = (self.ax * self.c_x) * (self.q_y_t @ flux_a["x-"] @ self.q_z)
        fxp = (self.ax * self.c_x) * (self.q_y_t @ flux_a["x+"] @ self.q_z)
        fym = (self.ay * self.c_y) * (self.q_x_t @ flux_a["y-"] @ self.q_z)
        fyp = (self.ay * self.c_y) * (self.q_x_t @ flux_a["y+"] @ self.q_z)
        fzm = (self.az * self.c_z) * (self.q_x_t @ flux_a["z-"] @ self.q_y)
        fzp = (self.az * self.c_z) * (self.q_x_t @ flux_a["z+"] @ self.q_y)

        spec = self.q_x[0, :, None, None] * fxm[None, :, :]
        spec += self.q_x[-1, :, None, None] * fxp[None, :, :]
        spec += self.q_y[0, None, :, None] * fym[:, None, :]
        spec += self.q_y[-1, None, :, None] * fyp[:, None, :]
        spec += self.q_z[0, None, None, :] * fzm[:, :, None]
        spec += self.q_z[-1, None, None, :] * fzp[:, :, None]
        spec *= self.inv_denom
        lam_0 = self._inverse_eig_transform_single(spec)
        return lam_0, flux_a

    def solve_batch(self, e_box_batch: np.ndarray) -> np.ndarray:
        """Solve A_0 lam_0 = rhs_a(e_box) for a batch (B, total_box_cells) -> (B, nx, ny, nz)."""
        eb = np.asarray(e_box_batch, dtype=np.float64)
        if eb.ndim != 2 or eb.shape[1] != self.scene.total_box_cells:
            raise ValueError(f"Expected shape (B, {self.scene.total_box_cells}), got {eb.shape}")
        b = eb.shape[0]
        rhs = np.zeros((b, self.nx, self.ny, self.nz), dtype=np.float64)
        offs = self.scene.face_offsets
        for f_idx, ((fname, wu, wv_t), (ru, rv)) in enumerate(zip(self._obs_to_fvm, self.scene.face_res)):
            o = offs[f_idx]
            f_arr = eb[:, o : o + ru * rv].reshape(b, ru, rv)
            fl = np.matmul(np.matmul(wu, f_arr), wv_t)
            if fname == "x-":
                rhs[:, 0, :, :] += (self.ax * self.c_x) * fl
            elif fname == "x+":
                rhs[:, -1, :, :] += (self.ax * self.c_x) * fl
            elif fname == "y-":
                rhs[:, :, 0, :] += (self.ay * self.c_y) * fl
            elif fname == "y+":
                rhs[:, :, -1, :] += (self.ay * self.c_y) * fl
            elif fname == "z-":
                rhs[:, :, :, 0] += (self.az * self.c_z) * fl
            elif fname == "z+":
                rhs[:, :, :, -1] += (self.az * self.c_z) * fl
        return self.solve_rhs(rhs)


def _build_fvm_to_obs_matrices(
    scene: FourPhysicsScene,
    grid_shape: tuple[int, int, int] = DEFAULT_GRID_SHAPE,
) -> tuple[tuple[float, float, float], list[tuple[str, np.ndarray, np.ndarray]]]:
    gc = get_grid_geometry(scene, grid_shape)
    nx, ny, nz = (int(v) for v in grid_shape)
    dx, dy, dz = float(gc["dx"]), float(gc["dy"]), float(gc["dz"])
    k_val = float(scene.k)
    hb = float(scene.beta_box)
    c_x = 1.0 / (1.0 + (0.5 * dx * hb) / k_val)
    c_y = 1.0 / (1.0 + (0.5 * dy * hb) / k_val)
    c_z = 1.0 / (1.0 + (0.5 * dz * hb) / k_val)

    x0, y0, z0 = scene.box_lo
    x1, y1, z1 = scene.box_hi
    face_specs = [
        ("x-", ny, nz, y0, y1, z0, z1),
        ("x+", ny, nz, y0, y1, z0, z1),
        ("y-", nx, nz, x0, x1, z0, z1),
        ("y+", nx, nz, x0, x1, z0, z1),
        ("z-", nx, ny, x0, x1, y0, y1),
        ("z+", nx, ny, x0, x1, y0, y1),
    ]
    mats: list[tuple[str, np.ndarray, np.ndarray]] = []
    for (fname, n_fu, n_fv, u0, u1, v0, v1), (ru, rv) in zip(face_specs, scene.face_res):
        eu = np.linspace(u0, u1, int(ru) + 1, dtype=np.float64)
        ev = np.linspace(v0, v1, int(rv) + 1, dtype=np.float64)
        wu = np.ascontiguousarray(_overlap_matrix_1d(eu, u0, u1, n_fu), dtype=np.float64)
        wv_t = np.ascontiguousarray(_overlap_matrix_1d(ev, v0, v1, n_fv).T, dtype=np.float64)
        mats.append((fname, wu, wv_t))
    return (c_x, c_y, c_z), mats


def cells_to_box_faces_np(
    u_cells: np.ndarray,
    scene: FourPhysicsScene,
    grid_shape: tuple[int, int, int] = DEFAULT_GRID_SHAPE,
) -> np.ndarray:
    """Compute exact outer-box 5,376-cell field from smooth cell array (nx, ny, nz) (outer_value=0)."""
    if scene.outer_value != 0.0:
        raise NotImplementedError("cells_to_box_faces_np assumes scene.outer_value == 0.0")
    u = np.asarray(u_cells, dtype=np.float64)
    (c_x, c_y, c_z), mats = _build_fvm_to_obs_matrices(scene, grid_shape)
    face_traces = {
        "x-": u[0, :, :] * c_x,
        "x+": u[-1, :, :] * c_x,
        "y-": u[:, 0, :] * c_y,
        "y+": u[:, -1, :] * c_y,
        "z-": u[:, :, 0] * c_z,
        "z+": u[:, :, -1] * c_z,
    }
    chunks = [(wu @ face_traces[fname] @ wv_t).ravel() for fname, wu, wv_t in mats]
    return np.concatenate(chunks, axis=0)


class BoxTraceResampleOp(nn.Module):
    """Differentiable outer-box 2nd-order Robin trace + area-exact resampling to 5,376 box cells."""

    def __init__(
        self,
        scene: FourPhysicsScene,
        grid_shape: tuple[int, int, int] = DEFAULT_GRID_SHAPE,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        if scene.outer_value != 0.0:
            raise NotImplementedError("BoxTraceResampleOp assumes scene.outer_value == 0.0")
        self.scene = scene
        self.grid_shape = tuple(int(v) for v in grid_shape)
        (c_x, c_y, c_z), mats = _build_fvm_to_obs_matrices(scene, self.grid_shape)
        self.c_x = float(c_x)
        self.c_y = float(c_y)
        self.c_z = float(c_z)
        self.face_names = tuple(fname for fname, _, _ in mats)
        for idx, (_fname, wu, wv_t) in enumerate(mats):
            self.register_buffer(f"wu_{idx}", torch.as_tensor(wu, dtype=dtype))
            self.register_buffer(f"wvt_{idx}", torch.as_tensor(wv_t, dtype=dtype))

    def forward(self, u_cells: torch.Tensor) -> torch.Tensor:
        squeeze_b = False
        u = u_cells
        if u.ndim == 5:
            if u.shape[1] != 1:
                raise ValueError(f"Expected single channel (B, 1, nx, ny, nz), got {tuple(u.shape)}")
            u = u[:, 0]
        elif u.ndim == 3:
            u = u.unsqueeze(0)
            squeeze_b = True
        elif u.ndim != 4:
            raise ValueError(f"Expected 3D/4D/5D cell tensor, got {tuple(u.shape)}")

        if tuple(u.shape[1:]) != self.grid_shape:
            raise ValueError(f"Expected spatial shape {self.grid_shape}, got {tuple(u.shape[1:])}")

        traces = (
            u[:, 0, :, :] * self.c_x,
            u[:, -1, :, :] * self.c_x,
            u[:, :, 0, :] * self.c_y,
            u[:, :, -1, :] * self.c_y,
            u[:, :, :, 0] * self.c_z,
            u[:, :, :, -1] * self.c_z,
        )
        chunks = []
        for idx, tr in enumerate(traces):
            wu = getattr(self, f"wu_{idx}").to(dtype=u.dtype, device=u.device)
            wvt = getattr(self, f"wvt_{idx}").to(dtype=u.dtype, device=u.device)
            obs_face = torch.matmul(torch.matmul(wu, tr), wvt)
            chunks.append(obs_face.reshape(u.shape[0], -1))
        out = torch.cat(chunks, dim=1)
        return out[0] if squeeze_b else out


def cells_to_nodal_and_spline(
    u_cells_np: np.ndarray,
    scene: FourPhysicsScene,
    *,
    flux_faces: dict[str, np.ndarray] | None = None,
    alpha_lift: float = 0.0,
) -> tuple[BSpline3D, np.ndarray, dict[str, np.ndarray]]:
    """Reconstruct exact 2nd-order outer Robin nodal box and lift into a Metal BSpline3D."""
    u = np.asarray(u_cells_np, dtype=np.float64)
    if u.ndim != 3:
        raise ValueError(f"Expected 3D cell array (nx, ny, nz), got {u.shape}")
    gc = get_grid_geometry(scene, u.shape)
    nodal, faces = _reconstruct_nodal_box(
        u,
        float(scene.k),
        float(scene.beta_box),
        flux_faces,
        float(gc["dx"]),
        float(gc["dy"]),
        float(gc["dz"]),
    )
    sp = lift_spline3d(nodal, scene, alpha=float(alpha_lift))
    return sp, nodal, faces


class FastSurrogateEvaluator:
    """Fast area-weighted box objective and vertex shape gradients through a frozen 3D surrogate.

    Supports both ``Primal3DFNO`` and ``Primal3DNet`` (ResUNet) primal surrogates using GPU
    Metal LBVH Fast-SDF autograd on MPS (falling back automatically to exact CPU/MPS autograd).
    """

    def __init__(
        self,
        primal: torch.nn.Module,
        *,
        scene: FourPhysicsScene | None = None,
        device: str | torch.device = "auto",
        grid_shape: tuple[int, int, int] = DEFAULT_GRID_SHAPE,
        fast: bool = True,
    ) -> None:
        if device is None or device == "auto":
            device = next(primal.parameters()).device
        self.device = torch.device(device)
        self.scene = FourPhysicsScene() if scene is None else scene
        self.grid_shape = tuple(int(x) for x in grid_shape)
        self.primal = primal.to(self.device).eval().requires_grad_(False)
        self.box_op = BoxTraceResampleOp(self.scene, self.grid_shape).to(self.device)
        areas_np = face_cell_areas(self.scene)
        self.areas = self._tensor(areas_np)
        self.total_area = float(np.sum(areas_np))
        self.pts = np.ascontiguousarray(get_grid_geometry(self.scene, self.grid_shape)["pts"], dtype=np.float32)
        self.coords = self._tensor(normalized_coord_channels(self.scene, self.grid_shape)[None])
        self.fast = bool(fast and self.device.type == "mps" and hasattr(torch.mps, "compile_shader"))
        self.points_mps = self._tensor(self.pts) if self.fast else None

    def _tensor(self, arr: np.ndarray) -> torch.Tensor:
        return torch.as_tensor(np.array(arr, dtype=np.float32, order="C", copy=True), device=self.device)

    @torch.no_grad()
    def forward_only(
        self,
        meshes: dict[str, tuple[np.ndarray, np.ndarray]],
        u_ref: np.ndarray,
    ) -> tuple[float, float, np.ndarray]:
        """Evaluate (J_surr, mse_surr, u_box_pred) without gradient tape."""
        target = self._tensor(u_ref).reshape(-1)
        if target.shape != self.areas.shape:
            raise ValueError(f"Expected {self.areas.numel()} box observations, got {target.numel()}")
        fields = []
        for name in LETTER_NAMES:
            v, f = meshes[name]
            if self.fast:
                sdf, _ = mps_lbvh_sdf(v, f, self.points_mps)
            else:
                vt = self._tensor(v)
                backend = "metal" if self.device.type == "mps" else "cpu"
                sdf = diff_mesh_sdf_on_grid(vt, f, self.pts, backend=backend, check_metal=False)
            fields.append(sdf)
        sdf_channels = torch.stack(fields).reshape(1, 4, *self.grid_shape) * (1.0 / SDF_NORM_SCALE)
        u_pred = self.primal(torch.cat((sdf_channels, self.coords), dim=1))
        u_box = self.box_op(u_pred)[0]
        err = u_box - target
        sq = torch.sum(self.areas * err * err)
        j_val = float((0.5 * sq).item())
        mse_val = float((sq / self.total_area).item())
        return j_val, mse_val, u_box.detach().cpu().numpy().astype(np.float64)

    @torch.enable_grad()
    def evaluate(
        self,
        meshes: dict[str, tuple[np.ndarray, np.ndarray]],
        u_ref: np.ndarray,
        *,
        return_mse: bool = False,
    ):
        """Return ``(J_surr, grads_dict)`` or ``(J_surr, mse_surr, grads_dict)`` if ``return_mse``."""
        target = self._tensor(u_ref).reshape(-1)
        if target.shape != self.areas.shape:
            raise ValueError(f"Expected {self.areas.numel()} box observations, got {target.numel()}")

        fields = []
        saved = []
        for name in LETTER_NAMES:
            v, f = meshes[name]
            if self.fast:
                sdf, item = mps_lbvh_sdf(v, f, self.points_mps)
            else:
                item = self._tensor(v).requires_grad_(True)
                backend = "metal" if self.device.type == "mps" else "cpu"
                sdf = diff_mesh_sdf_on_grid(item, f, self.pts, backend=backend, check_metal=False)
            fields.append(sdf)
            saved.append(item)

        stacked = torch.stack(fields)
        if self.fast:
            stacked.requires_grad_(True)
        sdf_channels = stacked.reshape(1, 4, *self.grid_shape) * (1.0 / SDF_NORM_SCALE)
        u_pred = self.primal(torch.cat((sdf_channels, self.coords), dim=1))
        err = self.box_op(u_pred)[0] - target
        sq = torch.sum(self.areas * err * err)
        loss = 0.5 * sq

        if self.fast:
            (cotangent,) = torch.autograd.grad(loss, stacked)
            gradients = [pullback_sdf_grad(g, item) for g, item in zip(cotangent, saved)]
        else:
            gradients = torch.autograd.grad(loss, saved)

        if self.device.type == "mps":
            torch.mps.synchronize()

        result = {k: g.detach().cpu().numpy().astype(np.float64) for k, g in zip(LETTER_NAMES, gradients)}
        j_val = float(loss.detach().item())
        mse_val = float((sq.detach() / self.total_area).item())
        if not np.isfinite(j_val) or not all(np.isfinite(g).all() for g in result.values()):
            raise FloatingPointError("Non-finite neural objective or shape gradient")
        if return_mse:
            return j_val, mse_val, result
        return j_val, result
