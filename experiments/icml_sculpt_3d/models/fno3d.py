"""Standard 3D Fourier Neural Operator (FNO) Surrogates & FNO3DPrior Wrapper (App. C.3).

Pure data-driven 3D FNO with zero embedded analytic Green's operator A_0^{-1}:
  - Primal3DFNO:  (B, 7, 108, 18, 36) -> (B, 108, 18, 36) smooth primal field
  - Adjoint3DFNO: (B, 7, 108, 18, 36) -> (B, 108, 18, 36) smooth adjoint field via pure-geometric
                  BoxBoundaryEmbedOp (zero eigensolver, zero Green's function)
"""

from __future__ import annotations

import math
from pathlib import Path
import time
from typing import Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from drwalk.metal import BSpline3D, LBVH, mesh_signed_distance

from ..checkpoints.setup_checkpoints import verify_checkpoint_sha256
from ..scene import FourPhysicsScene, LETTER_NAMES, split_box_faces
from .fvm_prior import _overlap_matrix_1d
from .operators import (
    DEFAULT_GRID_SHAPE,
    SDF_NORM_SCALE,
    cells_to_nodal_and_spline,
    get_grid_geometry,
    normalized_coord_channels,
)

DEFAULT_FNO_MODES: tuple[int, int, int] = (16, 6, 10)
DEFAULT_FNO_WIDTH: int = 32
DEFAULT_FNO_LAYERS: int = 4


class BoxBoundaryEmbedOp:
    """Pure-geometric operator mapping 5,376 observation-box cells onto the 6 faces of (108, 18, 36)."""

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
        dx, dy, dz = float(gc["dx"]), float(gc["dy"]), float(gc["dz"])
        h = float(gc["h"])
        self.dx, self.dy, self.dz, self.h = dx, dy, dz, h

        k_val = float(scene.k)
        hb = float(scene.beta_box)
        self.c_x = 1.0 / (1.0 + (0.5 * dx * hb) / k_val)
        self.c_y = 1.0 / (1.0 + (0.5 * dy * hb) / k_val)
        self.c_z = 1.0 / (1.0 + (0.5 * dz * hb) / k_val)

        self.w_x = h * (self.c_x / dx)
        self.w_y = h * (self.c_y / dy)
        self.w_z = h * (self.c_z / dz)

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

    def embed(
        self,
        e_box: np.ndarray | Sequence[np.ndarray],
    ) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        if isinstance(e_box, (list, tuple)):
            eb_faces = [np.asarray(f, dtype=np.float64) for f in e_box]
        else:
            eb_faces = split_box_faces(np.asarray(e_box, dtype=np.float64).ravel(), self.scene)

        flux_a: dict[str, np.ndarray] = {}
        for (fname, wu, wv_t), f_arr in zip(self._obs_to_fvm, eb_faces):
            flux_a[fname] = wu @ f_arr @ wv_t

        shell = np.zeros(self.grid_shape, dtype=np.float64)
        shell[0, :, :] += self.w_x * flux_a["x-"]
        shell[-1, :, :] += self.w_x * flux_a["x+"]
        shell[:, 0, :] += self.w_y * flux_a["y-"]
        shell[:, -1, :] += self.w_y * flux_a["y+"]
        shell[:, :, 0] += self.w_z * flux_a["z-"]
        shell[:, :, -1] += self.w_z * flux_a["z+"]
        return shell, flux_a

    def embed_batch(self, e_box_batch: np.ndarray) -> np.ndarray:
        eb = np.asarray(e_box_batch, dtype=np.float64)
        if eb.ndim != 2 or eb.shape[1] != self.scene.total_box_cells:
            raise ValueError(f"Expected shape (B, {self.scene.total_box_cells}), got {eb.shape}")
        b = eb.shape[0]
        shell = np.zeros((b, self.nx, self.ny, self.nz), dtype=np.float64)
        offs = self.scene.face_offsets
        for f_idx, ((fname, wu, wv_t), (ru, rv)) in enumerate(zip(self._obs_to_fvm, self.scene.face_res)):
            o = offs[f_idx]
            f_arr = eb[:, o : o + ru * rv].reshape(b, ru, rv)
            fl = np.matmul(np.matmul(wu, f_arr), wv_t)
            if fname == "x-":
                shell[:, 0, :, :] += self.w_x * fl
            elif fname == "x+":
                shell[:, -1, :, :] += self.w_x * fl
            elif fname == "y-":
                shell[:, :, 0, :] += self.w_y * fl
            elif fname == "y+":
                shell[:, :, -1, :] += self.w_y * fl
            elif fname == "z-":
                shell[:, :, :, 0] += self.w_z * fl
            elif fname == "z+":
                shell[:, :, :, -1] += self.w_z * fl
        return shell.astype(np.float32)


def _build_fused_cl_dft_matrices_np(
    nx: int,
    ny: int,
    nz: int,
    mx: int,
    my: int,
    mz: int,
) -> dict[str, np.ndarray]:
    if 2 * mx > nx or 2 * my > ny or mz > (nz // 2 + 1):
        raise ValueError(
            f"Modes {(mx, my, mz)} exceed valid non-overlapping rfftn bounds for grid {(nx, ny, nz)}"
        )

    mx2, my2 = 2 * mx, 2 * my

    kx = np.concatenate([np.arange(mx, dtype=np.float64), np.arange(nx - mx, nx, dtype=np.float64)])
    ix = np.arange(nx, dtype=np.float64)
    ang_x = (-2.0 * math.pi / nx) * np.outer(kx, ix)
    inv_sx = 1.0 / math.sqrt(float(nx))
    fx_re = np.cos(ang_x) * inv_sx
    fx_im = np.sin(ang_x) * inv_sx

    ky = np.concatenate([np.arange(my, dtype=np.float64), np.arange(ny - my, ny, dtype=np.float64)])
    iy = np.arange(ny, dtype=np.float64)
    ang_y = (-2.0 * math.pi / ny) * np.outer(ky, iy)
    inv_sy = 1.0 / math.sqrt(float(ny))
    fy_re = np.cos(ang_y) * inv_sy
    fy_im = np.sin(ang_y) * inv_sy

    kz = np.arange(mz, dtype=np.float64)
    iz = np.arange(nz, dtype=np.float64)
    ang_z = (-2.0 * math.pi / nz) * np.outer(kz, iz)
    inv_sz = 1.0 / math.sqrt(float(nz))
    fz_re = np.cos(ang_z) * inv_sz
    fz_im = np.sin(ang_z) * inv_sz

    w_z = np.full(mz, 2.0, dtype=np.float64)
    w_z[0] = 1.0
    if (nz % 2 == 0) and (mz > nz // 2):
        w_z[nz // 2] = 1.0
    fz_inv_re = w_z[None, :] * fz_re.T
    fz_inv_im = -(w_z[None, :] * fz_im.T)

    fx_fwd = np.empty((mx2, 2, nx), dtype=np.float64)
    fx_fwd[:, 0, :] = fx_re
    fx_fwd[:, 1, :] = fx_im
    fx_fwd = fx_fwd.reshape(2 * mx2, nx)

    fy_fwd = np.empty((my2, 2, 2, ny), dtype=np.float64)
    fy_fwd[:, 0, 0, :] = fy_re
    fy_fwd[:, 0, 1, :] = -fy_im
    fy_fwd[:, 1, 0, :] = fy_im
    fy_fwd[:, 1, 1, :] = fy_re
    fy_fwd = fy_fwd.reshape(2 * my2, 2 * ny)

    fz_fwd = np.empty((mz, 2, 2, nz), dtype=np.float64)
    fz_fwd[:, 0, 0, :] = fz_re
    fz_fwd[:, 0, 1, :] = -fz_im
    fz_fwd[:, 1, 0, :] = fz_im
    fz_fwd[:, 1, 1, :] = fz_re
    fz_fwd = fz_fwd.reshape(2 * mz, 2 * nz)

    fy_inv = np.empty((2, ny, 2, my2), dtype=np.float64)
    fy_inv[0, :, 0, :] = fy_re.T
    fy_inv[0, :, 1, :] = fy_im.T
    fy_inv[1, :, 0, :] = -fy_im.T
    fy_inv[1, :, 1, :] = fy_re.T
    fy_inv = fy_inv.reshape(2 * ny, 2 * my2)

    fx_inv = np.empty((2, nx, mx2, 2), dtype=np.float64)
    fx_inv[0, :, :, 0] = fx_re.T
    fx_inv[0, :, :, 1] = fx_im.T
    fx_inv[1, :, :, 0] = -fx_im.T
    fx_inv[1, :, :, 1] = fx_re.T
    fx_inv = fx_inv.reshape(2 * nx, 2 * mx2)

    return {
        "fx_fwd": np.ascontiguousarray(fx_fwd),
        "fy_fwd": np.ascontiguousarray(fy_fwd),
        "fz_fwd": np.ascontiguousarray(fz_fwd),
        "fy_inv": np.ascontiguousarray(fy_inv),
        "fx_inv": np.ascontiguousarray(fx_inv),
        "fz_inv_re": np.ascontiguousarray(fz_inv_re),
        "fz_inv_im": np.ascontiguousarray(fz_inv_im),
    }


_DFT_BASIS_CACHE: dict[tuple[int, int, int, int, int, int, str, torch.dtype], dict[str, torch.Tensor]] = {}


def _get_dft_basis(
    nx: int,
    ny: int,
    nz: int,
    mx: int,
    my: int,
    mz: int,
    device: torch.device,
    dtype: torch.dtype,
) -> dict[str, torch.Tensor]:
    key = (nx, ny, nz, mx, my, mz, str(device), dtype)
    cached = _DFT_BASIS_CACHE.get(key)
    if cached is not None:
        return cached
    mats_np = _build_fused_cl_dft_matrices_np(nx, ny, nz, mx, my, mz)
    mats_t = {k: torch.as_tensor(v, dtype=dtype, device=device) for k, v in mats_np.items()}
    _DFT_BASIS_CACHE[key] = mats_t
    return mats_t


class SpectralConv3d(nn.Module):
    """Standard 3D Fourier Integral Operator layer across the 4 retained 3D Fourier octants."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        modes: tuple[int, int, int] = DEFAULT_FNO_MODES,
        *,
        spectral_impl: str = "dft_matmul",
    ) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.modes = (int(modes[0]), int(modes[1]), int(modes[2]))
        if spectral_impl not in ("dft_matmul", "rfftn"):
            raise ValueError(f"Unknown spectral_impl={spectral_impl!r}; expected 'dft_matmul' or 'rfftn'")
        self.spectral_impl = spectral_impl

        mx, my, mz = self.modes
        n_modes = (2 * mx) * (2 * my) * mz
        scale = 1.0 / math.sqrt(2.0 * float(self.in_channels) * float(self.out_channels))
        self.weight_re = nn.Parameter(torch.randn(n_modes, self.in_channels, self.out_channels) * scale)
        self.weight_im = nn.Parameter(torch.randn(n_modes, self.in_channels, self.out_channels) * scale)

    def forward_rfftn(self, x: torch.Tensor) -> torch.Tensor:
        b, c_in, nx, ny, nz = x.shape
        mx, my, mz = self.modes
        mx2, my2 = 2 * mx, 2 * my

        x_ft = torch.fft.rfftn(x, dim=(-3, -2, -1), norm="ortho")
        top_x = torch.cat([x_ft[:, :, :mx, :my, :mz], x_ft[:, :, :mx, -my:, :mz]], dim=3)
        bot_x = torch.cat([x_ft[:, :, -mx:, :my, :mz], x_ft[:, :, -mx:, -my:, :mz]], dim=3)
        sub_ft = torch.cat([top_x, bot_x], dim=2)

        f_re = sub_ft.real.reshape(b, c_in, -1).permute(2, 0, 1).contiguous()
        f_im = sub_ft.imag.reshape(b, c_in, -1).permute(2, 0, 1).contiguous()
        w_re = self.weight_re.to(dtype=x.dtype)
        w_im = self.weight_im.to(dtype=x.dtype)

        o_re = torch.bmm(f_re, w_re) - torch.bmm(f_im, w_im)
        o_im = torch.bmm(f_re, w_im) + torch.bmm(f_im, w_re)

        out_sub = torch.complex(o_re, o_im).permute(1, 2, 0).reshape(b, self.out_channels, mx2, my2, mz)
        out_ft = torch.zeros(
            (b, self.out_channels, nx, ny, nz // 2 + 1),
            dtype=x_ft.dtype,
            device=x.device,
        )
        out_ft[:, :, :mx, :my, :mz] = out_sub[:, :, :mx, :my, :]
        out_ft[:, :, -mx:, :my, :mz] = out_sub[:, :, mx:, :my, :]
        out_ft[:, :, :mx, -my:, :mz] = out_sub[:, :, :mx, my:, :]
        out_ft[:, :, -mx:, -my:, :mz] = out_sub[:, :, mx:, my:, :]
        return torch.fft.irfftn(out_ft, s=(nx, ny, nz), dim=(-3, -2, -1), norm="ortho")

    def forward_dft_matmul_cl(self, x_cl: torch.Tensor) -> torch.Tensor:
        b, nx, ny, nz, c_in = x_cl.shape
        mx, my, mz = self.modes
        mx2, my2 = 2 * mx, 2 * my
        m_tot = mx2 * my2 * mz
        c_out = self.out_channels

        basis = _get_dft_basis(nx, ny, nz, mx, my, mz, x_cl.device, x_cl.dtype)

        hx = torch.matmul(basis["fx_fwd"], x_cl.reshape(b, nx, ny * nz * c_in))
        hxy = torch.matmul(basis["fy_fwd"], hx.reshape(b * mx2, 2 * ny, nz * c_in))
        f = torch.matmul(basis["fz_fwd"], hxy.reshape(b * mx2 * my2, 2 * nz, c_in))

        f4 = f.reshape(b, m_tot, 2, c_in)
        if b == 1:
            fr = f4[0, :, 0:1, :]
            fi = f4[0, :, 1:2, :]
        else:
            f_tr = f4.transpose(0, 1)
            fr = f_tr[:, :, 0, :].contiguous()
            fi = f_tr[:, :, 1, :].contiguous()

        w_re = self.weight_re.to(dtype=x_cl.dtype)
        w_im = self.weight_im.to(dtype=x_cl.dtype)
        ore = torch.bmm(fr, w_re) - torch.bmm(fi, w_im)
        oim = torch.bmm(fr, w_im) + torch.bmm(fi, w_re)

        if b == 1:
            o_y = torch.cat([ore.reshape(mx2, my2, mz * c_out), oim.reshape(mx2, my2, mz * c_out)], dim=1)
        else:
            ore_y = ore.transpose(0, 1).reshape(b * mx2, my2, mz * c_out)
            oim_y = oim.transpose(0, 1).reshape(b * mx2, my2, mz * c_out)
            o_y = torch.cat([ore_y, oim_y], dim=1)

        iy = torch.matmul(basis["fy_inv"], o_y)
        ix = torch.matmul(basis["fx_inv"], iy.reshape(b, 2 * mx2, ny * mz * c_out))

        ix5 = ix.reshape(b, 2, nx * ny, mz, c_out)
        ix_re = ix5[:, 0].reshape(b * nx * ny, mz, c_out)
        ix_im = ix5[:, 1].reshape(b * nx * ny, mz, c_out)
        out = torch.matmul(basis["fz_inv_re"], ix_re) - torch.matmul(basis["fz_inv_im"], ix_im)
        return out.reshape(b, nx, ny, nz, c_out)

    def forward_dft_matmul(self, x: torch.Tensor) -> torch.Tensor:
        x_cl = x.permute(0, 2, 3, 4, 1).contiguous()
        y_cl = self.forward_dft_matmul_cl(x_cl)
        return y_cl.permute(0, 4, 1, 2, 3).contiguous()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.spectral_impl == "dft_matmul":
            return self.forward_dft_matmul(x)
        return self.forward_rfftn(x)


class FNO3DBackbone(nn.Module):
    """Standard 4-layer 3D FNO backbone (Li et al., 2021)."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int = 1,
        width: int = DEFAULT_FNO_WIDTH,
        modes: tuple[int, int, int] = DEFAULT_FNO_MODES,
        n_layers: int = DEFAULT_FNO_LAYERS,
        proj_width: int = 128,
        spectral_impl: str = "dft_matmul",
        lift_act: bool = True,
    ) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.width = int(width)
        self.modes = (int(modes[0]), int(modes[1]), int(modes[2]))
        self.n_layers = int(n_layers)
        self.proj_width = int(proj_width)
        self.spectral_impl = str(spectral_impl)
        self.lift_act = bool(lift_act)

        self.lift = nn.Linear(self.in_channels, self.width)
        self.spectral_convs = nn.ModuleList(
            [
                SpectralConv3d(self.width, self.width, modes=self.modes, spectral_impl=self.spectral_impl)
                for _ in range(self.n_layers)
            ]
        )
        self.pointwise_skips = nn.ModuleList(
            [nn.Linear(self.width, self.width) for _ in range(self.n_layers)]
        )
        self.proj1 = nn.Linear(self.width, self.proj_width)
        self.proj2 = nn.Linear(self.proj_width, self.out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.lift(x.permute(0, 2, 3, 4, 1))
        if self.lift_act:
            h = F.gelu(h)
        if self.spectral_impl == "dft_matmul":
            for i in range(self.n_layers):
                h = self.spectral_convs[i].forward_dft_matmul_cl(h) + self.pointwise_skips[i](h)
                if i < self.n_layers - 1:
                    h = F.gelu(h)
        else:
            for i in range(self.n_layers):
                h_cf = h.permute(0, 4, 1, 2, 3).contiguous()
                s_cl = self.spectral_convs[i].forward_rfftn(h_cf).permute(0, 2, 3, 4, 1)
                h = s_cl + self.pointwise_skips[i](h)
                if i < self.n_layers - 1:
                    h = F.gelu(h)
        out_cl = self.proj2(F.gelu(self.proj1(h)))
        return out_cl.permute(0, 4, 1, 2, 3).contiguous()


class Primal3DFNO(nn.Module):
    """Standard 3D FNO predicting smooth primal field u_smooth directly."""

    def __init__(
        self,
        width: int = DEFAULT_FNO_WIDTH,
        modes: tuple[int, int, int] = DEFAULT_FNO_MODES,
        n_layers: int = DEFAULT_FNO_LAYERS,
        proj_width: int = 128,
        spectral_impl: str = "dft_matmul",
        lift_act: bool = True,
    ) -> None:
        super().__init__()
        self.width = int(width)
        self.modes = (int(modes[0]), int(modes[1]), int(modes[2]))
        self.n_layers = int(n_layers)
        self.proj_width = int(proj_width)
        self.spectral_impl = str(spectral_impl)
        self.lift_act = bool(lift_act)
        self.net = FNO3DBackbone(
            in_channels=7,
            out_channels=1,
            width=self.width,
            modes=self.modes,
            n_layers=self.n_layers,
            proj_width=self.proj_width,
            spectral_impl=self.spectral_impl,
            lift_act=self.lift_act,
        )

    def forward(self, x_in: torch.Tensor) -> torch.Tensor:
        if x_in.ndim != 5 or x_in.shape[1] != 7:
            raise ValueError(f"Primal3DFNO expects (B, 7, nx, ny, nz), got {tuple(x_in.shape)}")
        return self.net(x_in)[:, 0]


class Adjoint3DFNO(nn.Module):
    """Standard 3D FNO predicting normalized smooth adjoint field lam_hat."""

    def __init__(
        self,
        width: int = DEFAULT_FNO_WIDTH,
        modes: tuple[int, int, int] = DEFAULT_FNO_MODES,
        n_layers: int = DEFAULT_FNO_LAYERS,
        proj_width: int = 128,
        lam_scale: float = 0.024,
        spectral_impl: str = "dft_matmul",
        lift_act: bool = True,
    ) -> None:
        super().__init__()
        self.width = int(width)
        self.modes = (int(modes[0]), int(modes[1]), int(modes[2]))
        self.n_layers = int(n_layers)
        self.proj_width = int(proj_width)
        self.spectral_impl = str(spectral_impl)
        self.lift_act = bool(lift_act)
        self.register_buffer("lam_scale", torch.tensor(float(lam_scale), dtype=torch.float32))
        self.net = FNO3DBackbone(
            in_channels=7,
            out_channels=1,
            width=self.width,
            modes=self.modes,
            n_layers=self.n_layers,
            proj_width=self.proj_width,
            spectral_impl=self.spectral_impl,
            lift_act=self.lift_act,
        )

    def forward(self, x_in: torch.Tensor) -> torch.Tensor:
        if x_in.ndim != 5 or x_in.shape[1] != 7:
            raise ValueError(f"Adjoint3DFNO expects (B, 7, nx, ny, nz), got {tuple(x_in.shape)}")
        scale = self.lam_scale.to(dtype=x_in.dtype, device=x_in.device)
        return scale * self.net(x_in)[:, 0]


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def load_primal_fno_checkpoint(
    path: str | Path,
    device: str | torch.device = "mps",
    *,
    verify_sha256: bool = True,
    strict_sha256: bool = False,
) -> tuple[Primal3DFNO, dict]:
    p = Path(path)
    if verify_sha256:
        verify_checkpoint_sha256(p, canonical_name="primal_fno.pt", strict=strict_sha256)
    ckpt = torch.load(p, map_location="cpu", weights_only=False)
    cfg = ckpt["model_config"]
    model = Primal3DFNO(
        width=int(cfg["width"]),
        modes=tuple(int(m) for m in cfg["modes"]),
        n_layers=int(cfg["n_layers"]),
        proj_width=int(cfg.get("proj_width", 128)),
        spectral_impl=str(cfg.get("spectral_impl", "dft_matmul")),
        lift_act=bool(cfg.get("lift_act", False)),
    )
    model.load_state_dict(ckpt["state_dict"])
    model.to(device)
    model.eval()
    return model, ckpt


def load_adjoint_fno_checkpoint(
    path: str | Path,
    device: str | torch.device = "mps",
    *,
    verify_sha256: bool = True,
    strict_sha256: bool = False,
) -> tuple[Adjoint3DFNO, dict]:
    p = Path(path)
    if verify_sha256:
        verify_checkpoint_sha256(p, canonical_name="adjoint_fno.pt", strict=strict_sha256)
    ckpt = torch.load(p, map_location="cpu", weights_only=False)
    cfg = ckpt["model_config"]
    model = Adjoint3DFNO(
        width=int(cfg["width"]),
        modes=tuple(int(m) for m in cfg["modes"]),
        n_layers=int(cfg["n_layers"]),
        proj_width=int(cfg.get("proj_width", 128)),
        lam_scale=float(cfg["lam_scale"]),
        spectral_impl=str(cfg.get("spectral_impl", "dft_matmul")),
        lift_act=bool(cfg.get("lift_act", False)),
    )
    model.load_state_dict(ckpt["state_dict"])
    model.to(device)
    model.eval()
    return model, ckpt


class FNO3DPrior:
    """Convex-OOD 3D FNO primal + adjoint control-variate prior wrapper for DR.Walk."""

    def __init__(
        self,
        scene: FourPhysicsScene,
        primal_ckpt: str | Path,
        adjoint_ckpt: str | Path,
        *,
        device: str | torch.device | None = None,
        grid_shape: tuple[int, int, int] = DEFAULT_GRID_SHAPE,
        default_alpha_pri: float = 0.0,
        default_alpha_adj: float = 0.0,
    ) -> None:
        self.scene = scene
        self.grid_shape = tuple(int(v) for v in grid_shape)
        if device is None:
            device = "mps" if torch.backends.mps.is_available() else "cpu"
        self.device = torch.device(device)

        self.primal_net, self.primal_meta = load_primal_fno_checkpoint(primal_ckpt, device=self.device)
        self.adjoint_net, self.adjoint_meta = load_adjoint_fno_checkpoint(adjoint_ckpt, device=self.device)
        self.lam_scale = float(self.adjoint_net.lam_scale.item())

        self.default_alpha_pri = float(default_alpha_pri)
        self.default_alpha_adj = float(default_alpha_adj)

        self.embed_op = BoxBoundaryEmbedOp(scene, grid_shape=self.grid_shape)
        self.gc = get_grid_geometry(scene, self.grid_shape)
        self._pts_grid = self.gc["pts"]
        coords_np = normalized_coord_channels(scene, self.grid_shape)
        self._coords_t = torch.as_tensor(coords_np[None, ...], dtype=torch.float32, device=self.device)

    def _sync(self) -> None:
        if self.device.type == "mps":
            torch.mps.synchronize()

    def compute_sdfs(
        self,
        lvs: dict[str, LBVH],
        *,
        backend: str = "metal",
        keys: Sequence[str] = LETTER_NAMES,
    ) -> np.ndarray:
        nx, ny, nz = self.grid_shape
        out = np.empty((len(keys), nx, ny, nz), dtype=np.float32)
        for i, key in enumerate(keys):
            out[i] = mesh_signed_distance(lvs[key], self._pts_grid, backend=backend).reshape(nx, ny, nz)
        return out

    def warmup(self) -> None:
        nx, ny, nz = self.grid_shape
        dummy = torch.zeros((1, 7, nx, ny, nz), dtype=torch.float32, device=self.device)
        with torch.no_grad():
            _ = self.primal_net(dummy)
            _ = self.adjoint_net(dummy)
        self._sync()

    def predict_primal_spline(
        self,
        scene: FourPhysicsScene,
        lvs: dict[str, LBVH],
        *,
        alpha_pri: float | None = None,
        cached_sdfs: np.ndarray | None = None,
        backend: str = "metal",
    ) -> tuple[BSpline3D, np.ndarray, dict[str, object]]:
        t_all = time.perf_counter()
        eff_alpha = self.default_alpha_pri if alpha_pri is None else float(alpha_pri)

        t0 = time.perf_counter()
        if cached_sdfs is None:
            sdfs = self.compute_sdfs(lvs, backend=backend, keys=LETTER_NAMES)
        else:
            sdfs = np.asarray(cached_sdfs, dtype=np.float32)
        sdf_s = time.perf_counter() - t0

        t1 = time.perf_counter()
        sdfs_t = torch.as_tensor(sdfs[None, ...] * (1.0 / SDF_NORM_SCALE), dtype=torch.float32, device=self.device)
        x_in = torch.cat([sdfs_t, self._coords_t], dim=1)
        with torch.no_grad():
            u_t = self.primal_net(x_in)[0]
        self._sync()
        u_cells = u_t.detach().cpu().numpy().astype(np.float64)
        infer_s = time.perf_counter() - t1

        t2 = time.perf_counter()
        sp_u, _nodal, _faces = cells_to_nodal_and_spline(
            u_cells, scene, flux_faces=None, alpha_lift=eff_alpha
        )
        lift_s = time.perf_counter() - t2
        total_s = time.perf_counter() - t_all

        timing: dict[str, object] = {
            "sdf_ms": 1000.0 * sdf_s,
            "embed_ms": 0.0,
            "infer_ms": 1000.0 * infer_s,
            "lift_ms": 1000.0 * lift_s,
            "total_ms": 1000.0 * total_s,
            "cached_sdfs": sdfs,
        }
        return sp_u, u_cells, timing

    def predict_adjoint_spline(
        self,
        scene: FourPhysicsScene,
        lvs: dict[str, LBVH],
        e_box: np.ndarray,
        *,
        alpha_adj: float | None = None,
        cached_sdfs: np.ndarray | None = None,
        backend: str = "metal",
    ) -> tuple[BSpline3D, np.ndarray, dict[str, float]]:
        t_all = time.perf_counter()
        eff_alpha = self.default_alpha_adj if alpha_adj is None else float(alpha_adj)
        eb = np.asarray(e_box, dtype=np.float64).ravel()
        e_rms = math.sqrt(float(np.mean(eb * eb)))

        if e_rms < 1e-30:
            zeros = np.zeros(self.grid_shape, dtype=np.float64)
            sp_z, _, _ = cells_to_nodal_and_spline(zeros, scene, flux_faces=None, alpha_lift=0.0)
            return sp_z, zeros, {
                "sdf_ms": 0.0,
                "embed_ms": 0.0,
                "infer_ms": 0.0,
                "lift_ms": 0.0,
                "total_ms": 1000.0 * (time.perf_counter() - t_all),
            }

        t0 = time.perf_counter()
        if cached_sdfs is not None:
            sdfs_obs = np.asarray(cached_sdfs, dtype=np.float32)[1:4]
        else:
            sdfs_obs = self.compute_sdfs(lvs, backend=backend, keys=LETTER_NAMES[1:4])
        sdf_s = time.perf_counter() - t0

        t_em = time.perf_counter()
        e_hat = eb / e_rms
        e_shell_hat, flux_hat = self.embed_op.embed(e_hat)
        flux_a = {k: v * e_rms for k, v in flux_hat.items()}
        embed_s = time.perf_counter() - t_em

        t1 = time.perf_counter()
        sdfs_t = torch.as_tensor(sdfs_obs[None, ...] * (1.0 / SDF_NORM_SCALE), dtype=torch.float32, device=self.device)
        shell_t = torch.as_tensor(
            e_shell_hat.astype(np.float32)[None, None, ...],
            dtype=torch.float32,
            device=self.device,
        )
        x_in = torch.cat([sdfs_t, shell_t, self._coords_t], dim=1)
        with torch.no_grad():
            lam_hat_t = self.adjoint_net(x_in)[0]
        self._sync()
        lam_cells = (lam_hat_t.detach().cpu().numpy().astype(np.float64)) * e_rms
        infer_s = time.perf_counter() - t1

        t2 = time.perf_counter()
        sp_lam, _nodal, _faces = cells_to_nodal_and_spline(
            lam_cells, scene, flux_faces=flux_a, alpha_lift=eff_alpha
        )
        lift_s = time.perf_counter() - t2
        total_s = time.perf_counter() - t_all

        timing = {
            "sdf_ms": 1000.0 * sdf_s,
            "embed_ms": 1000.0 * embed_s,
            "infer_ms": 1000.0 * infer_s,
            "lift_ms": 1000.0 * lift_s,
            "total_ms": 1000.0 * total_s,
        }
        return sp_lam, lam_cells, timing
