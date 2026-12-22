"""Physics-enriched 3D ResUNet surrogates & ResUNet3DPrior inference wrapper (App. C.3)."""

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
from ..scene import FourPhysicsScene, LETTER_NAMES
from .operators import (
    DEFAULT_GRID_SHAPE,
    SDF_NORM_SCALE,
    EmptyBoxAdjointOperator,
    cells_to_nodal_and_spline,
    get_grid_geometry,
    normalized_coord_channels,
)


def _group_norm(channels: int, max_groups: int = 8) -> nn.GroupNorm:
    g = min(max_groups, channels)
    while channels % g != 0:
        g -= 1
    return nn.GroupNorm(g, channels)


class ResBlock3D(nn.Module):
    """Smooth pre-activation residual 3D convolution block with GroupNorm + SiLU."""

    def __init__(self, in_ch: int, out_ch: int, *, kernel_size: int = 3, dilation: int = 1) -> None:
        super().__init__()
        pad = dilation * (kernel_size // 2)
        self.norm1 = _group_norm(in_ch)
        self.conv1 = nn.Conv3d(in_ch, out_ch, kernel_size=kernel_size, padding=pad, dilation=dilation, bias=False)
        self.norm2 = _group_norm(out_ch)
        self.conv2 = nn.Conv3d(out_ch, out_ch, kernel_size=kernel_size, padding=pad, dilation=dilation, bias=False)
        self.skip = nn.Identity() if in_ch == out_ch else nn.Conv3d(in_ch, out_ch, kernel_size=1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        h = self.conv2(F.silu(self.norm2(h)))
        return h + self.skip(x)


class LeanResBlock3D(nn.Module):
    """Full-resolution residual block (3x3x3 spatial + 1x1x1 channel mix) for Level 0."""

    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.norm1 = _group_norm(in_ch)
        self.conv1 = nn.Conv3d(in_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.norm2 = _group_norm(out_ch)
        self.conv2 = nn.Conv3d(out_ch, out_ch, kernel_size=1, bias=False)
        self.skip = nn.Identity() if in_ch == out_ch else nn.Conv3d(in_ch, out_ch, kernel_size=1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        h = self.conv2(F.silu(self.norm2(h)))
        return h + self.skip(x)


class ResUNet3DBackbone(nn.Module):
    """4-scale 3D ResUNet on (108, 18, 36) -> (54, 9, 18) -> (27, 9, 9) -> (9, 3, 3)."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int = 1,
        widths: tuple[int, int, int, int] = (24, 48, 96, 192),
        bottleneck_blocks: int = 2,
    ) -> None:
        super().__init__()
        c0, c1, c2, c3 = (int(w) for w in widths)
        self.widths = (c0, c1, c2, c3)

        self.stem = nn.Conv3d(in_channels, c0, kernel_size=1, bias=False)
        self.enc0 = LeanResBlock3D(c0, c0)

        self.down0_proj = nn.Conv3d(c0, c1, kernel_size=1, bias=False)
        self.enc1 = ResBlock3D(c1, c1)

        self.down1_proj = nn.Conv3d(c1, c2, kernel_size=1, bias=False)
        self.enc2 = ResBlock3D(c2, c2)

        self.down2_proj = nn.Conv3d(c2, c3, kernel_size=1, bias=False)
        blocks = [ResBlock3D(c3, c3) for _ in range(int(bottleneck_blocks))]
        self.bottleneck = nn.Sequential(*blocks)

        self.up2_proj = nn.Conv3d(c3, c2, kernel_size=1, bias=False)
        self.dec2 = ResBlock3D(c2, c2)

        self.up1_proj = nn.Conv3d(c2, c1, kernel_size=1, bias=False)
        self.dec1 = ResBlock3D(c1, c1)

        self.up0_proj = nn.Conv3d(c1, c0, kernel_size=1, bias=False)
        self.dec0 = LeanResBlock3D(c0, c0)

        self.head_norm = _group_norm(c0)
        self.head = nn.Conv3d(c0, out_channels, kernel_size=1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s0 = self.enc0(self.stem(x))
        s1 = self.enc1(self.down0_proj(F.avg_pool3d(s0, kernel_size=(2, 2, 2))))
        s2 = self.enc2(self.down1_proj(F.avg_pool3d(s1, kernel_size=(2, 1, 2))))
        b = self.bottleneck(self.down2_proj(F.avg_pool3d(s2, kernel_size=(3, 3, 3))))

        u2 = F.interpolate(self.up2_proj(b), size=s2.shape[2:], mode="trilinear", align_corners=False)
        d2 = self.dec2(u2 + s2)

        u1 = F.interpolate(self.up1_proj(d2), size=s1.shape[2:], mode="trilinear", align_corners=False)
        d1 = self.dec1(u1 + s1)

        u0 = F.interpolate(self.up0_proj(d1), size=s0.shape[2:], mode="trilinear", align_corners=False)
        d0 = self.dec0(u0 + s0)

        return self.head(F.silu(self.head_norm(d0)))


class EmptyBoxGreenModule(nn.Module):
    """Exact differentiable PyTorch separable Green's operator A_0^{-1} on (108, 18, 36)."""

    def __init__(
        self,
        scene: FourPhysicsScene | None = None,
        grid_shape: tuple[int, int, int] = DEFAULT_GRID_SHAPE,
    ) -> None:
        super().__init__()
        sc = FourPhysicsScene() if scene is None else scene
        op = EmptyBoxAdjointOperator(sc, grid_shape=grid_shape)
        self.nx, self.ny, self.nz = op.nx, op.ny, op.nz
        self.vol = float(op.vol)
        self.q_I = float(sc.q_I)
        self.h_C = float(sc.h_C)
        self.u_C = float(sc.u_C)
        self.g_N = float(sc.g_N)
        self.register_buffer("q_x", torch.as_tensor(op.q_x, dtype=torch.float32))
        self.register_buffer("q_x_t", torch.as_tensor(op.q_x_t, dtype=torch.float32))
        self.register_buffer("q_y", torch.as_tensor(op.q_y, dtype=torch.float32))
        self.register_buffer("q_y_t", torch.as_tensor(op.q_y_t, dtype=torch.float32))
        self.register_buffer("q_z", torch.as_tensor(op.q_z, dtype=torch.float32))
        self.register_buffer("q_z_t", torch.as_tensor(op.q_z_t, dtype=torch.float32))
        self.register_buffer("inv_denom", torch.as_tensor(op.inv_denom, dtype=torch.float32))

    def forward(self, rhs: torch.Tensor) -> torch.Tensor:
        m, nx, ny, nz = rhs.shape
        dt, dev = rhs.dtype, rhs.device
        qx = self.q_x.to(dtype=dt, device=dev)
        qxt = self.q_x_t.to(dtype=dt, device=dev)
        qy = self.q_y.to(dtype=dt, device=dev)
        qyt = self.q_y_t.to(dtype=dt, device=dev)
        qz = self.q_z.to(dtype=dt, device=dev)
        qzt = self.q_z_t.to(dtype=dt, device=dev)
        inv_d = self.inv_denom.to(dtype=dt, device=dev)

        t1 = torch.matmul(qxt, rhs.reshape(m, nx, ny * nz)).reshape(m, nx, ny, nz)
        t2 = torch.matmul(qyt, t1)
        t3 = torch.matmul(t2, qz)
        t3 = t3 * inv_d.unsqueeze(0)
        s2 = torch.matmul(t3, qzt)
        s1 = torch.matmul(qy, s2)
        return torch.matmul(qx, s1.reshape(m, nx, ny * nz)).reshape(m, nx, ny, nz)


def _enrich_sdf_channels(sdf_norm: torch.Tensor, *, sigma: float = 36.0) -> list[torch.Tensor]:
    phi = sdf_norm * SDF_NORM_SCALE
    occ = torch.sigmoid(-phi * (1.0 / 0.014))
    bdy = torch.exp(-((phi * (1.0 / 0.024)) ** 2))
    lam_scr = math.sqrt(float(sigma))
    phi_pos = F.softplus(phi, beta=60.0)
    env = torch.exp(-lam_scr * phi_pos)
    return [sdf_norm, occ, bdy, env]


class Primal3DNet(nn.Module):
    """Physics-enriched 3D ResUNet predicting smooth primal field u_smooth on (108, 18, 36)."""

    def __init__(
        self,
        widths: tuple[int, int, int, int] = (16, 32, 64, 192),
        bottleneck_blocks: int = 3,
        sigma: float = 36.0,
    ) -> None:
        super().__init__()
        self.widths = tuple(int(w) for w in widths)
        self.bottleneck_blocks = int(bottleneck_blocks)
        self.sigma = float(sigma)
        self.green = EmptyBoxGreenModule(FourPhysicsScene(), DEFAULT_GRID_SHAPE)
        self.net = ResUNet3DBackbone(
            in_channels=22,
            out_channels=1,
            widths=self.widths,
            bottleneck_blocks=self.bottleneck_blocks,
        )

    def forward(self, x_in: torch.Tensor) -> torch.Tensor:
        if x_in.ndim != 5 or x_in.shape[1] != 7:
            raise ValueError(f"Primal3DNet expects (B, 7, nx, ny, nz), got {tuple(x_in.shape)}")
        b = x_in.shape[0]
        sdfs = x_in[:, 0:4]
        coords = x_in[:, 4:7]

        phi_I = sdfs[:, 0] * SDF_NORM_SCALE
        phi_C = sdfs[:, 1] * SDF_NORM_SCALE
        phi_L = sdfs[:, 3] * SDF_NORM_SCALE

        chi_I = torch.sigmoid(-phi_I * (1.0 / 0.005))
        w_s = 0.014
        inv_sw = 1.0 / (math.sqrt(math.pi) * w_s)
        delta_C = torch.exp(-((phi_C * (1.0 / w_s)) ** 2)) * inv_sw
        delta_L = torch.exp(-((phi_L * (1.0 / w_s)) ** 2)) * inv_sw

        vol = self.green.vol
        rhs_stack = torch.cat([
            (vol * self.green.q_I) * chi_I,
            (vol * self.green.h_C * self.green.u_C * 0.25) * delta_C,
            (vol * self.green.g_N) * delta_L,
        ], dim=0)
        pot_stack = self.green(rhs_stack)
        u_src_0 = pot_stack[0:b]
        u_rob_0 = pot_stack[b : 2 * b]
        u_neu_0 = pot_stack[2 * b : 3 * b]
        pots = torch.stack([u_src_0, u_rob_0, u_neu_0], dim=1)

        feats = torch.cat(_enrich_sdf_channels(sdfs, sigma=self.sigma) + [pots, coords], dim=1)
        return u_src_0 + self.net(feats)[:, 0]


class Adjoint3DNet(nn.Module):
    """Physics-enriched 3D ResUNet predicting residual adjoint field lam_hat = lam_0 + delta_lam."""

    def __init__(
        self,
        widths: tuple[int, int, int, int] = (24, 48, 96, 160),
        bottleneck_blocks: int = 2,
        lam0_scale: float = 0.025,
        sigma: float = 36.0,
    ) -> None:
        super().__init__()
        self.widths = tuple(int(w) for w in widths)
        self.bottleneck_blocks = int(bottleneck_blocks)
        self.sigma = float(sigma)
        self.register_buffer("lam0_scale", torch.tensor(float(lam0_scale), dtype=torch.float32))
        self.net = ResUNet3DBackbone(
            in_channels=25,
            out_channels=1,
            widths=self.widths,
            bottleneck_blocks=self.bottleneck_blocks,
        )

    def _central_grad(self, f: torch.Tensor) -> torch.Tensor:
        gx = torch.empty_like(f)
        gx[:, :, 1:-1, :, :] = 0.5 * (f[:, :, 2:, :, :] - f[:, :, :-2, :, :])
        gx[:, :, 0, :, :] = f[:, :, 1, :, :] - f[:, :, 0, :, :]
        gx[:, :, -1, :, :] = f[:, :, -1, :, :] - f[:, :, -2, :, :]

        gy = torch.empty_like(f)
        gy[:, :, :, 1:-1, :] = 0.5 * (f[:, :, :, 2:, :] - f[:, :, :, :-2, :])
        gy[:, :, :, 0, :] = f[:, :, :, 1, :] - f[:, :, :, 0, :]
        gy[:, :, :, -1, :] = f[:, :, :, -1, :] - f[:, :, :, -2, :]

        gz = torch.empty_like(f)
        gz[:, :, :, :, 1:-1] = 0.5 * (f[:, :, :, :, 2:] - f[:, :, :, :, :-2])
        gz[:, :, :, :, 0] = f[:, :, :, :, 1] - f[:, :, :, :, 0]
        gz[:, :, :, :, -1] = f[:, :, :, :, -1] - f[:, :, :, :, -2]
        return torch.cat([gx, gy, gz], dim=1)

    def forward(self, x_in: torch.Tensor) -> torch.Tensor:
        if x_in.ndim != 5 or x_in.shape[1] != 7:
            raise ValueError(f"Adjoint3DNet expects (B, 7, nx, ny, nz), got {tuple(x_in.shape)}")
        sdfs = x_in[:, 0:3]
        lam0_n = x_in[:, 3:4]
        coords = x_in[:, 4:7]

        sdf_raw, occ, bdy, env = _enrich_sdf_channels(sdfs, sigma=self.sigma)
        glam0 = self._central_grad(lam0_n)
        inter_occ = occ * lam0_n
        inter_bdy = bdy * lam0_n

        feats = torch.cat([sdf_raw, occ, bdy, env, lam0_n, glam0, inter_occ, inter_bdy, coords], dim=1)
        delta_n = self.net(feats)[:, 0]
        scale = self.lam0_scale.to(dtype=x_in.dtype, device=x_in.device)
        return scale * (lam0_n[:, 0] + delta_n)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def load_primal_resunet_checkpoint(
    path: str | Path,
    device: str | torch.device = "mps",
    *,
    verify_sha256: bool = True,
    strict_sha256: bool = False,
) -> tuple[Primal3DNet, dict]:
    p = Path(path)
    if verify_sha256:
        verify_checkpoint_sha256(p, canonical_name="primal_resunet.pt", strict=strict_sha256)
    ckpt = torch.load(p, map_location="cpu", weights_only=False)
    cfg = ckpt["model_config"]
    model = Primal3DNet(
        widths=tuple(cfg["widths"]),
        bottleneck_blocks=int(cfg["bottleneck_blocks"]),
        sigma=float(cfg.get("sigma", 36.0)),
    )
    model.load_state_dict(ckpt["state_dict"])
    model.to(device)
    model.eval()
    return model, ckpt


def load_adjoint_resunet_checkpoint(
    path: str | Path,
    device: str | torch.device = "mps",
    *,
    verify_sha256: bool = True,
    strict_sha256: bool = False,
) -> tuple[Adjoint3DNet, dict]:
    p = Path(path)
    if verify_sha256:
        verify_checkpoint_sha256(p, canonical_name="adjoint_resunet.pt", strict=strict_sha256)
    ckpt = torch.load(p, map_location="cpu", weights_only=False)
    cfg = ckpt["model_config"]
    model = Adjoint3DNet(
        widths=tuple(cfg["widths"]),
        bottleneck_blocks=int(cfg["bottleneck_blocks"]),
        lam0_scale=float(cfg["lam0_scale"]),
        sigma=float(cfg.get("sigma", 36.0)),
    )
    model.load_state_dict(ckpt["state_dict"])
    model.to(device)
    model.eval()
    return model, ckpt


class ResUNet3DPrior:
    """OOD 3D ResUNet primal + adjoint control-variate prior wrapper for DR.Walk."""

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

        self.primal_net, self.primal_meta = load_primal_resunet_checkpoint(primal_ckpt, device=self.device)
        self.adjoint_net, self.adjoint_meta = load_adjoint_resunet_checkpoint(adjoint_ckpt, device=self.device)
        self.lam0_scale = float(self.adjoint_net.lam0_scale.item())

        self.default_alpha_pri = float(default_alpha_pri)
        self.default_alpha_adj = float(default_alpha_adj)

        self.empty_op = EmptyBoxAdjointOperator(scene, grid_shape=self.grid_shape)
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
                "empty_ms": 0.0,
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
        lam0_hat, flux_hat = self.empty_op.solve(e_hat)
        flux_a = {k: v * e_rms for k, v in flux_hat.items()}
        empty_s = time.perf_counter() - t_em

        t1 = time.perf_counter()
        sdfs_t = torch.as_tensor(sdfs_obs[None, ...] * (1.0 / SDF_NORM_SCALE), dtype=torch.float32, device=self.device)
        lam0_t = torch.as_tensor(
            (lam0_hat * (1.0 / self.lam0_scale)).astype(np.float32)[None, None, ...],
            dtype=torch.float32,
            device=self.device,
        )
        x_in = torch.cat([sdfs_t, lam0_t, self._coords_t], dim=1)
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
            "empty_ms": 1000.0 * empty_s,
            "infer_ms": 1000.0 * infer_s,
            "lift_ms": 1000.0 * lift_s,
            "total_ms": 1000.0 * total_s,
        }
        return sp_lam, lam_cells, timing


OODNeuralPrior = ResUNet3DPrior
