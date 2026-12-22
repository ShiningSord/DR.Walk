"""Differentiable 3D U-Net primal and adjoint operators for Fig. 8c Mode-B p-scaling."""

from __future__ import annotations

from math import sqrt
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .. import CHECKPOINTS_DIR
from ..checkpoints.setup_checkpoints import resolve_checkpoint, verify_checkpoint_sha256
from .diff_sdf import diff_sdf
from .physics import G, M, config, grid_points


def _coordinates(size):
    return torch.from_numpy(grid_points(size).reshape(size, size, size, 3).transpose(3, 0, 1, 2).copy())


def boundary_faces(volume):
    """Read the inclusive boundary in face and tangent-axis order."""
    value = volume[:, 0]
    return torch.stack((
        value[:, :, :, 0].transpose(-1, -2), value[:, :, :, -1].transpose(-1, -2),
        value[:, :, 0, :].transpose(-1, -2), value[:, :, -1, :].transpose(-1, -2),
        value[:, 0, :, :].transpose(-1, -2), value[:, -1, :, :].transpose(-1, -2),
    ), dim=1)


def _integrated_linear_basis(size, resolution):
    """Exact cell averages of the one-dimensional nodal linear basis."""
    scale = size - 1
    weights = np.zeros((resolution, size), dtype=np.float64)
    for cell in range(resolution):
        start, end = np.array([cell, cell + 1]) * scale / resolution
        for segment in range(size - 1):
            lo, hi = max(start, segment), min(end, segment + 1)
            if hi > lo:
                right = (hi - lo) * ((lo + hi) / 2 - segment)
                weights[cell, segment:segment + 2] += ((hi - lo) - right, right)
    return torch.from_numpy((weights * resolution / scale).astype(np.float32))


class BoxSampler(nn.Module):
    """Exact cell averages of the bilinear restriction of the output volume."""

    def __init__(self, size=G, resolution=M):
        super().__init__()
        self.register_buffer("weight", _integrated_linear_basis(size, resolution))

    def forward(self, volume):
        faces = boundary_faces(volume)
        return self.weight @ faces @ self.weight.T


def interpolation_stencil(points, size=G):
    """Sparse differentiable trilinear weights for points in xyz order."""
    coordinates = ((points + 0.5) * (size - 1)).clamp(0, size - 1)
    lower = coordinates.floor().to(torch.int32).clamp(max=size - 2)
    t = coordinates - lower
    offsets = torch.tensor(
        [[a, b, c] for c in range(2) for b in range(2) for a in range(2)],
        device=points.device, dtype=torch.int32,
    )
    indices = lower[..., None, :] + offsets
    indices = indices[..., 0] + size * (indices[..., 1] + size * indices[..., 2])
    weights = torch.where(offsets > 0, t[..., None, :], 1 - t[..., None, :]).prod(dim=-1)
    return indices, weights


def interpolate(volume, stencil):
    ids, weights = stencil
    values = torch.gather(volume.flatten(1), 1, ids.flatten(1).long())
    return (values.reshape_as(weights) * weights).sum(dim=-1)


class RobinShell(nn.Module):
    """Harmonic extension of cell Robin data into the empty cube via separable eigen-inversion."""

    def __init__(self, k, sigma, h, size=G, resolution=M):
        super().__init__()
        dx = 1 / (size - 1)
        length = np.full(size, dx)
        length[[0, -1]] *= 0.5
        diag = np.full(size, 2 / dx)
        diag[[0, -1]] = 1 / dx + h / k
        stiffness = np.diag(diag) + np.diag(np.full(size - 1, -1 / dx), 1) + np.diag(np.full(size - 1, -1 / dx), -1)
        inv_mass = 1 / np.sqrt(length)
        eig, q = np.linalg.eigh(stiffness * inv_mass[:, None] * inv_mass[None, :])
        green = 1 / (eig[None, None, :] + eig[None, :, None] + eig[:, None, None] + sigma / k)
        mass = np.sqrt(length[None, None, :] * length[None, :, None] * length[:, None, None])
        basis = np.eye(resolution)
        nodes = np.linspace(-0.5, 0.5, size)
        cells = (np.arange(resolution) + 0.5) / resolution - 0.5
        face_weight = np.stack([np.interp(nodes, cells, target) for target in basis], axis=-1)
        for name, value in [
            ("basis", q), ("green", green), ("mass", mass), ("inverse_mass", 1 / mass),
            ("face_weight", face_weight),
        ]:
            self.register_buffer(name, torch.from_numpy(value.astype(np.float32)))
        self.flux_weight = 2 / (dx * k)
        self.size = size

    def _transform(self, field, matrix):
        for axis in (-1, -2, -3):
            field = (field.movedim(axis, -1) @ matrix).movedim(-1, axis)
        return field

    def forward(self, flux):
        faces = self.face_weight @ flux @ self.face_weight.T
        components = []
        for axis in range(3):
            minus, plus = faces[:, 2 * axis:2 * axis + 2].transpose(-1, -2).unbind(dim=1)
            pair = F.pad(minus.unsqueeze(-1), (0, self.size - 1)) + F.pad(plus.unsqueeze(-1), (self.size - 1, 0))
            components.append(pair.movedim(-1, -1 - axis))
        source = sum(components) * self.flux_weight * self.mass
        field = self._transform(source, self.basis) * self.green
        return (self._transform(field, self.basis.T) * self.inverse_mass).unsqueeze(1)


def _smooth_sdf(distance):
    sigma = 0.62
    basis = [np.exp(-0.5 / sigma**2), 1.0, np.exp(-0.5 / sigma**2)]
    result = distance
    for axis in (-1, -2, -3):
        transposed = result.movedim(axis, -1)
        before = torch.cat((transposed[..., :1], transposed[..., :-1]), dim=-1)
        after = torch.cat((transposed[..., 1:], transposed[..., -1:]), dim=-1)
        result = ((transposed + basis[0] * (before + after)) / sum(basis)).movedim(-1, axis)
    return 0.25 * distance + 0.75 * result


def _extend_distance(distance):
    return torch.where(distance < 0, 0.14 * torch.tanh(distance / 0.14), distance)


def radial_prior(distance, screening):
    return torch.exp(-screening * distance - torch.asinh(distance / 0.20))


def _up(value, size):
    return F.interpolate(value, size=size, mode="trilinear", align_corners=True)


class Block(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.first = nn.Conv3d(width, width, 3, padding=1)
        self.second = nn.Conv3d(width, width, 3, padding=1)

    def forward(self, value):
        return value + 0.5 * self.second(F.silu(self.first(F.silu(value))))


class UNet(nn.Module):
    def __init__(self, input_channels, output_channels, widths=(8, 20, 44, 96), bottom_blocks=3):
        super().__init__()
        self.stem = nn.Conv3d(input_channels, widths[0], 3, padding=1)
        self.encoders = nn.ModuleList(Block(width) for width in widths[:-1])
        self.down = nn.ModuleList(nn.Conv3d(left, right, 2, stride=2) for left, right in zip(widths, widths[1:]))
        self.bottom = nn.Sequential(*(Block(widths[-1]) for _ in range(bottom_blocks)))
        self.reduce = nn.ModuleList(nn.Conv3d(right, left, 1) for left, right in zip(widths, widths[1:]))
        self.decoders = nn.ModuleList(Block(width) for width in widths[:-1])
        self.output = nn.Conv3d(widths[0], output_channels, 1)
        nn.init.normal_(self.output.weight, std=0.015)
        nn.init.zeros_(self.output.bias)

    def forward(self, value):
        value = self.stem(value)
        skips = []
        for block, down in zip(self.encoders, self.down):
            value = block(value)
            skips.append(value)
            value = down(value)
        value = self.bottom(F.silu(value))
        for i in reversed(range(len(skips))):
            skip = skips[i]
            value = self.decoders[i](_up(self.reduce[i](F.silu(value)), skip.shape[-3:]) + skip)
        return self.output(F.silu(value))


class FluxUNet(nn.Module):
    """Operator strictly linear in the boundary flux with geometry-conditioned gates."""

    def __init__(self, widths=(8, 16, 32, 72)):
        super().__init__()
        self.geometry = nn.Conv3d(4, widths[0], 3, padding=1)
        self.flux = nn.Conv3d(1, widths[0], 3, padding=1, bias=False)
        self.geom_down = nn.ModuleList(nn.Conv3d(a, b, 2, stride=2) for a, b in zip(widths, widths[1:]))
        self.flux_down = nn.ModuleList(nn.Conv3d(a, b, 2, stride=2, bias=False) for a, b in zip(widths, widths[1:]))
        self.geom_up = nn.ModuleList(nn.Conv3d(b, a, 1) for a, b in zip(widths, widths[1:]))
        self.flux_up = nn.ModuleList(nn.Conv3d(b, a, 1, bias=False) for a, b in zip(widths, widths[1:]))
        self.geom_enc = nn.ModuleList(Block(width) for width in widths)
        self.geom_dec = nn.ModuleList(Block(width) for width in widths[:-1])
        self.source_enc = nn.ModuleList(nn.Conv3d(width, width, 3, padding=1, bias=False) for width in widths)
        self.source_dec = nn.ModuleList(nn.Conv3d(width, width, 3, padding=1, bias=False) for width in widths[:-1])
        self.geom_bottom = nn.ModuleList(Block(widths[-1]) for _ in range(2))
        self.source_bottom = nn.ModuleList(nn.Conv3d(widths[-1], widths[-1], 3, padding=1, bias=False) for _ in range(2))
        self.output = nn.Conv3d(widths[0], 2, 1, bias=False)
        nn.init.normal_(self.output.weight, std=0.015)

    @staticmethod
    def mix(geometry, source, geom_layer, source_layer):
        geometry = geom_layer(geometry)
        source = source + 0.5 * source_layer(source) * (1 + torch.tanh(geometry))
        return geometry, source

    def forward(self, inputs):
        geometry = self.geometry(torch.cat((inputs[:, :1], inputs[:, 2:]), dim=1))
        source = self.flux(inputs[:, 1:2])
        skips = []
        for i in range(len(self.geom_down)):
            geometry, source = self.mix(geometry, source, self.geom_enc[i], self.source_enc[i])
            skips.append((geometry, source))
            geometry, source = self.geom_down[i](F.silu(geometry)), self.flux_down[i](source)
        geometry, source = self.mix(geometry, source, self.geom_enc[-1], self.source_enc[-1])
        for g, s in zip(self.geom_bottom, self.source_bottom):
            geometry, source = self.mix(geometry, source, g, s)
        for i in reversed(range(len(skips))):
            g, s = skips[i]
            shape = g.shape[-3:]
            geometry = _up(self.geom_up[i](F.silu(geometry)), shape) + g
            source = _up(self.flux_up[i](source), shape) + s
            geometry, source = self.mix(geometry, source, self.geom_dec[i], self.source_dec[i])
        return self.output(source * (1 + torch.tanh(geometry)))


class PrimalOperator3D(nn.Module):
    """Map an inclusive box SDF to the primal volume and exact face cell averages."""

    def __init__(self, k=1.0, sigma=8.0, h=8.0, size=G, resolution=M):
        super().__init__()
        self.screening, self.size = sqrt(sigma / k), size
        self.unet = UNet(4, 2)
        self.box = BoxSampler(size, resolution)
        self.register_buffer("coordinates", _coordinates(size))

    def forward(self, sdf):
        coordinates = self.coordinates.expand(sdf.shape[0], -1, -1, -1, -1)
        correction, trace = self.unet(torch.cat((sdf * 3, coordinates * 2), dim=1)).split(1, dim=1)
        d = _extend_distance(_smooth_sdf(sdf))
        base = radial_prior(d, self.screening)
        return base * (1 + torch.tanh(5 * d) * correction) + 0.035 * torch.exp(-(d / 0.07).square()) * trace

    def volume_and_faces(self, sdf):
        volume = self(sdf)
        return volume, self.box(volume)

    def from_mesh(self, vertices, faces):
        return self.volume_and_faces(diff_sdf(vertices, faces, size=self.size)[None, None])


class AdjointOperator3D(nn.Module):
    """Map an SDF and six Robin faces to a signed scale-equivariant adjoint volume."""

    def __init__(self, k=1.0, sigma=8.0, h=8.0, size=G, resolution=M):
        super().__init__()
        self.screening, self.size = sqrt(sigma / k), size
        self.shell = RobinShell(k, sigma, h, size, resolution)
        self.unet = FluxUNet()
        self.register_buffer("coordinates", _coordinates(size))

    def normalized(self, sdf, e_box_norm):
        shell = self.shell(e_box_norm)
        coordinates = self.coordinates.expand(sdf.shape[0], -1, -1, -1, -1)
        correction, trace = self.unet(torch.cat((sdf * 3, shell * 10, coordinates * 2), dim=1)).split(1, dim=1)
        d = _extend_distance(_smooth_sdf(sdf))
        base = shell * (1 - radial_prior(d, self.screening))
        return base + 0.10 * torch.tanh(5 * d) * correction + 0.005 * torch.exp(-(d / 0.07).square()) * trace

    def forward(self, sdf, e_box):
        rms = torch.linalg.vector_norm(e_box.flatten(1), dim=-1) / sqrt(e_box[0].numel())
        scale = torch.where(rms > 0, rms, 1)
        normalized = self.normalized(sdf, e_box / scale[:, None, None, None])
        return normalized * scale[:, None, None, None, None]

    def from_mesh(self, vertices, faces, e_box):
        return self(diff_sdf(vertices, faces, size=self.size)[None, None], e_box.reshape(1, *e_box.shape[-3:]))


CLASSES = {"primal": PrimalOperator3D, "adjoint": AdjointOperator3D}


def new_operator(kind: str) -> nn.Module:
    physics = config()
    return CLASSES[kind](k=physics["k"], sigma=physics["sigma"], h=physics["h"], resolution=physics["M"])


def resolve_pscaling_checkpoint(kind: str, ckpt_dir: Path = CHECKPOINTS_DIR) -> Path | None:
    canonical = f"pscaling_{kind}_op.pt"
    found = resolve_checkpoint(Path(ckpt_dir), canonical)
    if found is not None:
        return found
    alt = Path(ckpt_dir) / f"{kind}_op.pt"
    return alt if alt.is_file() else None


def load_operator(
    kind: str,
    *,
    device: str | None = None,
    ckpt_dir: Path = CHECKPOINTS_DIR,
    verify_sha256: bool = True,
    strict_sha256: bool = False,
) -> tuple[nn.Module, dict]:
    """Load a frozen primal or adjoint 3D U-Net checkpoint from manifest-managed ckpt_dir."""
    if device is None:
        device = "mps" if torch.backends.mps.is_available() else "cpu"
    path = resolve_pscaling_checkpoint(kind, ckpt_dir)
    if path is None:
        raise FileNotFoundError(
            f"Missing p_scaling {kind} checkpoint (pscaling_{kind}_op.pt) in {ckpt_dir}. "
            "Link local checkpoints via `python3 -m experiments.icml_sculpt_3d.checkpoints.setup_checkpoints --local-source ...`."
        )
    if verify_sha256:
        verify_checkpoint_sha256(path, canonical_name=f"pscaling_{kind}_op.pt", strict=strict_sha256)
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload["physics"] != config() or payload["kind"] != kind:
        raise ValueError(f"Checkpoint {path} does not match the locked p_scaling physics")
    model = new_operator(kind)
    model.load_state_dict(payload["model"])
    return model.to(device).eval(), payload


__all__ = [
    "AdjointOperator3D",
    "BoxSampler",
    "FluxUNet",
    "PrimalOperator3D",
    "RobinShell",
    "UNet",
    "boundary_faces",
    "interpolate",
    "interpolation_stencil",
    "load_operator",
    "new_operator",
    "radial_prior",
    "resolve_pscaling_checkpoint",
]
