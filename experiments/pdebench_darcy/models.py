"""Official frozen PDEBench FNO2d & UNet2d surrogates and Appendix E.1 HINTS ResidualFNO."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from functools import lru_cache
from hashlib import file_digest
import os
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.sparse.linalg import splu
import torch
from torch import nn
from torch.nn import functional as F

from .fvm import assemble, cell_centers, norm
from .problems import GRID_SIZE, benchmark_scene, default_assets_dir, design_splits, pdebench_coordinates

IMAGE_SIZE = GRID_SIZE
CHECKPOINTS = {
    "fno": ("2D_DarcyFlow_beta1.0_Train_FNO.pt", 465_377, 488),
    "unet": ("2D_DarcyFlow_beta1.0_Train_Unet_PF_1.pt", 7_768_371, 478),
}
SEED = 98138
HINTS_SCHEMA = 3


def resolve_device(device: str = "auto", *, strict_mps: bool = False) -> torch.device:
    """Resolve PyTorch execution device ('mps' when available in auto mode, else 'cpu')."""
    if device == "mps" or strict_mps:
        if os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK", "0") != "0":
            raise RuntimeError("Native MPS execution requires PYTORCH_ENABLE_MPS_FALLBACK=0")
        if not torch.backends.mps.is_available():
            raise RuntimeError("Native PyTorch MPS device is not available")
        return torch.device("mps")
    if device == "cpu":
        return torch.device("cpu")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def resolve_weight_file(filename: str, assets_dir: str | Path | None = None) -> Path | None:
    root = Path(assets_dir) if assets_dir is not None else default_assets_dir()
    for cand in (
        root / filename,
        root / "weights" / filename,
        root / "weights" / "extracted" / filename,
        root / "hints" / filename,
    ):
        if cand.is_file():
            return cand
    return None


class SpectralConv2d_fast(nn.Module):
    """PDEBench spectral convolution layer with complex Fourier weight layout."""

    def __init__(self, in_channels: int, out_channels: int, modes1: int, modes2: int) -> None:
        super().__init__()
        self.out_channels = out_channels
        self.modes1, self.modes2 = modes1, modes2
        scale = 1.0 / (in_channels * out_channels)
        shape = (in_channels, out_channels, modes1, modes2)
        self.weights1 = nn.Parameter(scale * torch.rand(shape, dtype=torch.cfloat))
        self.weights2 = nn.Parameter(scale * torch.rand(shape, dtype=torch.cfloat))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        m1, m2 = self.modes1, self.modes2
        spectrum = torch.fft.rfft2(x)
        out = torch.zeros(
            (x.size(0), self.out_channels, x.size(-2), x.size(-1) // 2 + 1),
            dtype=torch.cfloat,
            device=x.device,
        )
        out[:, :, :m1, :m2] = torch.einsum("bixy,ioxy->boxy", spectrum[:, :, :m1, :m2], self.weights1)
        out[:, :, -m1:, :m2] = torch.einsum("bixy,ioxy->boxy", spectrum[:, :, -m1:, :m2], self.weights2)
        return torch.fft.irfft2(out, s=x.shape[-2:])


class FNO2d(nn.Module):
    """Official PDEBench steady Darcy FNO2d architecture (465,377 parameters)."""

    def __init__(self, num_channels: int = 1, modes1: int = 12, modes2: int = 12, width: int = 20, initial_step: int = 1) -> None:
        super().__init__()
        self.padding = 2
        self.fc0 = nn.Linear(initial_step * num_channels + 2, width)
        self.conv0 = SpectralConv2d_fast(width, width, modes1, modes2)
        self.conv1 = SpectralConv2d_fast(width, width, modes1, modes2)
        self.conv2 = SpectralConv2d_fast(width, width, modes1, modes2)
        self.conv3 = SpectralConv2d_fast(width, width, modes1, modes2)
        self.w0 = nn.Conv2d(width, width, 1)
        self.w1 = nn.Conv2d(width, width, 1)
        self.w2 = nn.Conv2d(width, width, 1)
        self.w3 = nn.Conv2d(width, width, 1)
        self.fc1 = nn.Linear(width, 128)
        self.fc2 = nn.Linear(128, num_channels)

    def forward(self, x: torch.Tensor, grid: torch.Tensor) -> torch.Tensor:
        x = self.fc0(torch.cat((x, grid), dim=-1)).permute(0, 3, 1, 2)
        x = F.pad(x, (0, self.padding, 0, self.padding))
        x = F.gelu(self.conv0(x) + self.w0(x))
        x = F.gelu(self.conv1(x) + self.w1(x))
        x = F.gelu(self.conv2(x) + self.w2(x))
        x = self.conv3(x) + self.w3(x)
        x = x[..., : -self.padding, : -self.padding].permute(0, 2, 3, 1)
        return self.fc2(F.gelu(self.fc1(x))).unsqueeze(-2)


class UNet2d(nn.Module):
    """Official PDEBench four-level U-Net with Tanh and batch normalization (7,768,371 params)."""

    def __init__(self, in_channels: int = 1, out_channels: int = 1, init_features: int = 32) -> None:
        super().__init__()
        features = init_features
        for i in range(1, 5):
            width = features * 2 ** (i - 1)
            setattr(self, f"encoder{i}", self._block(in_channels if i == 1 else width // 2, width, f"enc{i}"))
            setattr(self, f"pool{i}", nn.MaxPool2d(2, 2))
            setattr(self, f"upconv{i}", nn.ConvTranspose2d(2 * width, width, 2, 2))
            setattr(self, f"decoder{i}", self._block(2 * width, width, f"dec{i}"))
        self.bottleneck = self._block(8 * features, 16 * features, "bottleneck")
        self.conv = nn.Conv2d(features, out_channels, 1)

    @staticmethod
    def _block(in_channels: int, features: int, name: str) -> nn.Sequential:
        return nn.Sequential(
            OrderedDict([
                (name + "conv1", nn.Conv2d(in_channels, features, 3, padding=1, bias=False)),
                (name + "norm1", nn.BatchNorm2d(features)),
                (name + "tanh1", nn.Tanh()),
                (name + "conv2", nn.Conv2d(features, features, 3, padding=1, bias=False)),
                (name + "norm2", nn.BatchNorm2d(features)),
                (name + "tanh2", nn.Tanh()),
            ])
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.encoder1(x)
        e2 = self.encoder2(self.pool1(e1))
        e3 = self.encoder3(self.pool2(e2))
        e4 = self.encoder4(self.pool3(e3))
        x = self.bottleneck(self.pool4(e4))
        for i, skip in zip(range(4, 0, -1), (e4, e3, e2, e1)):
            x = getattr(self, f"upconv{i}")(x)
            x = getattr(self, f"decoder{i}")(torch.cat((x, skip), dim=1))
        return self.conv(x)


@dataclass(frozen=True)
class PDEBenchPrior:
    model: nn.Module
    kind: str
    grid: torch.Tensor
    provenance: dict

    @torch.inference_mode()
    def predict(self, permeability: np.ndarray) -> np.ndarray:
        a = np.asarray(permeability, dtype=np.float32)
        if a.ndim == 2:
            a = a[None]
        if a.ndim != 3 or a.shape[-2:] != (IMAGE_SIZE, IMAGE_SIZE):
            raise ValueError("official PDEBench checkpoint expects 64x64 permeability")
        xy = torch.from_numpy(np.array(a.transpose(0, 2, 1), order="C", copy=True)).to(self.grid.device)
        if self.kind == "fno":
            pred = self.model(xy[..., None], self.grid.expand(len(xy), -1, -1, -1))[..., 0, 0]
        else:
            pred = self.model(xy[:, None])[:, 0]
        if self.grid.device.type == "mps":
            torch.mps.synchronize()
        return np.ascontiguousarray(pred.cpu().numpy().transpose(0, 2, 1))


def load_pdebench_prior(
    kind: str,
    *,
    assets_dir: str | Path | None = None,
    device: str = "auto",
) -> PDEBenchPrior:
    """Load an official frozen PDEBench FNO2d or UNet2d checkpoint with strict layout verification."""
    filename, expected_count, expected_epoch = CHECKPOINTS[kind]
    dev = resolve_device(device)
    path = resolve_weight_file(filename, assets_dir)
    if path is None:
        raise FileNotFoundError(
            f"PDEBench checkpoint '{filename}' not found in {assets_dir or default_assets_dir()}. "
            "Run `python -m experiments.pdebench_darcy.assets.setup_assets --local-source <dir>` or `--download`."
        )
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = FNO2d() if kind == "fno" else UNet2d()
    keys = model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    count = sum(w.numel() for w in model.state_dict().values())
    weights = sum(w.numel() for w in model.parameters())
    if keys.missing_keys or keys.unexpected_keys or count != expected_count or checkpoint["epoch"] != expected_epoch:
        raise ValueError(f"unexpected PDEBench checkpoint layout or epoch for {path.name}")
    with path.open("rb") as stream:
        digest = file_digest(stream, "sha256").hexdigest()
    grid = np.stack(np.meshgrid(*pdebench_coordinates(str(assets_dir) if assets_dir else None), indexing="ij"), axis=-1)
    provenance = {
        "checkpoint_file": path.name,
        "sha256": digest,
        "parameter_count": count,
        "parameter_count_excluding_buffers": weights,
        "state_buffer_entries": count - weights,
        "missing_keys": list(keys.missing_keys),
        "unexpected_keys": list(keys.unexpected_keys),
        "training_steps": 0,
        "checkpoint_epoch": int(checkpoint["epoch"]),
        "device": dev.type,
    }
    return PDEBenchPrior(
        model.to(dev).eval().requires_grad_(False),
        kind,
        torch.from_numpy(grid[None]).to(dev),
        provenance,
    )


def field_metrics(predicted: np.ndarray, exact: np.ndarray) -> dict:
    error = np.asarray(predicted, dtype=float) - exact
    target = np.asarray(exact, dtype=float)
    return {
        "r2": float(1.0 - norm(error) ** 2 / norm(target - target.mean()) ** 2),
        "relative_l2": float(norm(error) / norm(target)),
        "per_instance_r2": (
            1.0
            - np.sum(error**2, axis=(1, 2))
            / np.sum((target - target.mean(axis=(1, 2), keepdims=True)) ** 2, axis=(1, 2))
        ).tolist(),
    }


@lru_cache(maxsize=1)
def _neural_coords() -> np.ndarray:
    return np.asarray(cell_centers(IMAGE_SIZE), dtype=np.float32)


def operator_inputs(designs: np.ndarray, residual: np.ndarray) -> np.ndarray:
    a, r = (np.asarray(v, dtype=np.float32).reshape(-1, IMAGE_SIZE, IMAGE_SIZE) for v in (designs, residual))
    if a.shape != r.shape or np.any(a <= 0):
        raise ValueError("HINTS expects paired positive permeability and residual fields")
    coordinates = np.broadcast_to(_neural_coords(), (len(a), 2, IMAGE_SIZE, IMAGE_SIZE))
    return np.concatenate((np.log(a[:, None]), r[:, None], coordinates), axis=1)


class ResidualFNO(nn.Module):
    """Residual-to-error 2D FNO used in the Appendix E.1 HINTS-FCG preconditioner."""

    def __init__(self, width: int = 24, modes: int = 12) -> None:
        super().__init__()
        self.lift = nn.Conv2d(4, width, 1)
        self.spectral = nn.ModuleList(SpectralConv2d_fast(width, width, modes, modes) for _ in range(4))
        self.local = nn.ModuleList(nn.Conv2d(width, width, 1) for _ in range(4))
        self.project = nn.Sequential(nn.Conv2d(width, 48, 1), nn.GELU(), nn.Conv2d(48, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.pad(self.lift(x), (0, 8, 0, 8))
        for fourier, local in zip(self.spectral, self.local):
            x = F.gelu(fourier(x) + local(x))
        return self.project(x[..., :-8, :-8])[:, 0]


def _residual_training_data(split) -> tuple[np.ndarray, np.ndarray]:
    from .hints import RedBlackSOR

    rng = np.random.default_rng(SEED)
    n = IMAGE_SIZE
    x, y = cell_centers(n)
    modes = [(i, j) for i in range(7) for j in range(7) if i + j <= 8]
    basis = np.stack([np.cos(np.pi * i * x) * np.cos(np.pi * j * y) / (1.0 + 0.15 * (i * i + j * j)) for i, j in modes])
    designs, inputs, targets = [], [], []
    for a in split.permeability:
        matrix, rhs, stencil = assemble(benchmark_scene(a), n)
        factor = splu(matrix.tocsc())
        sor = RedBlackSOR(stencil, 1.4)
        for j in range(3):
            forcing = rhs if j == 0 else np.einsum("i,ijk->jk", rng.normal(size=len(modes)), basis) / n**2
            if j != 1:
                u = sor.pack(np.zeros_like(rhs))
                sor.sweep(u, sor.rhs(forcing), int(rng.integers(2, 22)))
                forcing = forcing - stencil.apply(sor.unpack(u))
            if rng.random() < 0.5:
                forcing = -forcing
            scale = norm(forcing) * n
            density = forcing * (n * n / scale)
            e = factor.solve((forcing / scale).ravel()).reshape(n, n)
            designs.append(a)
            inputs.append(density)
            targets.append(e)
    return operator_inputs(designs, inputs), np.asarray(targets, dtype=np.float32)


@dataclass(frozen=True)
class ResidualOperator:
    model: nn.Module
    input_mean: torch.Tensor
    input_scale: torch.Tensor
    output_scale: float
    provenance: dict

    @torch.inference_mode()
    def raw_inputs(self, packed: np.ndarray) -> np.ndarray:
        x = torch.from_numpy(packed)
        if x.device != self.input_mean.device:
            x = x.to(self.input_mean.device)
        return (self.model((x - self.input_mean) / self.input_scale) * self.output_scale).cpu().numpy()


def load_hints_checkpoint(path: str | Path) -> ResidualOperator:
    """Load a pre-trained HINTS ResidualFNO checkpoint from disk."""
    blob = torch.load(Path(path), map_location="cpu", weights_only=False)
    model = ResidualFNO().to("cpu").eval().requires_grad_(False)
    model.load_state_dict(blob["state_dict"], strict=True)
    prov = {k: v for k, v in dict(blob.get("provenance", {})).items() if k != "cache_path"}
    return ResidualOperator(model, blob["input_mean"].cpu(), blob["input_scale"].cpu(), float(blob["output_scale"]), prov)


def train_hints(
    quick: bool = False,
    *,
    assets_dir: str | Path | None = None,
    cache_dir: str | Path | None = None,
    device: str = "auto",
) -> ResidualOperator:
    """Load cached HINTS ResidualFNO checkpoint or train on official PDEBench training split."""
    split = design_splits(quick, str(assets_dir) if assets_dir else None)["hints_train"]
    if not all(1000 <= i <= 1511 for i in split.indices):
        raise ValueError("HINTS requires the official PDEBench training split")
    split_prov = split.provenance()
    fname = f"hints_residual_fno_{'quick' if quick else 'full'}_v{HINTS_SCHEMA}.pt"

    existing = resolve_weight_file(fname, assets_dir)
    if existing is None and cache_dir is not None and (Path(cache_dir) / fname).is_file():
        existing = Path(cache_dir) / fname
    if existing is not None:
        blob = torch.load(existing, map_location="cpu", weights_only=False)
        if blob.get("schema") == HINTS_SCHEMA and blob.get("permeability_sha256") == split_prov["permeability_sha256"]:
            return load_hints_checkpoint(existing)

    dev = resolve_device(device)
    start = perf_counter()
    data, labels = _residual_training_data(split)
    mean = torch.as_tensor(data.mean(axis=(0, 2, 3), keepdims=True), device=dev)
    scale = torch.as_tensor(data.std(axis=(0, 2, 3), keepdims=True), device=dev)
    output_scale = float(labels.std())
    x = (torch.from_numpy(data).to(dev) - mean) / scale
    y = torch.from_numpy(labels).to(dev) / output_scale
    rng = np.random.default_rng(SEED + 1)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(SEED)
        model = ResidualFNO().to(dev)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0025, weight_decay=1e-5, foreach=False)
    epochs = 16 if quick else 24
    batch_size = 8
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, eta_min=0.0001)
    losses, steps = [], 0
    for _ in range(epochs):
        epoch_loss, n_batches = 0.0, 0
        for ids in np.array_split(rng.permutation(len(data)), max(1, len(data) // batch_size)):
            inds = torch.as_tensor(ids, device=dev)
            optimizer.zero_grad(set_to_none=True)
            loss = F.mse_loss(model(x[inds]), y[inds])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            epoch_loss += float(loss.detach().cpu())
            n_batches += 1
            steps += 1
        schedule.step()
        losses.append(epoch_loss / max(n_batches, 1))
    if dev.type == "mps":
        torch.mps.synchronize()
    train_seconds = perf_counter() - start
    model_cpu = model.to("cpu").eval().requires_grad_(False)
    mean_cpu, scale_cpu = mean.to("cpu"), scale.to("cpu")
    provenance = {
        "training_split": split_prov,
        "training_steps": steps,
        "training_epochs": epochs,
        "residual_error_pairs": len(data),
        "training_seconds": train_seconds,
        "training_device": dev.type,
        "inference_device": "cpu",
        "width": 24,
        "modes": [12, 12],
        "fourier_layers": 4,
        "padding": 8,
        "mean_mse_by_epoch": losses,
        "seed": SEED,
        "parameter_count": sum(w.numel() for w in model_cpu.parameters()),
    }
    if cache_dir is not None:
        cdir = Path(cache_dir)
        cdir.mkdir(parents=True, exist_ok=True)
        cache_path = cdir / fname
        tmp = cache_path.with_suffix(".tmp.pt")
        torch.save(
            {
                "schema": HINTS_SCHEMA,
                "permeability_sha256": split_prov["permeability_sha256"],
                "state_dict": model_cpu.state_dict(),
                "input_mean": mean_cpu,
                "input_scale": scale_cpu,
                "output_scale": output_scale,
                "provenance": provenance,
            },
            tmp,
        )
        tmp.replace(cache_path)
    return ResidualOperator(model_cpu, mean_cpu, scale_cpu, output_scale, provenance)


def load_or_train(kind: str, splits=None, *, quick: bool = False, assets_dir: str | Path | None = None, cache_dir: str | Path | None = None, device: str = "auto"):
    """Load frozen PDEBench prior ('fno'|'unet') or load/train the HINTS ResidualFNO."""
    if kind == "hints":
        if splits is not None and splits["hints_train"].indices != design_splits(quick, str(assets_dir) if assets_dir else None)["hints_train"].indices:
            raise ValueError("HINTS training indices must match the selected benchmark mode")
        return train_hints(quick, assets_dir=assets_dir, cache_dir=cache_dir, device=device)
    return load_pdebench_prior(kind, assets_dir=assets_dir, device=device)


__all__ = [
    "CHECKPOINTS",
    "FNO2d",
    "HINTS_SCHEMA",
    "IMAGE_SIZE",
    "PDEBenchPrior",
    "ResidualFNO",
    "ResidualOperator",
    "SpectralConv2d_fast",
    "UNet2d",
    "field_metrics",
    "load_hints_checkpoint",
    "load_or_train",
    "load_pdebench_prior",
    "operator_inputs",
    "resolve_device",
    "resolve_weight_file",
    "train_hints",
]
