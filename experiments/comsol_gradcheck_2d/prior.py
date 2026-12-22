"""Frozen 97x97 Cartesian FNO2d architecture, inference wrapper, and zero-walk OOD scoring."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import spline
from .data2d import X, Y, features
from .problem import CKPT_DIR, REF_DIR, angles, geom, load, rel, shape, source
from .spline import evaluate

GAMMA: float = float(json.loads((REF_DIR / "filter.json").read_text(encoding="utf-8"))["gamma"])


class SpectralConv2d(nn.Module):
    """Truncated 2D Fourier convolution with explicit real DFT rows on the prime 97x97 grid."""

    def __init__(self, width: int, modes: int) -> None:
        super().__init__()
        k = [(i, j) for i in range(modes) for j in range(1 - modes, modes) if i or j >= 0]
        y, x = torch.meshgrid(torch.arange(97), torch.arange(97), indexing="ij")
        phase = torch.stack([i * y + j * x for i, j in k]).double() * (2.0 * np.pi / 97.0)
        basis = torch.stack([phase.cos(), -phase.sin()], dim=1).flatten(2).float()
        basis[1:] *= 2.0**0.5
        self.register_buffer("dft", basis.flatten(0, 1) / 97.0, persistent=False)
        self.weights = nn.Parameter(torch.randn(len(k), 2, width, width) * (0.5 / width) ** 0.5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, _, _ = x.shape
        ft = F.linear(x.flatten(2), self.dft).reshape(b * c, -1, 2).transpose(0, 1)
        real, imag = ft.reshape(-1, b, c, 2).unbind(-1)
        wr, wi = self.weights.unbind(1)
        out = torch.stack([real @ wr - imag @ wi, real @ wi + imag @ wr], -1)
        return (out.flatten(1, 2).transpose(0, 1).flatten(1) @ self.dft).reshape_as(x)


class FNO2d(nn.Module):
    """Shared 4-layer Cartesian FNO predicting 97x97 primal and adjoint fields."""

    def __init__(self, width: int = 24, modes: int = 3, layers: int = 4) -> None:
        super().__init__()
        self.lift = nn.Conv2d(6, width, 1)
        self.spectral = nn.ModuleList(SpectralConv2d(width, modes) for _ in range(layers))
        self.local = nn.ModuleList(nn.Conv2d(width, width, 1) for _ in range(layers))
        self.project = nn.Sequential(nn.Conv2d(width, 48, 1), nn.GELU(), nn.Conv2d(48, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.lift(x)
        for i, (spec, pointwise) in enumerate(zip(self.spectral, self.local)):
            x = spec(x) + pointwise(x)
            if i + 1 < len(self.local):
                x = F.gelu(x)
        return self.project(x)[:, 0]


def lift(data: np.ndarray, gamma: float = GAMMA) -> np.ndarray:
    """Sobolev-filtered C2 cardinal cubic B-spline lift (default gamma=16.0)."""
    return spline.lift(data, gamma)


def trace(c: np.ndarray, t: np.ndarray, *, cavity: str = "3lobe") -> tuple[np.ndarray, np.ndarray]:
    """Evaluate spline trace and tangential derivative along the inner cavity boundary."""
    _, _, _, x, y, tx, ty = geom(t, cavity=cavity)
    u, dx, dy, _ = evaluate(c, x, y)
    return u, dx * tx + dy * ty


def resolve_prior_checkpoint(ckpt_path: str | Path | None = None) -> Path:
    """Locate prior.pt from an explicit file/directory or the default checkpoints/ directory."""
    if ckpt_path is not None:
        p = Path(ckpt_path)
        if p.is_dir():
            p = p / "prior.pt"
        if p.is_file():
            return p
        raise FileNotFoundError(
            f"Checkpoint not found at {p}. Stage it with "
            "`python -m experiments.comsol_gradcheck_2d.checkpoints.setup_checkpoints --local-source <dir>` "
            "or train from scratch with `./reproduce.sh --mode train`."
        )
    default = CKPT_DIR / "prior.pt"
    if default.is_file():
        return default
    raise FileNotFoundError(
        f"Checkpoint not found at {default}. Stage it with "
        "`python -m experiments.comsol_gradcheck_2d.checkpoints.setup_checkpoints --local-source <dir>` "
        "or pass `--ckpt-dir <dir>`."
    )


class Inference:
    """Frozen FNO2d zero-walk and sensor-conditioned inference engine."""

    def __init__(self, ckpt_path: str | Path | None = None, *, cavity: str = "3lobe", gamma: float = GAMMA) -> None:
        self.ckpt_path = resolve_prior_checkpoint(ckpt_path)
        self.cavity = cavity
        self.gamma = float(gamma)
        ck = torch.load(self.ckpt_path, weights_only=True, map_location="cpu")
        self.config = dict(ck["config"])
        self.model = FNO2d(**self.config)
        self.model.load_state_dict(ck["net"])
        self.model.requires_grad_(False).eval()
        self.radius = geom(angles(512), cavity=cavity)[0]

    @torch.inference_mode()
    def predict(self, e: np.ndarray | None = None) -> np.ndarray:
        """Predict raw 97x97 primal field (e is None) or adjoint field (given 128 outer sensor residuals e)."""
        f, g = (source(X, Y), load(angles(128))) if e is None else (np.zeros_like(X), e)
        x = torch.from_numpy(features(self.radius, f, g))[None]
        return self.model(x)[0].numpy()

    def zero(self) -> np.ndarray:
        """Compute zero-walk primal + self-conditioned adjoint raw 97x97 predictions."""
        u = self.predict()
        t = angles(128)
        e = evaluate(lift(u, self.gamma), np.cos(t), np.sin(t))[0] - load(t, "tgt")
        return np.stack([u, self.predict(e)])


def alpha_opt(pred: np.ndarray, gt: np.ndarray, w: np.ndarray | float = 1.0) -> float:
    """Optimal least-squares scalar rescaling diagnostic <gt, pred>_w / <pred, pred>_w."""
    return float(np.sum(w * gt * pred) / np.sum(w * pred * pred))


def scaled_rel(pred: np.ndarray, gt: np.ndarray, w: np.ndarray | float = 1.0) -> float:
    """Relative L2 error after optimal scalar rescaling (diagnostic only)."""
    return rel(alpha_opt(pred, gt, w) * pred, gt, w)


def score(
    c: np.ndarray,
    *,
    gt_path: str | Path | None = None,
    cavity: str = "3lobe",
) -> dict:
    """Score a pair of lifted spline coefficients (u, lambda) against COMSOL P4 ground truth."""
    path = Path(gt_path) if gt_path is not None else REF_DIR / ("blind_gt.npz" if cavity == "4lobe" else "gt.npz")
    gt = np.load(path)
    mask = gt["mask"]
    x, y = gt["X"][mask], gt["Y"][mask]
    t = gt["t"]
    (U, _, _, Lu), (L, _, _, Ll) = [evaluate(a, x, y) for a in c]
    (u, us), (lam, ls) = [trace(a, t, cavity=cavity) for a in c]
    q = geom(t, cavity=cavity)[1]
    p = shape(t, u, lam, us, ls, cavity=cavity)[0]
    fields = {"u": (U, gt["U"][mask], 1.0), "lambda": (L, gt["L"][mask], 1.0), "psi": (p, gt["psi"], q)}
    report = {k: rel(*v) for k, v in fields.items()}
    report.update(
        alpha_opt={k: alpha_opt(*v) for k, v in fields.items()},
        scaled_rel={k: scaled_rel(*v) for k, v in fields.items()},
        trace_u=rel(u, gt["u"], q),
        trace_l=rel(lam, gt["l"], q),
        tangent_u=rel(us, gt["us"], q),
        tangent_l=rel(ls, gt["ls"], q),
        Lu_minus_f_rel=rel(Lu, source(x, y)),
        Llambda_l2=float(np.linalg.norm(Ll) / 64.0),
        psi_128=rel(p[::16], gt["psi"][::16], q[::16]),
    )
    return report


__all__ = [
    "FNO2d",
    "GAMMA",
    "Inference",
    "SpectralConv2d",
    "alpha_opt",
    "lift",
    "resolve_prior_checkpoint",
    "scaled_rel",
    "score",
    "trace",
]
