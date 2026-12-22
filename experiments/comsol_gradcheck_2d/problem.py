"""Problem definitions for the 2D screened-Poisson moving-Robin gradient benchmark.

Covers both the 3-lobed non-convex cavity (Sec. 5.1, Fig. 6a-b) and the blind
4-lobed non-convex cavity verification (Sec. 5.1, App. C.2).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

SUITE_DIR = Path(__file__).resolve().parent
REF_DIR = SUITE_DIR / "references"
CKPT_DIR = SUITE_DIR / "checkpoints"
CPP_DIR = SUITE_DIR / "cpp"
COMSOL_DIR = SUITE_DIR / "comsol"

PI = float(np.pi)


def angles(n: int) -> np.ndarray:
    """Uniform angular grid in [0, 2*pi)."""
    return np.arange(n, dtype=np.float64) * (2.0 * PI / n)


def source(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Volumetric source f(x, y) = 2 + 1.5 cos(pi x) sin(pi y)."""
    return 2.0 + 1.5 * np.cos(PI * x) * np.sin(PI * y)


def geom_3lobe(t: np.ndarray) -> tuple[np.ndarray, ...]:
    """3-lobed non-convex inner cavity r(theta) = 0.45 (1 + 0.22 cos 3t + 0.08 sin 2t)."""
    c, s = np.cos(t), np.sin(t)
    r = 0.45 * (1.0 + 0.22 * np.cos(3.0 * t) + 0.08 * np.sin(2.0 * t))
    dr = 0.45 * (-0.66 * np.sin(3.0 * t) + 0.16 * np.cos(2.0 * t))
    ddr = 0.45 * (-1.98 * np.cos(3.0 * t) - 0.32 * np.sin(2.0 * t))
    q = np.hypot(r, dr)
    tx, ty = (dr * c - r * s) / q, (dr * s + r * c) / q
    H = -(r * r + 2.0 * dr * dr - r * ddr) / (q**3)
    return r, q, H, r * c, r * s, tx, ty


def geom_4lobe(t: np.ndarray) -> tuple[np.ndarray, ...]:
    """Blind 4-lobed non-convex cavity r(theta) = 0.44 (1 + 0.16 cos(4t - 0.5) + 0.11 sin(3t + 0.3))."""
    c, s = np.cos(t), np.sin(t)
    r = 0.44 * (1.0 + 0.16 * np.cos(4.0 * t - 0.5) + 0.11 * np.sin(3.0 * t + 0.3))
    dr = 0.44 * (-0.64 * np.sin(4.0 * t - 0.5) + 0.33 * np.cos(3.0 * t + 0.3))
    ddr = 0.44 * (-2.56 * np.cos(4.0 * t - 0.5) - 0.99 * np.sin(3.0 * t + 0.3))
    q = np.hypot(r, dr)
    tx, ty = (dr * c - r * s) / q, (dr * s + r * c) / q
    H = -(r * r + 2.0 * dr * dr - r * ddr) / (q**3)
    return r, q, H, r * c, r * s, tx, ty


def geom(t: np.ndarray, cavity: str = "3lobe") -> tuple[np.ndarray, ...]:
    """Dispatch cavity geometry ('3lobe' or '4lobe')."""
    if cavity == "3lobe":
        return geom_3lobe(t)
    if cavity == "4lobe":
        return geom_4lobe(t)
    raise ValueError(f"Unknown cavity '{cavity}'; expected '3lobe' or '4lobe'.")


def modes(t: np.ndarray) -> np.ndarray:
    """Fourier basis [1, cos t, sin t, cos 2t, sin 2t, cos 3t, sin 3t]."""
    return np.array([
        np.ones_like(t),
        np.cos(t),
        np.sin(t),
        np.cos(2.0 * t),
        np.sin(2.0 * t),
        np.cos(3.0 * t),
        np.sin(3.0 * t),
    ])


def params(cavity: str = "3lobe") -> dict[str, Any]:
    """Load locked problem parameters from params.json."""
    cfg = json.loads((SUITE_DIR / "params.json").read_text(encoding="utf-8"))
    if cavity == "4lobe":
        cfg["r"] = "0.44*(1+0.16*cos(4*theta-0.5)+0.11*sin(3*theta+0.3))"
    return cfg


def load(t: np.ndarray, key: str = "g") -> np.ndarray:
    """Evaluate outer Robin load g(theta) or target observation tgt(theta)."""
    return np.asarray(params()[key], dtype=np.float64) @ modes(t)


def shape(
    t: np.ndarray,
    u: np.ndarray,
    lam: np.ndarray,
    us: np.ndarray,
    ls: np.ndarray,
    *,
    h: float | None = None,
    ur: float | None = None,
    cavity: str = "3lobe",
) -> tuple[np.ndarray, np.ndarray]:
    """Moving-Robin shape derivative density psi(theta) (Eq. 12) and omitted-tangent ablation.

    Returns ``(psi_full, psi_no_tangent)``.
    """
    if h is None or ur is None:
        cfg = params(cavity)
        h = float(cfg["h"]) if h is None else float(h)
        ur = float(cfg["ur"]) if ur is None else float(ur)
    _, _, H, x, y, *_ = geom(t, cavity=cavity)
    no_tan = lam * (source(x, y) - 4.0 * u + (H - h) * h * (ur - u))
    return no_tan - us * ls, no_tan


def rel(a: np.ndarray, b: np.ndarray, w: np.ndarray | float = 1.0) -> float:
    """Weighted relative L2 error ||a - b||_{L2(w)} / ||b||_{L2(w)}."""
    return float(np.sqrt(np.sum(w * (a - b) ** 2) / np.sum(w * b * b)))


def savejson(path: str | Path, data: Any) -> None:
    """Atomically write formatted JSON with strict finite-number checking."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(
        json.dumps(data, indent=2, allow_nan=False, default=lambda x: x.tolist()) + "\n",
        encoding="utf-8",
    )
    tmp.replace(p)


__all__ = [
    "CKPT_DIR",
    "COMSOL_DIR",
    "CPP_DIR",
    "PI",
    "REF_DIR",
    "SUITE_DIR",
    "angles",
    "geom",
    "geom_3lobe",
    "geom_4lobe",
    "load",
    "modes",
    "params",
    "rel",
    "savejson",
    "shape",
    "source",
]
