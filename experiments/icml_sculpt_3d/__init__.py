"""Phase 1: 3D Four-Physics ICML Inverse Sculpting Benchmark.

Reproduces Fig. 1 (Teaser), Sec. 5.3 / Fig. 8a-b (360 s sculpting & prior spectrum),
Tab. 3 (App. D.1, dual-channel split ablation), and Tab. 4 / Fig. 10 (App. D.2,
360 s & 720 s sculpting breakdown).
"""

from __future__ import annotations

from pathlib import Path

EXPERIMENT_DIR = Path(__file__).resolve().parent
ASSETS_DIR = EXPERIMENT_DIR / "assets"
CONFIGS_DIR = EXPERIMENT_DIR / "configs"
CHECKPOINTS_DIR = EXPERIMENT_DIR / "checkpoints"

__all__ = [
    "EXPERIMENT_DIR",
    "ASSETS_DIR",
    "CONFIGS_DIR",
    "CHECKPOINTS_DIR",
]
