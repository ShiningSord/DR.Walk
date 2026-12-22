"""Phase 2: 2D COMSOL Moving-Boundary Gradient Verification (Sec. 5.1, Fig. 6a-b, App. C.2)."""

from __future__ import annotations

from pathlib import Path

SUITE_DIR = Path(__file__).resolve().parent
REFERENCES_DIR = SUITE_DIR / "references"
REF_DIR = REFERENCES_DIR
CHECKPOINTS_DIR = SUITE_DIR / "checkpoints"
CPP_DIR = SUITE_DIR / "cpp"
COMSOL_DIR = SUITE_DIR / "comsol"

__all__ = [
    "CHECKPOINTS_DIR",
    "COMSOL_DIR",
    "CPP_DIR",
    "REFERENCES_DIR",
    "REF_DIR",
    "SUITE_DIR",
]
