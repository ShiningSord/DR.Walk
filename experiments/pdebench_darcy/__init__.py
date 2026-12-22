"""Phase 3: PDEBench 2D Darcy Inverse Recovery & Surrogate-Quality Ablations (Sec. 5.2, Fig. 7a-c, App. E.1)."""

from __future__ import annotations

from pathlib import Path

SUITE_DIR = Path(__file__).resolve().parent
METAL_DIR = SUITE_DIR / "metal"
ASSETS_DIR = SUITE_DIR / "assets"
REFERENCES_DIR = SUITE_DIR / "references"
REF_DIR = REFERENCES_DIR

__all__ = [
    "ASSETS_DIR",
    "METAL_DIR",
    "REFERENCES_DIR",
    "REF_DIR",
    "SUITE_DIR",
]
