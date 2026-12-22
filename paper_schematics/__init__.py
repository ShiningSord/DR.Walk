"""Publication-grade method schematic figure generators for DR.Walk (Figs. 2-5)."""

from __future__ import annotations

from pathlib import Path

SCHEMATICS_DIR = Path(__file__).resolve().parent
DEFAULT_OUT_DIR = SCHEMATICS_DIR / "outputs"

__all__ = ["DEFAULT_OUT_DIR", "SCHEMATICS_DIR"]
