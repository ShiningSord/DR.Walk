"""Real-Laboratory KTC 2023 Saline-Tank EIT Reconstruction (Sec. 5.4, App. E.3, Fig. 14, Tab. 10)."""

from __future__ import annotations

from pathlib import Path

SUITE_DIR = Path(__file__).resolve().parent
DATA_SUMMARY_PATH = SUITE_DIR / "data" / "ktc2023_summary.json"

__all__ = ["DATA_SUMMARY_PATH", "SUITE_DIR"]
