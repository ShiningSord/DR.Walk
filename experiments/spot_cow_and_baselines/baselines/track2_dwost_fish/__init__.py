"""Track 2: 2D Insulating-Neumann Fish comparison against DWoSt (App. D.4, Fig. 12, Tab. 6)."""

from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
DATA_DIR = PACKAGE_DIR / "data"

__all__ = ["DATA_DIR", "PACKAGE_DIR"]
