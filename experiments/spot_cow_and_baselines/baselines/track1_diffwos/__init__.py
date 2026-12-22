"""Track 1: 3D Moving-Dirichlet Spot Cow comparison against DiffWoS (App. D.4, Fig. 12, Tab. 6)."""

from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
ASSETS_DIR = PACKAGE_DIR / "assets"
DATA_DIR = PACKAGE_DIR / "data"

__all__ = ["ASSETS_DIR", "DATA_DIR", "PACKAGE_DIR"]
