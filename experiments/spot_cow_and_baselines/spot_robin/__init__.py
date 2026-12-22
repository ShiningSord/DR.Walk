"""3D Two-Layer Multi-Material Moving-Robin Spot Cow simultaneous inverse benchmark (App. D.3)."""

from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
ASSETS_DIR = PACKAGE_DIR / "assets"
DATA_DIR = PACKAGE_DIR / "data"

__all__ = ["ASSETS_DIR", "DATA_DIR", "PACKAGE_DIR"]
