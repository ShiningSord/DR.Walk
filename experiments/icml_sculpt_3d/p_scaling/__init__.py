"""3D Mode-B parameter-dimension scaling benchmark (Fig. 8c, p in {126, 486, 1926, 7686})."""

from pathlib import Path

PSCALING_DIR = Path(__file__).resolve().parent
DATA_DIR = PSCALING_DIR / "data"
METAL_DIR = PSCALING_DIR / "metal"

__all__ = ["DATA_DIR", "METAL_DIR", "PSCALING_DIR"]
