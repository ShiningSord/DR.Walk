"""3D NVIDIA V100 Copper Heatsink Moving-Robin Inverse Thermal Design (Sec. 5.4, App. E.2)."""

from pathlib import Path

SUITE_DIR = Path(__file__).resolve().parent
DATA_DIR = SUITE_DIR / "data"

__all__ = ["DATA_DIR", "SUITE_DIR"]
