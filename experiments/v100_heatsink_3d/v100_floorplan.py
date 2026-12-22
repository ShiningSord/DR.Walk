"""Exact ATSIM3.5D V100 (GPUHBM) floorplan, power map, and thermal constants.

Exact physical specifications:
    - Active interposer footprint: 44.0 mm x 38.0 mm
    - Copper spreader footprint:   60.0 mm x 60.0 mm (centered on active layer)
    - GPU chiplet: 25.5 mm x 32.0 mm, 11 macros totaling 201.0 W
    - 4x HBM stacks: 7.56 mm x 11.49 mm each, 2 layers x 6.0 W = 12.0 W each (48.0 W total)
    - Total integrated power: 249.0 W
    - Copper conductivity: k_Cu = 400.0 W/(m*K)
    - Top convective HTC:  h_top = 2000.0 W/(m^2*K)
    - Ambient temperature: T_amb = 318.15 K (45.0 C)
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np


# Exact physical constants for the NVIDIA V100 CoWoS copper heatsink benchmark
K_CU: float = 400.0          # W/(m*K)
H_TOP: float = 2000.0        # W/(m^2*K)
T_AMB: float = 318.15        # K (45.0 deg C)
MU_TOP: float = H_TOP / K_CU  # 5.0 m^-1

ACTIVE_LX: float = 0.044     # 44.0 mm
ACTIVE_LY: float = 0.038     # 38.0 mm
SPREADER_LX: float = 0.060   # 60.0 mm
SPREADER_LY: float = 0.060   # 60.0 mm


@dataclass(frozen=True)
class PowerMacro:
    """Single rectangular power source block in global coordinates (meters)."""

    name: str
    chiplet: str
    x0: float
    y0: float
    length: float
    width: float
    power_w: float

    @property
    def x1(self) -> float:
        return self.x0 + self.length

    @property
    def y1(self) -> float:
        return self.y0 + self.width

    @property
    def area(self) -> float:
        return self.length * self.width

    @property
    def heat_flux(self) -> float:
        """Uniform surface heat flux q'' in W/m^2."""
        return self.power_w / self.area


# Embedded table matching the ATSIM3.5D GPUHBM benchmark (package.xml + flp/*.csv + power/*.csv).
# Coordinates are in Active Component local frame: x in [0, 0.044] m, y in [0, 0.038] m.
_GPU_ORIGIN = (0.00925, 0.003)
_GPU_LOCAL_MACROS: tuple[tuple[str, float, float, float, float, float], ...] = (
    ("Link1",    0.00025, 0.0001, 0.025, 0.0030,  5.0),
    ("SMG1",     0.00075, 0.0033, 0.024, 0.0026, 25.0),
    ("SMG2",     0.00075, 0.0061, 0.024, 0.0026, 25.0),
    ("L2Cache1", 0.00075, 0.0089, 0.024, 0.0028,  8.0),
    ("SMG3",     0.00075, 0.0119, 0.024, 0.0026, 25.0),
    ("SMG4",     0.00075, 0.0147, 0.024, 0.0026, 25.0),
    ("SMG5",     0.00075, 0.0175, 0.024, 0.0026, 25.0),
    ("L2Cache2", 0.00075, 0.0203, 0.024, 0.0028,  8.0),
    ("SMG6",     0.00075, 0.0233, 0.024, 0.0026, 25.0),
    ("SMG7",     0.00075, 0.0261, 0.024, 0.0026, 25.0),
    ("Link2",    0.00025, 0.0289, 0.025, 0.0030,  5.0),
)

_HBM_STACKS: tuple[tuple[str, float, float, float, float, float], ...] = (
    ("HBM1", 0.00150, 0.00300, 0.00756, 0.01149, 12.0),  # 6 W bot + 6 W top
    ("HBM2", 0.03494, 0.00300, 0.00756, 0.01149, 12.0),  # 6 W bot + 6 W top
    ("HBM3", 0.00150, 0.02351, 0.00756, 0.01149, 12.0),  # 6 W bot + 6 W top
    ("HBM4", 0.03494, 0.02351, 0.00756, 0.01149, 12.0),  # 6 W bot + 6 W top
)

# Chiplet outer outlines in Active Component frame (for visualization & active-region evaluation)
CHIPLET_BOXES_ACTIVE: dict[str, tuple[float, float, float, float]] = {
    "GPU":  (0.00925, 0.00300, 0.02550, 0.03200),
    "HBM1": (0.00150, 0.00300, 0.00756, 0.01149),
    "HBM2": (0.03494, 0.00300, 0.00756, 0.01149),
    "HBM3": (0.00150, 0.02351, 0.00756, 0.01149),
    "HBM4": (0.03494, 0.02351, 0.00756, 0.01149),
}


def get_v100_macros(
    lx: float = SPREADER_LX,
    ly: float = SPREADER_LY,
) -> list[PowerMacro]:
    """Return all 15 non-overlapping V100 heat-flux macros centered in [0, lx] x [0, ly]."""
    if lx < ACTIVE_LX - 1e-12 or ly < ACTIVE_LY - 1e-12:
        raise ValueError(f"Footprint ({lx}, {ly}) smaller than active layer ({ACTIVE_LX}, {ACTIVE_LY})")
    ox = 0.5 * (lx - ACTIVE_LX)
    oy = 0.5 * (ly - ACTIVE_LY)
    macros: list[PowerMacro] = []
    for name, mx, my, ml, mw, p in _GPU_LOCAL_MACROS:
        macros.append(
            PowerMacro(
                name=name,
                chiplet="GPU",
                x0=ox + _GPU_ORIGIN[0] + mx,
                y0=oy + _GPU_ORIGIN[1] + my,
                length=ml,
                width=mw,
                power_w=p,
            )
        )
    for name, hx, hy, hl, hw, p in _HBM_STACKS:
        macros.append(
            PowerMacro(
                name=name,
                chiplet=name,
                x0=ox + hx,
                y0=oy + hy,
                length=hl,
                width=hw,
                power_w=p,
            )
        )
    return macros


def get_chiplet_boxes(
    lx: float = SPREADER_LX,
    ly: float = SPREADER_LY,
) -> dict[str, tuple[float, float, float, float]]:
    """Return chiplet bounding boxes (x0, y0, length, width) in [0, lx] x [0, ly]."""
    ox = 0.5 * (lx - ACTIVE_LX)
    oy = 0.5 * (ly - ACTIVE_LY)
    return {
        name: (ox + x0, oy + y0, length, width)
        for name, (x0, y0, length, width) in CHIPLET_BOXES_ACTIVE.items()
    }


def parse_atsim_v100_dir(
    case_dir: Path,
    lx: float = SPREADER_LX,
    ly: float = SPREADER_LY,
) -> list[PowerMacro]:
    """Directly parse package.xml + flp/*.csv + power/*.csv from an ATSIM3.5D GPUHBM folder."""
    tree = ET.parse(Path(case_dir) / "package.xml")
    root = tree.getroot()
    active_comp = None
    for comp in root.findall("Component"):
        if comp.attrib.get("type") == "Active":
            active_comp = comp
            break
    if active_comp is None:
        raise RuntimeError("Active component not found in package.xml")

    geom = active_comp.find("Geometry")
    assert geom is not None
    act_lx = float(geom.attrib["Length"])
    act_ly = float(geom.attrib["Width"])
    ox = 0.5 * (lx - act_lx)
    oy = 0.5 * (ly - act_ly)

    parsed: list[PowerMacro] = []
    for chip in active_comp.findall("Chiplet"):
        cname = chip.attrib["name"]
        cgeom = chip.find("Geometry")
        assert cgeom is not None
        xy_str = cgeom.attrib["XYorigin"].strip("()")
        cx0, cy0 = (float(tok) for tok in xy_str.split(","))

        rect_accum: dict[tuple[float, float, float, float], tuple[str, float]] = {}
        for layer in chip.findall("Layer"):
            flp_el = layer.find("Floorplan")
            pwr_el = layer.find("Power")
            if flp_el is None or pwr_el is None:
                continue
            flp_path = (Path(case_dir) / flp_el.attrib["File"]).resolve()
            pwr_path = (Path(case_dir) / pwr_el.attrib["File"]).resolve()

            with open(pwr_path, "r", encoding="utf-8") as fh:
                rows = list(csv.reader(fh))
                p_map = {k.strip(): float(v.strip()) for k, v in zip(rows[0], rows[1])}

            with open(flp_path, "r", encoding="utf-8") as fh:
                reader = csv.DictReader(fh)
                for row in reader:
                    uname = row["UnitName"].strip()
                    mx = ox + cx0 + float(row["X"])
                    my = oy + cy0 + float(row["Y"])
                    ml = float(row["Length"])
                    mw = float(row["Width"])
                    pw = p_map[uname]
                    key = (round(mx, 10), round(my, 10), round(ml, 10), round(mw, 10))
                    if key in rect_accum:
                        _, prev_p = rect_accum[key]
                        rect_accum[key] = (cname, prev_p + pw)
                    else:
                        rect_accum[key] = (uname if cname == "GPU" else cname, pw)

        for (mx, my, ml, mw), (mname, pw) in rect_accum.items():
            parsed.append(
                PowerMacro(
                    name=mname,
                    chiplet=cname,
                    x0=mx,
                    y0=my,
                    length=ml,
                    width=mw,
                    power_w=pw,
                )
            )
    return parsed


def rasterize_heat_flux_exact(
    macros: list[PowerMacro],
    x_edges: np.ndarray,
    y_edges: np.ndarray,
) -> np.ndarray:
    """Area-exact cell-averaged heat flux q''(ix, iy) [W/m^2] on a rectilinear grid.

    Guarantees sum_{ix, iy} q''[ix, iy] * dx[ix] * dy[iy] == sum(m.power_w) to machine precision.
    """
    xe = np.asarray(x_edges, dtype=np.float64)
    ye = np.asarray(y_edges, dtype=np.float64)
    dx = np.diff(xe)
    dy = np.diff(ye)
    nx, ny = len(dx), len(dy)
    power_cell = np.zeros((nx, ny), dtype=np.float64)
    for m in macros:
        ox = np.maximum(0.0, np.minimum(xe[1:], m.x1) - np.maximum(xe[:-1], m.x0))
        oy = np.maximum(0.0, np.minimum(ye[1:], m.y1) - np.maximum(ye[:-1], m.y0))
        overlap_area = ox[:, None] * oy[None, :]
        power_cell += m.heat_flux * overlap_area
    cell_area = dx[:, None] * dy[None, :]
    return power_cell / cell_area


def eval_heat_flux_points(macros: list[PowerMacro], xy: np.ndarray) -> np.ndarray:
    """Pointwise exact heat flux q''(x, y) [W/m^2] at (N, 2) coordinates."""
    pts = np.atleast_2d(np.asarray(xy, dtype=np.float64))
    q = np.zeros(len(pts), dtype=np.float64)
    x, y = pts[:, 0], pts[:, 1]
    for m in macros:
        inside = (x >= m.x0) & (x <= m.x1) & (y >= m.y0) & (y <= m.y1)
        if np.any(inside):
            q[inside] += m.heat_flux
    return q


def active_region_mask(
    x: np.ndarray,
    y: np.ndarray,
    lx: float = SPREADER_LX,
    ly: float = SPREADER_LY,
    *,
    mode: str = "chiplets",
) -> np.ndarray:
    """Boolean mask selecting active chiplet footprint ('chiplets' or 'interposer')."""
    xx = np.asarray(x, dtype=np.float64)
    yy = np.asarray(y, dtype=np.float64)
    if mode == "interposer":
        ox = 0.5 * (lx - ACTIVE_LX)
        oy = 0.5 * (ly - ACTIVE_LY)
        return (xx >= ox) & (xx <= ox + ACTIVE_LX) & (yy >= oy) & (yy <= oy + ACTIVE_LY)
    if mode == "chiplets":
        mask = np.zeros(np.broadcast(xx, yy).shape, dtype=bool)
        for x0, y0, ml, mw in get_chiplet_boxes(lx, ly).values():
            mask |= (xx >= x0) & (xx <= x0 + ml) & (yy >= y0) & (yy <= y0 + mw)
        return mask
    raise ValueError(f"Unknown active_region_mask mode {mode!r}")


def verify_floorplan(macros: list[PowerMacro], lx: float, ly: float) -> dict[str, float]:
    """Assert exact power totals (GPU=201W, 4xHBM=48W, total=249W) and exact raster integral."""
    gpu_w = sum(m.power_w for m in macros if m.chiplet == "GPU")
    hbm_w = sum(m.power_w for m in macros if m.chiplet.startswith("HBM"))
    tot_w = sum(m.power_w for m in macros)
    assert abs(gpu_w - 201.0) < 1e-12, f"Expected GPU=201W, got {gpu_w}"
    assert abs(hbm_w - 48.0) < 1e-12, f"Expected 4xHBM=48W, got {hbm_w}"
    assert abs(tot_w - 249.0) < 1e-12, f"Expected Total=249W, got {tot_w}"

    xe = np.linspace(0.0, lx, 65)
    ye = np.linspace(0.0, ly, 65)
    q_grid = rasterize_heat_flux_exact(macros, xe, ye)
    dx = np.diff(xe)[:, None]
    dy = np.diff(ye)[None, :]
    int_w = float(np.sum(q_grid * dx * dy))
    assert abs(int_w - 249.0) < 1e-10, f"Raster power integral mismatch: {int_w}"
    return {
        "gpu_w": gpu_w,
        "hbm_w": hbm_w,
        "total_w": tot_w,
        "raster_integrated_w": int_w,
        "peak_flux_w_m2": max(m.heat_flux for m in macros),
    }
