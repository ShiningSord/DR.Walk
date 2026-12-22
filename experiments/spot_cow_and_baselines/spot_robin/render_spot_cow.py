"""Publication-grade Appendix D.3 figure renderer for 3D Two-Layer Spot Cow (Fig. 11a–b).

Generates TWO standalone full-width (6.75 in) vector PDF + 300-DPI PNG figures using
`drwalk.viz_style` from the locked lightweight data under `spot_robin/data/`:
  1. fig11a_spot_cow_showcase.{pdf,png}   (6.75 x 4.98 in)
  2. fig11b_spot_cow_refraction.{pdf,png} (6.75 x 2.60 in)
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import warnings

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_cache")

import matplotlib
matplotlib.use("Agg")
from matplotlib import colormaps
from matplotlib.backends.backend_agg import FigureCanvasAgg
import matplotlib.colors as mcolors
from matplotlib.figure import Figure
from matplotlib.image import imread
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import numpy as np

from drwalk.viz_style import (
    BASE_TEAL,
    INK,
    INK_SUB,
    OBSTACLE_FILL,
    OUR_BLUE,
    OUR_BLUE_LIGHT,
    OUR_BLUE_PALE,
    PHYS_SOURCE,
    RULE,
    WHITE,
    apply_drw_style,
    halo_effect,
)

PACKAGE_DIR = Path(__file__).resolve().parent
DATA_DIR = PACKAGE_DIR / "data"
TILES_DIR = DATA_DIR / "tiles"
DEFAULT_OUT_DIR = PACKAGE_DIR.parent / "outputs" / "figures"

CAM_ORIGIN = np.array([0.94, -2.84, 0.94], dtype=np.float64)
CAM_TARGET = np.array([-0.012, 0.0, 0.055], dtype=np.float64)
CAM_FOV = 24.0
BOX_CROP_U = (0.068, 0.922)
BOX_CROP_V = (0.090, 0.944)

HCOW_VMIN, HCOW_VMAX = 15.0, 36.0
HCOW_STOPS = [
    (15.0, (0.74, 0.79, 0.85)),
    (22.5, (0.86, 0.74, 0.63)),
    (30.0, (0.79, 0.50, 0.38)),
    (36.0, (0.66, 0.35, 0.25)),
]
CMAP_HCOW = mcolors.LinearSegmentedColormap.from_list(
    "drw_hcow_clay",
    [((h - HCOW_VMIN) / (HCOW_VMAX - HCOW_VMIN), rgb) for h, rgb in HCOW_STOPS],
)

K1_VMIN, K1_VMAX = 0.35, 1.05
K1_STOPS = [
    (0.35, (0.08, 0.30, 0.56)),
    (0.40, (0.12, 0.39, 0.68)),
    (0.54, (0.31, 0.57, 0.81)),
    (0.72, (0.63, 0.79, 0.92)),
    (1.00, (0.93, 0.94, 0.96)),
    (1.05, (0.96, 0.96, 0.97)),
]
CMAP_K1 = mcolors.LinearSegmentedColormap.from_list(
    "drw_k1_cobalt",
    [((k - K1_VMIN) / (K1_VMAX - K1_VMIN), rgb) for k, rgb in K1_STOPS],
)

ZOOM_X0, ZOOM_X1 = 0.055, 0.405
ZOOM_Z0, ZOOM_Z1 = -0.345, -0.205


def _add_axes_in(fig: Figure, rect: tuple[float, float, float, float]):
    fw, fh = fig.get_figwidth(), fig.get_figheight()
    return fig.add_axes((rect[0] / fw, rect[1] / fh, rect[2] / fw, rect[3] / fh))


def _by_label(entries: list[dict]) -> dict[str, dict]:
    return {str(e["label"]): e for e in entries}


def _project_world_to_pixel(pts: np.ndarray, size: int) -> np.ndarray:
    fwd = CAM_TARGET - CAM_ORIGIN
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, np.array([0.0, 0.0, 1.0], dtype=np.float64))
    right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    f = 1.0 / np.tan(np.radians(CAM_FOV) / 2.0)

    rel = pts - CAM_ORIGIN[None, :]
    z = rel @ fwd
    x = (rel @ right) * f / z
    y = (rel @ up) * f / z
    u = 0.5 * (x + 1.0) * float(size)
    v = 0.5 * (1.0 - y) * float(size)
    return np.stack([u, v], axis=-1)


def _overlay_obs_box_wireframe(
    ax,
    size: int,
    box_lo: tuple[float, float, float],
    box_hi: tuple[float, float, float],
    z_int: float,
    *,
    label_faces: bool = False,
) -> None:
    x0, y0, z0 = box_lo
    x1, y1, z1 = box_hi
    zi = z_int

    def _px(pt: tuple[float, float, float]) -> tuple[float, float]:
        uv = _project_world_to_pixel(np.array([pt], dtype=np.float64), size=size)[0]
        return float(uv[0]), float(uv[1])

    silhouette_edges = [
        ((x0, y0, z0), (x1, y0, z0)),
        ((x1, y0, z0), (x1, y1, z0)),
        ((x1, y1, z0), (x1, y1, z1)),
        ((x1, y1, z1), (x0, y1, z1)),
        ((x0, y1, z1), (x0, y0, z1)),
        ((x0, y0, z1), (x0, y0, z0)),
    ]
    for a, b in silhouette_edges:
        pa, pb = _px(a), _px(b)
        ax.plot([pa[0], pb[0]], [pa[1], pb[1]], color=INK, lw=0.65, solid_capstyle="round", zorder=5)

    inner_edges = [
        ((x1, y0, z1), (x1, y0, z0)),
        ((x1, y0, z1), (x0, y0, z1)),
        ((x1, y0, z1), (x1, y1, z1)),
    ]
    for a, b in inner_edges:
        pa, pb = _px(a), _px(b)
        ax.plot([pa[0], pb[0]], [pa[1], pb[1]], color=INK, lw=0.65, alpha=0.48, solid_capstyle="round", zorder=5)
        ax.plot([pa[0], pb[0]], [pa[1], pb[1]], color=WHITE, lw=0.30, alpha=0.55, solid_capstyle="round", zorder=6)

    for a, b in (((x0, y0, zi), (x1, y0, zi)), ((x1, y0, zi), (x1, y1, zi))):
        pa, pb = _px(a), _px(b)
        ax.plot([pa[0], pb[0]], [pa[1], pb[1]], color=INK, lw=1.15, ls=(0, (2.6, 1.8)), zorder=7)
        ax.plot([pa[0], pb[0]], [pa[1], pb[1]], color="#67E8F9", lw=0.65, ls=(0, (2.6, 1.8)), zorder=8)

    if label_faces:
        pill_kw = dict(boxstyle="round,pad=0.10", facecolor=(0.06, 0.09, 0.16, 0.72), edgecolor="none")
        p_zp = _px((x0 + 0.26 * (x1 - x0), y0 + 0.65 * (y1 - y0), z1))
        p_ym = _px((x0 + 0.22 * (x1 - x0), y0, z0 + 0.76 * (z1 - z0)))
        p_xp = _px((x1, y0 + 0.60 * (y1 - y0), z0 + 0.76 * (z1 - z0)))
        for pt, txt in ((p_zp, r"$+Z$"), (p_ym, r"$-Y$"), (p_xp, r"$+X$")):
            ax.text(pt[0], pt[1], txt, ha="center", va="center", fontsize=8.2, fontweight="bold",
                    color=WHITE, bbox=pill_kw, zorder=9)


def _interp2_rect(x_grid: np.ndarray, z_grid: np.ndarray, field: np.ndarray, x: float, z: float) -> float:
    if x < x_grid[0] or x > x_grid[-1] or z < z_grid[0] or z > z_grid[-1]:
        return float("nan")
    ix = max(0, min(int(np.searchsorted(x_grid, x) - 1), len(x_grid) - 2))
    iz = max(0, min(int(np.searchsorted(z_grid, z) - 1), len(z_grid) - 2))
    tx = (x - x_grid[ix]) / (x_grid[ix + 1] - x_grid[ix])
    tz = (z - z_grid[iz]) / (z_grid[iz + 1] - z_grid[iz])
    f00, f10 = field[ix, iz], field[ix + 1, iz]
    f01, f11 = field[ix, iz + 1], field[ix + 1, iz + 1]
    if not (np.isfinite(f00) and np.isfinite(f10) and np.isfinite(f01) and np.isfinite(f11)):
        return float("nan")
    return float((1 - tx) * (1 - tz) * f00 + tx * (1 - tz) * f10 + (1 - tx) * tz * f01 + tx * tz * f11)


def _sample_inside(x_grid: np.ndarray, z_all: np.ndarray, inside_f: np.ndarray, x: float, z: float) -> bool:
    v = _interp2_rect(x_grid, z_all, inside_f, x, z)
    return (not np.isfinite(v)) or (v > 0.35)


def _trace_streamline_one_dir(
    x_start: float,
    z_start: float,
    direction: float,
    *,
    x_grid: np.ndarray,
    z_all: np.ndarray,
    z0: np.ndarray,
    z1: np.ndarray,
    z_int: float,
    qx0: np.ndarray,
    qz0: np.ndarray,
    qx1: np.ndarray,
    qz1: np.ndarray,
    inside_f: np.ndarray,
    start_layer: int,
    ds: float = 0.0022,
    max_steps: int = 360,
    bounds: tuple[float, float, float, float] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    bx0, bx1, bz0, bz1 = bounds if bounds is not None else (
        float(x_grid[0]), float(x_grid[-1]), float(z0[0]), float(z1[-1])
    )
    xs, zs = [float(x_start)], [float(z_start)]
    x_cur, z_cur = float(x_start), float(z_start)
    layer = int(start_layer)

    def _vel(px: float, pz: float, lyr: int) -> tuple[float, float] | None:
        if lyr == 0:
            zc = min(pz, float(z0[-2])) if pz > z0[-2] else min(pz, z_int)
            qx = _interp2_rect(x_grid, z0, qx0, px, zc)
            qz = _interp2_rect(x_grid, z0, qz0, px, zc)
        else:
            zc = max(pz, float(z1[1])) if pz < z1[1] else max(pz, z_int)
            qx = _interp2_rect(x_grid, z1, qx1, px, zc)
            qz = _interp2_rect(x_grid, z1, qz1, px, zc)
        if not (np.isfinite(qx) and np.isfinite(qz)):
            return None
        mag = float(np.hypot(qx, qz))
        if mag < 1e-4:
            return None
        return (direction * qx / mag, direction * qz / mag)

    for _ in range(max_steps):
        k1 = _vel(x_cur, z_cur, layer)
        if k1 is None:
            break
        k2 = _vel(x_cur + 0.5 * ds * k1[0], z_cur + 0.5 * ds * k1[1], layer) or k1
        k3 = _vel(x_cur + 0.5 * ds * k2[0], z_cur + 0.5 * ds * k2[1], layer) or k2
        k4 = _vel(x_cur + ds * k3[0], z_cur + ds * k3[1], layer) or k3

        vx = (k1[0] + 2.0 * k2[0] + 2.0 * k3[0] + k4[0]) / 6.0
        vz = (k1[1] + 2.0 * k2[1] + 2.0 * k3[1] + k4[1]) / 6.0
        nx, nz = x_cur + ds * vx, z_cur + ds * vz

        crossed = (layer == 0 and nz > z_int and vz > 0.0) or (layer == 1 and nz < z_int and vz < 0.0)
        if crossed:
            frac = (z_int - z_cur) / (nz - z_cur)
            xc = x_cur + frac * (nx - x_cur)
            if bx0 <= xc <= bx1 and not _sample_inside(x_grid, z_all, inside_f, xc, z_int):
                xs.append(xc)
                zs.append(z_int)
                x_cur, z_cur = xc, z_int
                layer = 1 - layer
                continue
            break

        if nx < bx0 or nx > bx1 or nz < bz0 or nz > bz1:
            t_max = 1.0
            if nx < bx0 and (nx - x_cur) < -1e-12:
                t_max = min(t_max, (bx0 - x_cur) / (nx - x_cur))
            elif nx > bx1 and (nx - x_cur) > 1e-12:
                t_max = min(t_max, (bx1 - x_cur) / (nx - x_cur))
            if nz < bz0 and (nz - z_cur) < -1e-12:
                t_max = min(t_max, (bz0 - z_cur) / (nz - z_cur))
            elif nz > bz1 and (nz - z_cur) > 1e-12:
                t_max = min(t_max, (bz1 - z_cur) / (nz - z_cur))
            if t_max > 0.05:
                xs.append(x_cur + t_max * (nx - x_cur))
                zs.append(z_cur + t_max * (nz - z_cur))
            break

        if _sample_inside(x_grid, z_all, inside_f, nx, nz):
            break

        xs.append(nx)
        zs.append(nz)
        x_cur, z_cur = nx, nz

    return np.asarray(xs, dtype=np.float64), np.asarray(zs, dtype=np.float64)


def _trace_interface_streamline(
    x_seed: float,
    *,
    x_grid: np.ndarray,
    z_all: np.ndarray,
    z0: np.ndarray,
    z1: np.ndarray,
    z_int: float,
    qx0: np.ndarray,
    qz0: np.ndarray,
    qx1: np.ndarray,
    qz1: np.ndarray,
    inside_f: np.ndarray,
    ds: float = 0.0020,
    max_steps: int = 320,
    bounds: tuple[float, float, float, float] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    qz_check = _interp2_rect(x_grid, z0, qz0, x_seed, float(z0[-2]))
    if not np.isfinite(qz_check):
        return np.array([]), np.array([])
    down_dir = 1.0 if qz_check < 0.0 else -1.0
    up_dir = -down_dir

    xu, zu = _trace_streamline_one_dir(
        x_seed, z_int, up_dir,
        x_grid=x_grid, z_all=z_all, z0=z0, z1=z1, z_int=z_int,
        qx0=qx0, qz0=qz0, qx1=qx1, qz1=qz1, inside_f=inside_f,
        start_layer=1, ds=ds, max_steps=max_steps, bounds=bounds,
    )
    xd, zd = _trace_streamline_one_dir(
        x_seed, z_int, down_dir,
        x_grid=x_grid, z_all=z_all, z0=z0, z1=z1, z_int=z_int,
        qx0=qx0, qz0=qz0, qx1=qx1, qz1=qz1, inside_f=inside_f,
        start_layer=0, ds=ds, max_steps=max_steps, bounds=bounds,
    )
    if down_dir > 0.0:
        return np.concatenate([xu[::-1], xd[1:]]), np.concatenate([zu[::-1], zd[1:]])
    return np.concatenate([xd[::-1], xu[1:]]), np.concatenate([zd[::-1], zu[1:]])


def _measured_refraction_ratio(xz: dict[str, np.ndarray], prefix: str, h: float = 0.010) -> float:
    x = xz["x_coords"]
    z0, z1 = xz["z0_coords"], xz["z1_coords"]
    z_int = float(xz["z_int"])
    par = xz[f"{prefix}_params"]
    cx, cy, rc = float(par[1]), float(par[2]), float(par[3])
    hw = float(np.sqrt(max(0.0, rc * rc - cy * cy)))
    u0 = xz[f"{prefix}_u0"].astype(np.float64)
    u1 = xz[f"{prefix}_u1"].astype(np.float64)
    u_int = xz[f"{prefix}_u_int"].astype(np.float64)
    u_m = np.array([np.interp(z_int - h, z0, u0[i]) for i in range(len(x))], dtype=np.float64)
    u_p = np.array([np.interp(z_int + h, z1, u1[i]) for i in range(len(x))], dtype=np.float64)
    dm = (u_int - u_m) / h
    dp = (u_p - u_int) / h
    sf = (np.abs(x - cx) > hw + 0.02) & (np.abs(x) < 0.39) & (dp > 0.4) & np.isfinite(dm) & np.isfinite(dp)
    return float(np.sum(dm[sf] * dp[sf]) / np.sum(dp[sf] ** 2))


def _dilate_fill_nan(arr: np.ndarray, iters: int = 3) -> np.ndarray:
    out = arr.astype(np.float64, copy=True)
    for _ in range(iters):
        nan_m = ~np.isfinite(out)
        if not np.any(nan_m):
            break
        acc = np.zeros_like(out)
        cnt = np.zeros_like(out)
        for dx, dz in ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)):
            shifted = np.roll(np.roll(out, dx, axis=0), dz, axis=1)
            valid = np.isfinite(shifted)
            if dx == 1:
                valid[0, :] = False
            elif dx == -1:
                valid[-1, :] = False
            if dz == 1:
                valid[:, 0] = False
            elif dz == -1:
                valid[:, -1] = False
            acc[valid] += shifted[valid]
            cnt[valid] += 1.0
        fill = nan_m & (cnt > 0.0)
        if not np.any(fill):
            break
        out[fill] = acc[fill] / cnt[fill]
    return out


def _draw_streamline(
    ax,
    xs: np.ndarray,
    zs: np.ndarray,
    *,
    color: str = "#67E8F9",
    lw: float = 0.72,
    alpha: float = 0.94,
    arrow_frac: float | None = 0.45,
    arrow_scale: float = 4.6,
    zorder: float = 5.0,
) -> None:
    if len(xs) < 4:
        return
    ax.plot(xs, zs, color="#0B1220", lw=lw + 0.55, alpha=0.45 * alpha, solid_capstyle="round", zorder=zorder - 0.2)
    ax.plot(xs, zs, color=color, lw=lw, alpha=alpha, solid_capstyle="round", zorder=zorder)
    if arrow_frac is not None:
        idx = int(np.clip(round(arrow_frac * (len(xs) - 1)), 1, len(xs) - 2))
        ax.annotate(
            "",
            xy=(xs[idx + 1], zs[idx + 1]),
            xytext=(xs[idx - 1], zs[idx - 1]),
            arrowprops=dict(
                arrowstyle="-|>", color=color, lw=lw * 0.85,
                mutation_scale=arrow_scale, shrinkA=0.0, shrinkB=0.0,
            ),
            zorder=zorder + 0.2,
        )


def _fmt_sci_tex(val: float, *, bold: bool = False) -> str:
    if val <= 0.0:
        return "0"
    exp = int(np.floor(np.log10(abs(val))))
    mant = val / (10.0 ** exp)
    inner = rf"{mant:.2f}\!\times\!10^{{{exp}}}"
    return rf"$\mathbf{{{inner}}}$" if bold else rf"${inner}$"


def build_showcase_figure(
    metrics: dict,
    tiles_dir: Path = TILES_DIR,
    *,
    verify_locked: bool = True,
) -> Figure:
    """Build Fig. 11a: 6-column 3D cutaway + outer-box showcase and 4 convergence panels."""
    apply_drw_style(schematic=False)
    matplotlib.rcParams["font.sans-serif"] = ["Arial", "Helvetica", "DejaVu Sans"]

    phys = metrics["physics"]
    gt_p = phys["gt_params"]
    init_p = phys["init_params"]
    box_lo = tuple(float(v) for v in phys["box_lo"])
    box_hi = tuple(float(v) for v in phys["box_hi"])
    z_int = float(phys["z_int"])

    bs = metrics["blind_scores"]
    init_rec = bs["init"]
    rw_map = _by_label(bs["reswost_l4"])
    van_map = _by_label(bs["vanilla_l4"])
    ceil_map = _by_label(bs["reswost_l4_ceiling"])

    r_early = rw_map["reswost_l4_002"]
    r_mid = rw_map["reswost_l4_004"]
    r100 = rw_map["reswost_l4_100"]
    v100 = van_map["vanilla_l4_100"]
    c725 = (
        ceil_map.get("reswost_l4_ceiling")
        or ceil_map.get("reswost_l4_ceiling_ceiling")
        or bs["reswost_l4_ceiling"][-1]
    )

    ratio_360 = float(v100["loss_cv"]["unbiased"]) / max(float(r100["loss_cv"]["unbiased"]), 1e-30)
    if verify_locked:
        assert abs(ratio_360 - 44.70) < 0.1
        assert abs(float(r100["iou_128"]) - 0.8626) < 2e-4
        assert abs(float(v100["iou_128"]) - 0.7074) < 2e-4
        assert abs(float(c725["iou_128"]) - 0.8681) < 2e-4

    t_early = float(r_early["checkpoint"]["elapsed_s"])
    t_mid = float(r_mid["checkpoint"]["elapsed_s"])
    t_rw_end = float(r100["checkpoint"]["elapsed_s"])
    t_van_end = float(v100["checkpoint"]["elapsed_s"])
    t_ceil_end = float(c725["checkpoint"]["elapsed_s"])

    tr_van = metrics["runs"]["vanilla_l4"]["trace"]
    tr_rw = metrics["runs"]["reswost_l4"]["trace"]
    tr_ceil = metrics["runs"]["reswost_l4_ceiling"]["trace"]

    def _trace(tr: dict, key: str, prepend_t0: bool = True, prev: tuple[float, float] | None = None):
        ts = [float(x) for x in tr["elapsed_s"]]
        ys = [float(y) for y in tr[key]]
        if prepend_t0:
            ts, ys = [0.0] + ts, [float(init_p[key])] + ys
        elif prev is not None:
            ts, ys = [prev[0]] + ts, [prev[1]] + ys
        return np.asarray(ts, dtype=np.float64), np.asarray(ys, dtype=np.float64)

    t_van, q_van = _trace(tr_van, "q_cyl")
    t_rw, q_rw = _trace(tr_rw, "q_cyl")
    t_cl, q_cl = _trace(tr_ceil, "q_cyl", prepend_t0=False, prev=(t_rw[-1], q_rw[-1]))
    _, r_van = _trace(tr_van, "cyl_r")
    _, r_rw = _trace(tr_rw, "cyl_r")
    _, r_cl = _trace(tr_ceil, "cyl_r", prepend_t0=False, prev=(t_rw[-1], r_rw[-1]))
    _, k1_van = _trace(tr_van, "k1")
    _, k1_rw = _trace(tr_rw, "k1")
    _, k1_cl = _trace(tr_ceil, "k1", prepend_t0=False, prev=(t_rw[-1], k1_rw[-1]))
    _, h_van = _trace(tr_van, "h_cow")
    _, h_rw = _trace(tr_rw, "h_cow")
    _, h_cl = _trace(tr_ceil, "h_cow", prepend_t0=False, prev=(t_rw[-1], h_rw[-1]))

    t_van_cp = np.array([e["checkpoint"]["elapsed_s"] for e in bs["vanilla_l4"]], dtype=np.float64)
    l_van_cp = np.array([e["loss_cv"]["unbiased"] for e in bs["vanilla_l4"]], dtype=np.float64)
    iou_van_cp = np.array([e["iou_128"] for e in bs["vanilla_l4"]], dtype=np.float64)

    t_rw_cp = np.array([e["checkpoint"]["elapsed_s"] for e in bs["reswost_l4"]], dtype=np.float64)
    l_rw_cp = np.array([e["loss_cv"]["unbiased"] for e in bs["reswost_l4"]], dtype=np.float64)
    iou_rw_cp = np.array([e["iou_128"] for e in bs["reswost_l4"]], dtype=np.float64)

    t_cl_cp = np.array([t_rw_cp[-1]] + [e["checkpoint"]["elapsed_s"] for e in bs["reswost_l4_ceiling"]], dtype=np.float64)
    l_cl_cp = np.array([l_rw_cp[-1]] + [e["loss_cv"]["unbiased"] for e in bs["reswost_l4_ceiling"]], dtype=np.float64)
    iou_cl_cp = np.array([iou_rw_cp[-1]] + [e["iou_128"] for e in bs["reswost_l4_ceiling"]], dtype=np.float64)

    tags = ("init", "early", "mid", "drw360", "van360", "gt")
    cutaways = {t: imread(tiles_dir / f"cutaway_{t}.png")[..., :3] for t in tags}
    obs_boxes = {t: imread(tiles_dir / f"obsbox_{t}.png")[..., :3] for t in tags}

    fw, fh = 6.75, 4.98
    fig = Figure(figsize=(fw, fh), dpi=300, facecolor=WHITE)
    FigureCanvasAgg(fig)

    x_start, tile_sz, gap_x, group_gap = 0.250, 0.830, 0.165, 0.220
    col_xs = [
        x_start + 0 * (tile_sz + gap_x),
        x_start + 1 * (tile_sz + gap_x),
        x_start + 2 * (tile_sz + gap_x),
        x_start + 3 * (tile_sz + gap_x),
        x_start + 4 * (tile_sz + gap_x) + group_gap - gap_x,
        x_start + 5 * (tile_sz + gap_x) + group_gap - gap_x,
    ]
    y_row1, y_row2 = 3.755, 2.195

    hdr_y = 4.790 / fh
    eq_x0, eq_x1 = col_xs[0] / fw, (col_xs[3] + tile_sz) / fw
    fig.lines.append(Line2D([eq_x0, eq_x1], [hdr_y, hdr_y], transform=fig.transFigure, color=INK, lw=0.75))
    fig.text(
        0.5 * (eq_x0 + eq_x1), 4.822 / fh,
        r"DR.Walk simultaneous 4-target inversion ($0 \to 360\,\mathrm{s}$, shape-blind)",
        ha="center", va="bottom", fontsize=9.2, fontweight="bold", color=OUR_BLUE,
    )

    rt_x0, rt_x1 = col_xs[4] / fw, (col_xs[5] + tile_sz) / fw
    fig.lines.append(Line2D([rt_x0, rt_x1], [hdr_y, hdr_y], transform=fig.transFigure, color=INK, lw=0.75))
    fig.text(
        0.5 * (rt_x0 + rt_x1), 4.822 / fh,
        "Equal-clock (360 s) · Target",
        ha="center", va="bottom", fontsize=9.2, fontweight="bold", color=INK,
    )

    div_x = 0.5 * (col_xs[3] + tile_sz + col_xs[4]) / fw
    fig.lines.append(Line2D([div_x, div_x], [3.43 / fh, 4.76 / fh], transform=fig.transFigure, color=RULE, lw=0.80, ls="--"))
    fig.lines.append(Line2D([div_x, div_x], [1.99 / fh, 3.07 / fh], transform=fig.transFigure, color=RULE, lw=0.80, ls="--"))

    fig.text(0.125 / fw, (y_row1 + 0.5 * tile_sz) / fh, "3D Two-Layer Scene",
             ha="center", va="center", rotation=90, fontsize=9.0, fontweight="bold", color=INK)
    fig.text(0.125 / fw, (y_row2 + 0.5 * tile_sz) / fh, r"Outer-Box $u|_{\partial\mathrm{box}}$",
             ha="center", va="center", rotation=90, fontsize=9.0, fontweight="bold", color=INK)

    def _r1_cap(rec: dict | None, is_gt: bool = False) -> str:
        if is_gt:
            return r"IoU 1.000·$k_1\!=\!0.40$" + "\n" + r"$q\!=\!115$ · $h\!=\!30$"
        assert rec is not None
        sp = rec["scene_params"]
        iou = float(rec["iou_128"])
        k1_s = f"{sp['k1']:.3f}" if sp["k1"] < 0.5 else f"{sp['k1']:.2f}"
        return rf"IoU {iou:.3f}·$k_1\!=\!{k1_s}$" + "\n" + rf"$q\!=\!{sp['q_cyl']:.1f}$ · $h\!=\!{sp['h_cow']:.1f}$"

    col_specs = [
        ("init",   "Init (0 s)",               _r1_cap(init_rec),   r"$\mathcal{J}\!=\!$" + _fmt_sci_tex(float(init_rec["loss_cv"]["unbiased"])),   None,      INK,       INK_SUB,   True),
        ("early",  f"Early ({t_early:.0f} s)", _r1_cap(r_early),    r"$\mathcal{J}\!=\!$" + _fmt_sci_tex(float(r_early["loss_cv"]["unbiased"])),    None,      INK,       INK_SUB,   False),
        ("mid",    f"Mid ({t_mid:.0f} s)",     _r1_cap(r_mid),      r"$\mathcal{J}\!=\!$" + _fmt_sci_tex(float(r_mid["loss_cv"]["unbiased"])),      None,      INK,       INK_SUB,   False),
        ("drw360", "DR.Walk (360 s)",          _r1_cap(r100),       _fmt_sci_tex(float(r100["loss_cv"]["unbiased"]), bold=True) + f" ({ratio_360:.1f}×↓)", OUR_BLUE,  OUR_BLUE,  OUR_BLUE,  False),
        ("van360", "Ours w/o prior",           _r1_cap(v100),       r"$\mathcal{J}\!=\!$" + _fmt_sci_tex(float(v100["loss_cv"]["unbiased"])),       BASE_TEAL, BASE_TEAL, BASE_TEAL, False),
        ("gt",     "Ground Truth",             _r1_cap(None, True), r"Target $u_{\mathrm{ref}}$",                  INK,       INK,       INK,       False),
    ]

    for x, (tag, title, sub1, sub2, bcol, tcol, s2col, lbl_faces) in zip(col_xs, col_specs):
        is_hero = (tag == "drw360")
        is_base = (tag == "van360")
        lw = 1.45 if is_hero else (1.15 if is_base else 0.75)

        ax1 = _add_axes_in(fig, (x, y_row1, tile_sz, tile_sz))
        img1 = cutaways[tag]
        h1, w1, _ = img1.shape
        ax1.imshow(img1, interpolation="bilinear", zorder=1)
        ax1.set_xlim(w1 * BOX_CROP_U[0], w1 * BOX_CROP_U[1])
        ax1.set_ylim(h1 * BOX_CROP_V[1], h1 * BOX_CROP_V[0])
        ax1.set_aspect("equal", adjustable="box")
        ax1.set_xticks([])
        ax1.set_yticks([])
        for sp in ax1.spines.values():
            if bcol is not None:
                sp.set_visible(True)
                sp.set_edgecolor(bcol)
                sp.set_linewidth(lw)
            else:
                sp.set_visible(False)

        cx_fig = (x + 0.5 * tile_sz) / fw
        fig.text(cx_fig, (y_row1 + tile_sz + 0.028) / fh, title,
                 ha="center", va="bottom", fontsize=9.0, fontweight="bold", color=tcol)
        fig.text(cx_fig, (y_row1 - 0.025) / fh, sub1,
                 ha="center", va="top", fontsize=8.2, fontweight="bold" if is_hero else "normal",
                 color=OUR_BLUE if is_hero else (BASE_TEAL if is_base else INK_SUB), linespacing=1.14)

        ax2 = _add_axes_in(fig, (x, y_row2, tile_sz, tile_sz))
        img2 = obs_boxes[tag]
        h2, w2, _ = img2.shape
        ax2.imshow(img2, interpolation="bilinear", zorder=1)
        _overlay_obs_box_wireframe(ax2, size=w2, box_lo=box_lo, box_hi=box_hi, z_int=z_int, label_faces=lbl_faces)
        ax2.set_xlim(w2 * BOX_CROP_U[0], w2 * BOX_CROP_U[1])
        ax2.set_ylim(h2 * BOX_CROP_V[1], h2 * BOX_CROP_V[0])
        ax2.set_aspect("equal", adjustable="box")
        ax2.set_xticks([])
        ax2.set_yticks([])
        for sp in ax2.spines.values():
            if bcol is not None:
                sp.set_visible(True)
                sp.set_edgecolor(bcol)
                sp.set_linewidth(lw)
            else:
                sp.set_visible(False)

        fig.text(cx_fig, (y_row2 - 0.028) / fh, sub2, ha="center", va="top", fontsize=8.2,
                 fontweight="bold" if (is_hero or is_base) else "normal", color=s2col)

    cb_y, cb_h, cb_w = 3.265, 0.070, 1.80
    cb_h_x = 1.24
    fig.text((cb_h_x - 0.06) / fw, (cb_y + 0.5 * cb_h) / fh, r"Cow Robin $h_{\mathrm{cow}}$",
             ha="right", va="center", fontsize=8.6, fontweight="bold", color=INK)
    ax_cb_h = _add_axes_in(fig, (cb_h_x, cb_y, cb_w, cb_h))
    sm_h = matplotlib.cm.ScalarMappable(norm=mcolors.Normalize(vmin=HCOW_VMIN, vmax=HCOW_VMAX), cmap=CMAP_HCOW)
    cb_h_obj = fig.colorbar(sm_h, cax=ax_cb_h, orientation="horizontal")
    cb_h_obj.set_ticks([15.0, 22.5, 30.0, 36.0])
    cb_h_obj.set_ticklabels(["15 (Init)", "22.5", "30 (GT)", "36"])
    cb_h_obj.ax.tick_params(labelsize=8.2, length=2.0, width=0.55, pad=1.4, color=INK)
    cb_h_obj.outline.set_edgecolor(INK)
    cb_h_obj.outline.set_linewidth(0.55)

    cb_k_x = 4.24
    fig.text((cb_k_x - 0.06) / fw, (cb_y + 0.5 * cb_h) / fh, r"Baseplate $k_1$",
             ha="right", va="center", fontsize=8.6, fontweight="bold", color=INK)
    ax_cb_k = _add_axes_in(fig, (cb_k_x, cb_y, cb_w, cb_h))
    sm_k = matplotlib.cm.ScalarMappable(norm=mcolors.Normalize(vmin=K1_VMIN, vmax=K1_VMAX), cmap=CMAP_K1)
    cb_k_obj = fig.colorbar(sm_k, cax=ax_cb_k, orientation="horizontal")
    cb_k_obj.set_ticks([0.40, 0.60, 0.80, 1.00])
    cb_k_obj.set_ticklabels(["0.40 (GT)", "0.60", "0.80", "1.00 (Init)"])
    cb_k_obj.ax.tick_params(labelsize=8.2, length=2.0, width=0.55, pad=1.4, color=INK)
    cb_k_obj.outline.set_edgecolor(INK)
    cb_k_obj.outline.set_linewidth(0.55)

    cb_x = col_xs[-1] + tile_sz + 0.072
    ax_cb = _add_axes_in(fig, (cb_x, y_row2 + 0.04, 0.082, tile_sz - 0.08))
    sm = matplotlib.cm.ScalarMappable(norm=mcolors.Normalize(vmin=0.02, vmax=1.20), cmap=colormaps["inferno"])
    cb = fig.colorbar(sm, cax=ax_cb)
    cb.set_ticks([0.2, 0.6, 1.0])
    cb.ax.tick_params(labelsize=8.3, length=2.0, width=0.55, pad=1.6, color=INK)
    cb.outline.set_edgecolor(INK)
    cb.outline.set_linewidth(0.55)
    cb.set_label(r"$u|_{\partial\mathrm{box}}$", fontsize=9.0, labelpad=2.0, color=INK)

    fig.lines.append(Line2D([0.015, 0.985], [1.970 / fh, 1.970 / fh], transform=fig.transFigure, color=RULE, lw=0.80))

    leg_handles = [
        Line2D([0], [0], color=OUR_BLUE, lw=1.65, label="DR.Walk (0–360 s)"),
        Line2D([0], [0], color=OUR_BLUE, lw=1.35, ls="--", label="DR.Walk ceiling (360–720 s)"),
        Line2D([0], [0], color=BASE_TEAL, lw=1.45, label="Ours w/o prior (0–360 s)"),
        Line2D([0], [0], color=INK, lw=1.00, ls="--", label="Ground Truth"),
    ]
    fig.legend(handles=leg_handles, loc="center", bbox_to_anchor=(0.50, 1.855 / fh), ncol=4,
               frameon=False, fontsize=8.5, handlelength=1.45, handletextpad=0.38, columnspacing=0.95)

    y3_lo, y3_hi = 0.35, 1.58
    y3_h = y3_hi - y3_lo
    stack_gap = 0.11
    sub_h = 0.5 * (y3_h - stack_gap)
    title_y3 = 1.635 / fh
    x_a, w_a = 0.50, 1.13
    x_b, w_b = 2.17, 1.13
    x_c, w_c = 3.84, 1.13
    x_d, w_d = 5.54, 1.15

    def _style_ts_ax(ax, *, show_x: bool = True):
        ax.set_xlim(-18, 755)
        ax.set_xticks([0, 360, 720])
        ax.axvline(360.0, color=RULE, ls="--", lw=0.75, zorder=1)
        ax.grid(axis="y", color=RULE, lw=0.40, alpha=0.75, zorder=0)
        ax.tick_params(labelsize=8.2, length=2.2, width=0.60, pad=1.8)
        if show_x:
            ax.set_xlabel("Time (s)", fontsize=8.7, labelpad=1.8)
        else:
            ax.set_xticklabels([])
            ax.tick_params(axis="x", length=0)

    # Panel (a)
    ax_q = _add_axes_in(fig, (x_a, y3_lo + sub_h + stack_gap, w_a, sub_h))
    ax_q.axhline(gt_p["q_cyl"], color=INK, ls="--", lw=0.85, zorder=2)
    ax_q.plot(t_van, q_van, color=BASE_TEAL, lw=1.30, zorder=4)
    ax_q.plot(t_rw, q_rw, color=OUR_BLUE, lw=1.55, zorder=5)
    ax_q.plot(t_cl, q_cl, color=OUR_BLUE, lw=1.30, ls="--", zorder=5)
    ax_q.plot(t_van_end, v100["scene_params"]["q_cyl"], "s", color=BASE_TEAL, ms=2.8, zorder=6)
    ax_q.plot(t_rw_end, r100["scene_params"]["q_cyl"], "o", color=OUR_BLUE, ms=2.8, zorder=6)
    ax_q.plot(t_ceil_end, c725["scene_params"]["q_cyl"], "o", color=OUR_BLUE, ms=3.0, zorder=6)
    ax_q.text(746, 124.5, f"{r100['scene_params']['q_cyl']:.1f} → {c725['scene_params']['q_cyl']:.1f}", ha="right", va="bottom", fontsize=8.2, fontweight="bold", color=OUR_BLUE)
    ax_q.text(385, 95.0, f"{v100['scene_params']['q_cyl']:.1f}", ha="left", va="top", fontsize=8.2, fontweight="bold", color=BASE_TEAL)
    ax_q.set_ylim(62, 158)
    ax_q.set_yticks([70, 115, 145])
    ax_q.set_ylabel(r"$q_{\mathrm{cyl}}$", fontsize=8.7, labelpad=2.0)
    _style_ts_ax(ax_q, show_x=False)

    ax_r = _add_axes_in(fig, (x_a, y3_lo, w_a, sub_h))
    ax_r.axhline(gt_p["cyl_r"], color=INK, ls="--", lw=0.85, zorder=2)
    ax_r.plot(t_van, r_van, color=BASE_TEAL, lw=1.30, zorder=4)
    ax_r.plot(t_rw, r_rw, color=OUR_BLUE, lw=1.55, zorder=5)
    ax_r.plot(t_cl, r_cl, color=OUR_BLUE, lw=1.30, ls="--", zorder=5)
    ax_r.plot(t_van_end, v100["scene_params"]["cyl_r"], "s", color=BASE_TEAL, ms=2.8, zorder=6)
    ax_r.plot(t_rw_end, r100["scene_params"]["cyl_r"], "o", color=OUR_BLUE, ms=2.8, zorder=6)
    ax_r.plot(t_ceil_end, c725["scene_params"]["cyl_r"], "o", color=OUR_BLUE, ms=3.0, zorder=6)
    dc_mm = 1000.0 * float(np.hypot(
        r100["scene_params"]["cyl_cx"] - gt_p["cyl_cx"],
        r100["scene_params"]["cyl_cy"] - gt_p["cyl_cy"],
    ))
    ax_r.text(746, 0.228, "GT 0.238", ha="right", va="top", fontsize=8.2, fontweight="bold", color=INK)
    ax_r.text(746, 0.175, rf"$\|\Delta\mathbf{{c}}\|{{=}}{dc_mm:.1f}\,\mathrm{{mm}}$", ha="right", va="bottom",
              fontsize=8.2, fontweight="bold", color=OUR_BLUE)
    ax_r.set_ylim(0.170, 0.258)
    ax_r.set_yticks([0.18, 0.21, 0.24])
    ax_r.set_ylabel(r"$r_{\mathrm{cyl}}$ (m)", fontsize=8.7, labelpad=1.6)
    _style_ts_ax(ax_r, show_x=True)
    fig.text((x_a + 0.5 * w_a) / fw, title_y3, r"(a) Cylinder source $(q_{\mathrm{cyl}}, r)$",
             ha="center", va="bottom", fontsize=8.8, fontweight="bold", color=INK)

    # Panel (b)
    ax_k = _add_axes_in(fig, (x_b, y3_lo, w_b, y3_h))
    ax_k.axhline(gt_p["k1"], color=INK, ls="--", lw=0.90, zorder=2)
    ax_k.plot(t_van, k1_van, color=BASE_TEAL, lw=1.35, zorder=4)
    ax_k.plot(t_rw, k1_rw, color=OUR_BLUE, lw=1.60, zorder=5)
    ax_k.plot(t_cl, k1_cl, color=OUR_BLUE, lw=1.35, ls="--", zorder=5)
    ax_k.plot([t_early, t_mid], [float(r_early["scene_params"]["k1"]), float(r_mid["scene_params"]["k1"])],
              "o", mfc=WHITE, mec=OUR_BLUE, mew=0.9, ms=3.2, zorder=7)
    ax_k.plot(t_van_end, v100["scene_params"]["k1"], "s", color=BASE_TEAL, ms=3.0, zorder=6)
    ax_k.plot(t_rw_end, r100["scene_params"]["k1"], "o", color=OUR_BLUE, ms=3.0, zorder=6)
    ax_k.plot(t_ceil_end, c725["scene_params"]["k1"], "o", color=OUR_BLUE, ms=3.2, zorder=6)
    ax_k.text(742, 1.01, "Init 1.00", ha="right", va="top", fontsize=8.2, color=INK_SUB)
    ax_k.text(742, 0.59, f"{r100['scene_params']['k1']:.3f} (360 s)\n{c725['scene_params']['k1']:.3f} (720 s)", ha="right", va="bottom",
              fontsize=8.2, fontweight="bold", color=OUR_BLUE, linespacing=1.14,
              bbox=dict(boxstyle="round,pad=0.14", facecolor=OUR_BLUE_PALE, edgecolor=OUR_BLUE_LIGHT, lw=0.55))
    ax_k.text(742, 0.365, "GT 0.40", ha="right", va="top", fontsize=8.2, fontweight="bold", color=INK)
    ax_k.set_ylim(0.26, 1.08)
    ax_k.set_yticks([0.4, 0.6, 0.8, 1.0])
    ax_k.set_ylabel(r"Conductivity $k_1$", fontsize=8.7, labelpad=1.8)
    _style_ts_ax(ax_k, show_x=True)
    fig.text((x_b + 0.5 * w_b) / fw, title_y3, r"(b) Baseplate $k_1(t)$",
             ha="center", va="bottom", fontsize=8.8, fontweight="bold", color=INK)

    # Panel (c)
    ax_h = _add_axes_in(fig, (x_c, y3_lo, w_c, y3_h))
    ax_h.axhline(gt_p["h_cow"], color=INK, ls="--", lw=0.90, zorder=2)
    ax_h.plot(t_van, h_van, color=BASE_TEAL, lw=1.35, zorder=4)
    ax_h.plot(t_rw, h_rw, color=OUR_BLUE, lw=1.60, zorder=5)
    ax_h.plot(t_cl, h_cl, color=OUR_BLUE, lw=1.35, ls="--", zorder=5)
    ax_h.plot(t_van_end, v100["scene_params"]["h_cow"], "s", color=BASE_TEAL, ms=3.0, zorder=6)
    ax_h.plot(t_rw_end, r100["scene_params"]["h_cow"], "o", color=OUR_BLUE, ms=3.0, zorder=6)
    ax_h.plot(t_ceil_end, c725["scene_params"]["h_cow"], "o", color=OUR_BLUE, ms=3.2, zorder=6)
    ax_h.text(742, 36.2, f"{r100['scene_params']['h_cow']:.1f} (360 s)\n{c725['scene_params']['h_cow']:.1f} (720 s)", ha="right", va="bottom",
              fontsize=8.2, fontweight="bold", color=OUR_BLUE, linespacing=1.14,
              bbox=dict(boxstyle="round,pad=0.14", facecolor=OUR_BLUE_PALE, edgecolor=OUR_BLUE_LIGHT, lw=0.55))
    ax_h.text(385, 23.0, f"{v100['scene_params']['h_cow']:.1f}", ha="left", va="center", fontsize=8.2, fontweight="bold", color=BASE_TEAL)
    ax_h.text(742, 28.4, "GT 30", ha="right", va="top", fontsize=8.2, fontweight="bold", color=INK)
    ax_h.set_ylim(12.0, 49.0)
    ax_h.set_yticks([15, 25, 35, 45])
    ax_h.set_ylabel(r"Robin BC $h_{\mathrm{cow}}$", fontsize=8.7, labelpad=1.8)
    _style_ts_ax(ax_h, show_x=True)
    fig.text((x_c + 0.5 * w_c) / fw, title_y3, r"(c) Cow Robin $h_{\mathrm{cow}}(t)$",
             ha="center", va="bottom", fontsize=8.8, fontweight="bold", color=INK)

    # Panel (d)
    ax_i = _add_axes_in(fig, (x_d, y3_lo + sub_h + stack_gap, w_d, sub_h))
    ax_i.plot(t_van_cp, iou_van_cp, color=BASE_TEAL, lw=1.35, marker="s", ms=2.2, zorder=4)
    ax_i.plot(t_rw_cp, iou_rw_cp, color=OUR_BLUE, lw=1.60, marker="o", ms=2.4, zorder=5)
    ax_i.plot(t_cl_cp, iou_cl_cp, color=OUR_BLUE, lw=1.35, ls="--", marker="o", ms=2.4, zorder=5)
    ax_i.text(280, 0.615, f"{float(v100['iou_128']):.3f}", ha="right", va="center", fontsize=8.2, fontweight="bold", color=BASE_TEAL)
    ax_i.text(742, 0.305, f"{float(r100['iou_128']):.3f} (360s)\n{float(c725['iou_128']):.3f} (720s)", ha="right", va="bottom",
              fontsize=8.2, fontweight="bold", color=OUR_BLUE, linespacing=1.06, path_effects=halo_effect(1.8))
    ax_i.set_ylim(0.28, 0.99)
    ax_i.set_yticks([0.4, 0.65, 0.9])
    ax_i.set_ylabel(r"$\mathrm{IoU}_{128}$", fontsize=8.7, labelpad=1.6)
    _style_ts_ax(ax_i, show_x=False)

    ax_j = _add_axes_in(fig, (x_d, y3_lo, w_d, sub_h))
    ax_j.set_yscale("log")
    ax_j.plot(t_van_cp, l_van_cp, color=BASE_TEAL, lw=1.35, marker="s", ms=2.2, zorder=4)
    ax_j.plot(t_rw_cp, l_rw_cp, color=OUR_BLUE, lw=1.60, marker="o", ms=2.4, zorder=5)
    ax_j.plot(t_cl_cp, l_cl_cp, color=OUR_BLUE, lw=1.35, ls="--", marker="o", ms=2.4, zorder=5)
    ax_j.annotate("", xy=(t_rw_end, float(r100["loss_cv"]["unbiased"])),
                  xytext=(t_rw_end, float(v100["loss_cv"]["unbiased"])),
                  arrowprops=dict(arrowstyle="<->", color=INK, lw=0.75, mutation_scale=5.0), zorder=7)
    ax_j.text(396, 6.2e-5, rf"$\mathbf{{{ratio_360:.1f}\!\times}}$", ha="left", va="center", fontsize=8.4, color=OUR_BLUE,
              path_effects=halo_effect(1.8), zorder=8)
    c725_loss = float(c725["loss_cv"]["unbiased"])
    ax_j.annotate(
        _fmt_sci_tex(c725_loss), xy=(t_ceil_end - 8, c725_loss), xytext=(575, 2.3e-7),
        ha="right", va="center", fontsize=8.2, fontweight="bold", color=OUR_BLUE,
        arrowprops=dict(arrowstyle="-|>", color=OUR_BLUE, lw=0.70, mutation_scale=4.8, shrinkA=1.0, shrinkB=2.0),
        zorder=8,
    )
    ax_j.set_ylim(2.8e-8, 6.5e-1)
    ax_j.set_yticks([1e-6, 1e-4, 1e-2])
    ax_j.set_ylabel(r"Blind $\mathcal{J}$", fontsize=8.7, labelpad=1.2)
    _style_ts_ax(ax_j, show_x=True)
    fig.text((x_d + 0.5 * w_d) / fw, title_y3, r"(d) $\mathrm{IoU}_{128}$ & Blind $\mathcal{J}$",
             ha="center", va="bottom", fontsize=8.8, fontweight="bold", color=INK)

    return fig


def build_refraction_figure(
    xz: dict[str, np.ndarray],
    metrics: dict,
    *,
    verify_locked: bool = True,
) -> Figure:
    """Build Fig. 11b: x-z midplane thermal/flux refraction slices and 1:1 Snell kink zoom."""
    apply_drw_style(schematic=False)

    phys = metrics["physics"]
    lo, hi = phys["box_lo"], phys["box_hi"]
    z_int = float(xz["z_int"])
    x_grid = xz["x_coords"]
    z0, z1, z_all = xz["z0_coords"], xz["z1_coords"], xz["z_coords"]

    u_vmin, u_vmax = 0.05, 1.95
    iso_full = np.linspace(0.25, 1.75, 9)
    iso_zoom = np.linspace(0.20, 1.80, 17)

    meas = {pref: _measured_refraction_ratio(xz, pref) for pref in ("init", "reswost_360", "reswost_ceiling", "gt")}
    if verify_locked:
        assert abs(meas["reswost_360"] - 2.485) < 0.02

    fw, fh = 6.75, 2.60
    fig = Figure(figsize=(fw, fh), dpi=300, facecolor=WHITE)
    FigureCanvasAgg(fig)

    y_bot, tile_w = 0.85, 1.30
    tile_h = tile_w * ((hi[2] - lo[2]) / (hi[0] - lo[0]))
    x_p1, gap = 0.39, 0.085
    p_xs = [x_p1, x_p1 + tile_w + gap, x_p1 + 2 * (tile_w + gap)]

    x_p4, w_p4 = p_xs[-1] + tile_w + 0.18, 1.38
    zoom_h = w_p4 * ((ZOOM_Z1 - ZOOM_Z0) / (ZOOM_X1 - ZOOM_X0))
    zoom_gap = tile_h - 2.0 * zoom_h

    div_x = 0.5 * (p_xs[-1] + tile_w + x_p4) / fw
    fig.lines.append(Line2D([div_x, div_x], [0.24 / fh, 2.50 / fh], transform=fig.transFigure, color=RULE, lw=0.80, ls="--"))

    k1_360 = float(xz["reswost_360_params"][4])
    k1_720 = float(xz["reswost_ceiling_params"][4])
    panels = [
        ("init",        "(a) Init (0 s)",      r"$k_1 = 1.000$",                                         INK,      0.80, True),
        ("reswost_360", "(b) DR.Walk (360 s)", rf"$k_1 = {k1_360:.3f}$ (720 s: ${k1_720:.3f}$)",         OUR_BLUE, 1.50, True),
        ("gt",          "(c) Ground Truth",    r"$k_1 = 0.400$",                                         INK,      0.85, False),
    ]

    im_ref = None
    for idx, (xp, (pref, title, sub_top, bcol, blw, draw_zoom_box)) in enumerate(zip(p_xs, panels)):
        par = xz[f"{pref}_params"]
        k1_val = float(par[4])
        inside_f = xz[f"{pref}_inside"].astype(np.float64)
        u0 = xz[f"{pref}_u0"].astype(np.float64)
        u1 = xz[f"{pref}_u1"].astype(np.float64)
        qx0 = xz[f"{pref}_qx0"].astype(np.float64)
        qz0 = xz[f"{pref}_qz0"].astype(np.float64)
        qx1 = xz[f"{pref}_qx1"].astype(np.float64)
        qz1 = xz[f"{pref}_qz1"].astype(np.float64)

        u0_fill = np.ma.masked_invalid(_dilate_fill_nan(u0, iters=3).T)
        u1_fill = np.ma.masked_invalid(_dilate_fill_nan(u1, iters=3).T)

        ax = _add_axes_in(fig, (xp, y_bot, tile_w, tile_h))
        im = ax.imshow(u0_fill, origin="lower", extent=(lo[0], hi[0], lo[2], z_int),
                       cmap="inferno", vmin=u_vmin, vmax=u_vmax, interpolation="bilinear", aspect="auto", zorder=1)
        ax.imshow(u1_fill, origin="lower", extent=(lo[0], hi[0], z_int, hi[2]),
                  cmap="inferno", vmin=u_vmin, vmax=u_vmax, interpolation="bilinear", aspect="auto", zorder=1)
        im_ref = im

        ax.contour(x_grid, z0, u0.T, levels=iso_full, colors=WHITE, linewidths=0.40, alpha=0.45, zorder=2.5)
        ax.contour(x_grid, z1, u1.T, levels=iso_full, colors=WHITE, linewidths=0.40, alpha=0.45, zorder=2.5)

        for x_sd in (-0.34, -0.21, -0.08, 0.06, 0.19, 0.31):
            sxs, szs = _trace_interface_streamline(
                x_sd, x_grid=x_grid, z_all=z_all, z0=z0, z1=z1, z_int=z_int,
                qx0=qx0, qz0=qz0, qx1=qx1, qz1=qz1, inside_f=inside_f, ds=0.0028, max_steps=260,
            )
            _draw_streamline(ax, sxs, szs, color="#67E8F9", lw=0.62, alpha=0.90, arrow_frac=0.52, arrow_scale=4.2, zorder=4.5)

        ax.contourf(x_grid, z_all, inside_f.T, levels=[0.5, 1.5], colors=[OBSTACLE_FILL], zorder=5.0)
        ax.contour(x_grid, z_all, inside_f.T, levels=[0.5], colors=[INK], linewidths=0.85, zorder=5.5)
        ax.axhline(z_int, color="#0B1220", ls="--", lw=1.10, alpha=0.85, zorder=6.0)
        ax.axhline(z_int, color="#67E8F9", ls="--", lw=0.60, alpha=0.95, zorder=6.2)

        if draw_zoom_box:
            ax.add_patch(Rectangle(
                (ZOOM_X0, ZOOM_Z0 + 0.005), ZOOM_X1 - ZOOM_X0, ZOOM_Z1 - ZOOM_Z0 - 0.005,
                facecolor="none", edgecolor=WHITE, lw=0.80, ls=":", alpha=0.95, zorder=7.0,
            ))

        if idx == 0:
            pill_kw = dict(boxstyle="round,pad=0.12", facecolor=(0.06, 0.09, 0.16, 0.68), edgecolor="none")
            ax.text(0.39, 0.45, r"$k_2{=}1.0$", ha="right", va="top", fontsize=6.4, fontweight="bold",
                    color=WHITE, bbox=pill_kw, zorder=7.5)
            ax.text(-0.39, z_int + 0.032, r"$z_{\mathrm{int}}{=}-0.30$", ha="left", va="bottom",
                    fontsize=6.1, fontweight="bold", color="#67E8F9", bbox=pill_kw, zorder=7.5)

        ax.set_xlim(lo[0], hi[0])
        ax.set_ylim(lo[2], hi[2])
        ax.set_aspect("equal", adjustable="box")
        ax.set_xticks([-0.3, 0.0, 0.3])
        ax.set_xlabel(r"$x$ (m)", fontsize=7.2, labelpad=1.5)
        ax.tick_params(axis="x", labelsize=6.6, length=2.0, pad=1.5)
        if idx == 0:
            ax.set_yticks([-0.3, 0.0, 0.4])
            ax.set_ylabel(r"$z$ (m)", fontsize=7.4, labelpad=1.8)
            ax.tick_params(axis="y", labelsize=6.6, length=2.0, pad=1.5)
        else:
            ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(True)
            sp.set_edgecolor(bcol)
            sp.set_linewidth(blw)

        cx_f = (xp + 0.5 * tile_w) / fw
        fig.text(cx_f, 2.365 / fh, title, ha="center", va="bottom",
                 fontsize=7.9, fontweight="bold", color=OUR_BLUE if pref == "reswost_360" else INK)
        fig.text(cx_f, 2.185 / fh, sub_top, ha="center", va="bottom",
                 fontsize=6.95, fontweight="bold" if pref == "reswost_360" else "normal",
                 color=OUR_BLUE if pref == "reswost_360" else INK_SUB)
        fig.text(
            cx_f, 0.505 / fh,
            rf"$\partial_z u^-/\partial_z u^+ = {meas[pref]:.2f}\!\times$" + "\n"
            + rf"(exact $k_2/k_1 = {1.0 / k1_val:.2f}\!\times$)",
            ha="center", va="top", fontsize=6.75,
            fontweight="bold" if pref == "reswost_360" else "normal",
            color=OUR_BLUE if pref == "reswost_360" else INK, linespacing=1.18,
        )

    zoom_specs = [
        ("init",        y_bot + zoom_h + zoom_gap, r"Init ($k_1{=}1.00$): straight flux",               INK,      0.80, False),
        ("reswost_360", y_bot,                     rf"DR.Walk ($k_1{{=}}{k1_360:.3f}$): Snell kink",   OUR_BLUE, 1.50, True),
    ]
    zoom_bounds = (ZOOM_X0, ZOOM_X1, ZOOM_Z0, ZOOM_Z1)
    cx_p4 = (x_p4 + 0.5 * w_p4) / fw
    fig.text(cx_p4, 2.365 / fh, "(d) 1:1 Snell Kink Zoom", ha="center", va="bottom",
             fontsize=7.9, fontweight="bold", color=OUR_BLUE)

    for z_idx, (pref, zy, z_lbl, bcol, blw, show_x) in enumerate(zoom_specs):
        par = xz[f"{pref}_params"]
        cx, cy, rc = float(par[1]), float(par[2]), float(par[3])
        hw = float(np.sqrt(max(0.0, rc * rc - cy * cy)))
        inside_f = xz[f"{pref}_inside"].astype(np.float64)
        u0 = xz[f"{pref}_u0"].astype(np.float64)
        u1 = xz[f"{pref}_u1"].astype(np.float64)
        qx0 = xz[f"{pref}_qx0"].astype(np.float64)
        qz0 = xz[f"{pref}_qz0"].astype(np.float64)
        qx1 = xz[f"{pref}_qx1"].astype(np.float64)
        qz1 = xz[f"{pref}_qz1"].astype(np.float64)
        u0_fill = np.ma.masked_invalid(_dilate_fill_nan(u0, iters=3).T)
        u1_fill = np.ma.masked_invalid(_dilate_fill_nan(u1, iters=3).T)

        fig.text(cx_p4, (zy + zoom_h + 0.036) / fh, z_lbl, ha="center", va="bottom", fontsize=6.60,
                 fontweight="bold" if pref == "reswost_360" else "normal",
                 color=OUR_BLUE if pref == "reswost_360" else INK_SUB)

        axz = _add_axes_in(fig, (x_p4, zy, w_p4, zoom_h))
        axz.imshow(u0_fill, origin="lower", extent=(lo[0], hi[0], lo[2], z_int),
                   cmap="inferno", vmin=u_vmin, vmax=u_vmax, interpolation="bilinear", aspect="auto", zorder=1)
        axz.imshow(u1_fill, origin="lower", extent=(lo[0], hi[0], z_int, hi[2]),
                   cmap="inferno", vmin=u_vmin, vmax=u_vmax, interpolation="bilinear", aspect="auto", zorder=1)
        axz.contour(x_grid, z0, u0.T, levels=iso_zoom, colors=WHITE, linewidths=0.45, alpha=0.52, zorder=2.5)
        axz.contour(x_grid, z1, u1.T, levels=iso_zoom, colors=WHITE, linewidths=0.45, alpha=0.52, zorder=2.5)

        for x_sd in (0.115, 0.172, 0.229, 0.286, 0.340):
            sxs, szs = _trace_interface_streamline(
                x_sd, x_grid=x_grid, z_all=z_all, z0=z0, z1=z1, z_int=z_int,
                qx0=qx0, qz0=qz0, qx1=qx1, qz1=qz1, inside_f=inside_f,
                ds=0.0014, max_steps=260, bounds=zoom_bounds,
            )
            _draw_streamline(axz, sxs, szs, color="#67E8F9", lw=0.92, alpha=0.96, arrow_frac=0.33, arrow_scale=5.0, zorder=4.8)

        axz.contourf(x_grid, z_all, inside_f.T, levels=[0.5, 1.5], colors=[OBSTACLE_FILL], zorder=5.2)
        axz.contour(x_grid, z_all, inside_f.T, levels=[0.5], colors=[INK], linewidths=0.80, zorder=5.5)

        if pref == "reswost_360":
            axz.plot([0.229, 0.229], [ZOOM_Z0 + 0.005, z_int + 0.048], color=WHITE, ls=":", lw=0.80, alpha=0.88, zorder=5.8)
        cyl_edge = cx + hw
        if ZOOM_X0 + 0.01 < cyl_edge < ZOOM_X1 - 0.01:
            axz.plot([cyl_edge, cyl_edge], [ZOOM_Z0, z_int], color=PHYS_SOURCE, ls=":", lw=1.0, zorder=6.0)

        axz.axhline(z_int, color="#0B1220", ls="--", lw=1.25, alpha=0.85, zorder=6.2)
        axz.axhline(z_int, color="#67E8F9", ls="--", lw=0.68, alpha=0.98, zorder=6.4)

        if z_idx == 1:
            tag_kw = dict(boxstyle="round,pad=0.10", facecolor=(0.06, 0.09, 0.16, 0.65), edgecolor="none")
            axz.text(ZOOM_X1 - 0.008, ZOOM_Z1 - 0.008, r"$k_2{=}1$", ha="right", va="top",
                     fontsize=5.9, fontweight="bold", color=WHITE, bbox=tag_kw, zorder=8)
            axz.text(ZOOM_X1 - 0.008, ZOOM_Z0 + 0.007, r"$k_1$", ha="right", va="bottom",
                     fontsize=5.9, fontweight="bold", color="#67E8F9", bbox=tag_kw, zorder=8)

        axz.set_xlim(ZOOM_X0, ZOOM_X1)
        axz.set_ylim(ZOOM_Z0, ZOOM_Z1)
        axz.set_aspect("equal", adjustable="box")
        axz.set_yticks([])
        if show_x:
            axz.set_xticks([0.10, 0.25, 0.40])
            axz.set_xlabel(r"$x$ (m)", fontsize=7.2, labelpad=1.5)
            axz.tick_params(axis="x", labelsize=6.6, length=2.0, pad=1.5)
        else:
            axz.set_xticks([])
        for sp in axz.spines.values():
            sp.set_visible(True)
            sp.set_edgecolor(bcol)
            sp.set_linewidth(blw)

    fig.text(
        cx_p4, 0.505 / fh,
        "Zero-dipole $C^0$ kink\n" + r"($\tan\theta^-/\tan\theta^+ = k_1/k_2$)",
        ha="center", va="top", fontsize=6.75, fontweight="bold", color=OUR_BLUE, linespacing=1.18,
    )

    cb_x = x_p4 + w_p4 + 0.105
    ax_cb = _add_axes_in(fig, (cb_x, y_bot, 0.085, tile_h))
    cb = fig.colorbar(im_ref, cax=ax_cb)
    cb.set_ticks([0.2, 0.6, 1.0, 1.4, 1.8])
    cb.ax.tick_params(labelsize=6.7, length=2.0, width=0.55, pad=1.6, color=INK)
    cb.outline.set_edgecolor(INK)
    cb.outline.set_linewidth(0.55)
    cb.set_label(r"$u(x,0,z)$", fontsize=7.5, labelpad=2.4, color=INK)

    leg_items = [
        Line2D([0], [0], color="#0EA5E9", lw=1.25, label=r"Heat-flux streamlines $\mathbf{q}=-k\nabla u$"),
        Line2D([0], [0], color="#0EA5E9", lw=1.00, ls="--", label=r"Interface $z_{\mathrm{int}}=-0.30$ ($k_2=1.0$ above)"),
        Line2D([0], [0], color=INK_SUB, lw=0.80, label=r"Isotherms ($C^0$ continuous, zero dipole)"),
    ]
    fig.legend(handles=leg_items, loc="lower center", bbox_to_anchor=(0.48, 0.008), ncol=3,
               frameon=False, fontsize=6.9, handlelength=1.50, handletextpad=0.40, columnspacing=1.10)

    return fig


def render_spot_cow_figures(
    *,
    data_dir: Path = DATA_DIR,
    out_dir: Path = DEFAULT_OUT_DIR,
    verify_locked: bool | None = None,
) -> dict[str, Path]:
    """Generate Fig. 11a and Fig. 11b PDFs and PNGs into out_dir."""
    data_dir = Path(data_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    strict = (data_dir.resolve() == DATA_DIR.resolve()) if verify_locked is None else bool(verify_locked)
    metrics = json.loads((data_dir / "metrics.json").read_text(encoding="utf-8"))
    with np.load(data_dir / "xz_slices.npz", allow_pickle=False) as npz:
        xz = {k: npz[k].copy() for k in npz.files}

    outputs: dict[str, Path] = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fig1 = build_showcase_figure(metrics, tiles_dir=data_dir / "tiles", verify_locked=strict)
        for ext in ("pdf", "png"):
            p = out_dir / f"fig11a_spot_cow_showcase.{ext}"
            fig1.savefig(p, format=ext, dpi=300, facecolor=WHITE, edgecolor=WHITE)
            outputs[f"fig11a_{ext}"] = p

        fig2 = build_refraction_figure(xz, metrics, verify_locked=strict)
        for ext in ("pdf", "png"):
            p = out_dir / f"fig11b_spot_cow_refraction.{ext}"
            fig2.savefig(p, format=ext, dpi=300, facecolor=WHITE, edgecolor=WHITE)
            outputs[f"fig11b_{ext}"] = p

    print(f"[spot_robin] Rendered Fig. 11a–b -> {out_dir}", flush=True)
    return outputs


def main() -> None:
    parser = argparse.ArgumentParser(description="Render App. D.3 Spot Cow figures (Fig. 11a–b)")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--no-verify-locked", action="store_true", help="Disable strict locked-paper assertions for fresh runs")
    args = parser.parse_args()
    verify = False if args.no_verify_locked else None
    render_spot_cow_figures(data_dir=args.data_dir, out_dir=args.out_dir, verify_locked=verify)


if __name__ == "__main__":
    main()
