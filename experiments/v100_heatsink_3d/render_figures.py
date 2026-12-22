"""Publication figure renderer for V100 Copper Heatsink Inverse Thermal Design (Fig. 9a-b, Fig. 13).

Exports standalone vector PDFs (Type 42) + 300-DPI PNGs styled with ``drwalk.viz_style``:
  1. ``fig9a_v100_chip.{pdf,png}``   (1.20 x 1.48 in, Main Paper Fig. 9a)
     Translucent EDA glass-CAD 2.5D isometric model of the NVIDIA V100 CoWoS core (44x38 mm, 249 W).
  2. ``fig9b_fins_pair.{pdf,png}``   (2.00 x 1.48 in, Main Paper Fig. 9b)
     Matched 15-fin pair: Classical 15-fin (63.15 C / 21.60 cm^3) vs DR.Walk 15-fin (59.29 C / 20.40 cm^3).
  3. ``fig13_pins_pair.{pdf,png}``   (2.26 x 1.94 in, Appendix E.2 Fig. 13)
     Matched 15x15-pin pair: Classical 15x15-pin (63.88 C / 21.60 cm^3) vs DR.Walk 15x15-pin (60.25 C / 21.05 cm^3).
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/drwalk_mpl_cache")
Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
from matplotlib.image import imread
from matplotlib.patches import Polygon
from matplotlib.transforms import ScaledTranslation
import numpy as np

from drwalk.viz_style import (
    BAD_RED,
    DRW_CMAP,
    ICML_COL_W,
    INK,
    OUR_BLUE,
    WHITE,
    apply_drw_style,
    save_icml_figure,
)

from .v100_floorplan import (
    ACTIVE_LX,
    ACTIVE_LY,
    SPREADER_LX,
    SPREADER_LY,
    get_chiplet_boxes,
    get_v100_macros,
)

SUITE_DIR = Path(__file__).resolve().parent
DATA_DIR = SUITE_DIR / "data"

H_ROW = 1.48
W_A = 1.20
W_B = 2.00
W_PINS = 2.26
H_PINS = 1.94

TEMP_VMIN = 48.0
TEMP_VMAX = 64.0

CU_CROP_X = (14, 592)
CU_CROP_Y = (58, 424)

CAD_EDGE = "#2B3745"
CAD_BACK = "#7D8FA3"
ACTIVE_EDGE = "#612519"


def _load_cropped_copper(tiles_dir: Path, tile_filename: str) -> np.ndarray:
    tile_path = tiles_dir / tile_filename
    if not tile_path.exists():
        raise FileNotFoundError(f"Missing brushed-copper render tile: {tile_path}")
    img = imread(tile_path)[..., :3]
    x0, x1 = CU_CROP_X
    y0, y1 = CU_CROP_Y
    return img[y0:y1, x0:x1, :]


def _draw_v100_outlines(ax: plt.Axes) -> None:
    boxes = get_chiplet_boxes(SPREADER_LX, SPREADER_LY)
    gx0, gy0, gl, gw = boxes["GPU"]
    ax.add_patch(
        mpatches.Rectangle(
            (gx0 * 1e3, gy0 * 1e3), gl * 1e3, gw * 1e3,
            facecolor="none", edgecolor=WHITE, linewidth=0.75, linestyle="--", alpha=0.95, zorder=4,
        )
    )
    for k in ("HBM1", "HBM2", "HBM3", "HBM4"):
        x0, y0, hl, hw = boxes[k]
        ax.add_patch(
            mpatches.Rectangle(
                (x0 * 1e3, y0 * 1e3), hl * 1e3, hw * 1e3,
                facecolor="none", edgecolor=WHITE, linewidth=0.60, linestyle=":", alpha=0.90, zorder=4,
            )
        )


def _iso(x: float, y: float, z: float, *, azim_deg: float = -37.0, elev_deg: float = 28.0) -> tuple[float, float]:
    az = math.radians(azim_deg)
    el = math.radians(elev_deg)
    u = x * math.cos(az) - y * math.sin(az)
    v = (x * math.sin(az) + y * math.cos(az)) * math.sin(el) + z * math.cos(el)
    return u, v


def _draw_glass_cad_box(
    ax: plt.Axes,
    x0: float, x1: float,
    y0: float, y1: float,
    z0: float, z1: float,
    *,
    top_fc: str = "#DCE8F3",
    left_fc: str = "#C2D8EC",
    right_fc: str = "#A8C6E2",
    bot_fc: str = "#B6CFE6",
    alpha_side: float = 0.48,
    alpha_top: float = 0.42,
    alpha_bot: float = 0.20,
    ec: str = CAD_EDGE,
    back_ec: str = CAD_BACK,
    lw: float = 0.48,
    zorder: float = 2.0,
    draw_back_edges: bool = True,
    draw_top: bool = True,
    internal_fn=None,
) -> None:
    P = _iso
    if draw_back_edges:
        pb = P(x0, y1, z0)
        for pt in (P(x1, y1, z0), P(x0, y0, z0), P(x0, y1, z1)):
            ax.plot(
                [pb[0], pt[0]], [pb[1], pt[1]],
                color=back_ec, lw=lw * 0.65, alpha=0.58, solid_capstyle="round", zorder=zorder,
            )

    bot_poly = [P(x0, y0, z0), P(x1, y0, z0), P(x1, y1, z0), P(x0, y1, z0)]
    ax.add_patch(Polygon(
        bot_poly, closed=True, facecolor=bot_fc, edgecolor="none",
        alpha=alpha_bot, zorder=zorder + 0.02,
    ))

    if internal_fn is not None:
        internal_fn(zorder + 0.08)

    fl_poly = [P(x0, y0, z0), P(x1, y0, z0), P(x1, y0, z1), P(x0, y0, z1)]
    fr_poly = [P(x1, y0, z0), P(x1, y1, z0), P(x1, y1, z1), P(x1, y0, z1)]
    ax.add_patch(Polygon(
        fl_poly, closed=True, facecolor=left_fc, edgecolor=ec,
        linewidth=lw, alpha=alpha_side, joinstyle="round", zorder=zorder + 0.14,
    ))
    ax.add_patch(Polygon(
        fr_poly, closed=True, facecolor=right_fc, edgecolor=ec,
        linewidth=lw, alpha=alpha_side + 0.06, joinstyle="round", zorder=zorder + 0.16,
    ))

    if draw_top:
        top_poly = [P(x0, y0, z1), P(x1, y0, z1), P(x1, y1, z1), P(x0, y1, z1)]
        ax.add_patch(Polygon(
            top_poly, closed=True, facecolor=top_fc, edgecolor=ec,
            linewidth=lw, alpha=alpha_top, joinstyle="round", zorder=zorder + 0.20,
        ))
    else:
        for a, b in [
            (P(x0, y0, z0), P(x1, y0, z0)),
            (P(x1, y0, z0), P(x1, y1, z0)),
            (P(x0, y0, z0), P(x0, y0, z1)),
            (P(x1, y0, z0), P(x1, y0, z1)),
            (P(x1, y1, z0), P(x1, y1, z1)),
        ]:
            ax.plot([a[0], b[0]], [a[1], b[1]], color=ec, lw=lw, zorder=zorder + 0.21)

    front_edges = [
        (P(x0, y0, z0), P(x1, y0, z0)),
        (P(x1, y0, z0), P(x1, y1, z0)),
        (P(x0, y0, z1), P(x1, y0, z1)),
        (P(x1, y0, z1), P(x1, y1, z1)),
        (P(x1, y1, z1), P(x0, y1, z1)),
        (P(x0, y1, z1), P(x0, y0, z1)),
        (P(x0, y0, z0), P(x0, y0, z1)),
        (P(x1, y0, z0), P(x1, y0, z1)),
        (P(x1, y1, z0), P(x1, y1, z1)),
    ]
    for a, b in front_edges:
        ax.plot([a[0], b[0]], [a[1], b[1]], color=ec, lw=lw, solid_capstyle="round", zorder=zorder + 0.24)


def _draw_active_slice(
    ax: plt.Axes,
    x0: float, x1: float,
    y0: float, y1: float,
    z0: float, z1: float,
    *,
    top_fc: str,
    left_fc: str,
    right_fc: str,
    ec: str = ACTIVE_EDGE,
    lw: float = 0.36,
    alpha: float = 0.90,
    zorder: float = 5.0,
) -> None:
    P = _iso
    fl_poly = [P(x0, y0, z0), P(x1, y0, z0), P(x1, y0, z1), P(x0, y0, z1)]
    fr_poly = [P(x1, y0, z0), P(x1, y1, z0), P(x1, y1, z1), P(x1, y0, z1)]
    top_poly = [P(x0, y0, z1), P(x1, y0, z1), P(x1, y1, z1), P(x0, y1, z1)]
    ax.add_patch(Polygon(fl_poly, closed=True, facecolor=left_fc, edgecolor=ec,
                         linewidth=lw, alpha=alpha, joinstyle="round", zorder=zorder))
    ax.add_patch(Polygon(fr_poly, closed=True, facecolor=right_fc, edgecolor=ec,
                         linewidth=lw, alpha=alpha, joinstyle="round", zorder=zorder + 0.02))
    ax.add_patch(Polygon(top_poly, closed=True, facecolor=top_fc, edgecolor=ec,
                         linewidth=lw, alpha=alpha, joinstyle="round", zorder=zorder + 0.04))


def _draw_iso_quad(
    ax: plt.Axes,
    x0: float, x1: float,
    y0: float, y1: float,
    z: float,
    *,
    fc: str,
    ec: str = ACTIVE_EDGE,
    lw: float = 0.34,
    alpha: float = 0.92,
    zorder: float = 6.0,
) -> None:
    pts = [_iso(x0, y0, z), _iso(x1, y0, z), _iso(x1, y1, z), _iso(x0, y1, z)]
    ax.add_patch(Polygon(pts, closed=True, facecolor=fc, edgecolor=ec,
                         linewidth=lw, alpha=alpha, joinstyle="round", zorder=zorder))


def build_fig9a_v100_chip() -> plt.Figure:
    """Translucent EDA glass-CAD V100 2.5D CoWoS stack (Fig. 9a)."""
    fig = plt.figure(figsize=(W_A, H_ROW), facecolor=WHITE, dpi=300)
    ax = fig.add_axes([0.004, 0.004, 0.992, 0.992], facecolor=WHITE)
    ax.set_aspect("equal")
    ax.axis("off")

    L_ref = ACTIVE_LX
    ox = 0.5 * (SPREADER_LX - ACTIVE_LX)
    oy = 0.5 * (SPREADER_LY - ACTIVE_LY)
    ix = 0.50
    iy = 0.5 * (ACTIVE_LY / ACTIVE_LX)

    def to_norm_x(x_spreader: float) -> float:
        return (x_spreader - ox) / L_ref - 0.5

    def to_norm_y(y_spreader: float) -> float:
        return (y_spreader - oy) / L_ref - iy

    z_int0, z_int1 = 0.000, 0.068
    z_gpu0, z_gpu1 = 0.072, 0.195
    z_gpu_act1 = z_gpu1 + 0.022

    z_hbm_t1_0, z_hbm_t1_1 = 0.072, 0.132
    z_hbm_t1_act = z_hbm_t1_1 + 0.016
    z_hbm_t2_0, z_hbm_t2_1 = 0.168, 0.228
    z_hbm_t2_act = z_hbm_t2_1 + 0.016

    def _draw_interposer_tsvs(zord: float) -> None:
        for tx in np.linspace(-0.22, 0.22, 13):
            for ty in np.linspace(-0.20, 0.20, 11):
                p0 = _iso(float(tx), float(ty), z_int0 + 0.004)
                p1 = _iso(float(tx), float(ty), z_int1 - 0.002)
                ax.plot(
                    [p0[0], p1[0]], [p0[1], p1[1]],
                    color=OUR_BLUE, lw=0.34, alpha=0.55, zorder=zord,
                )
        pts = [
            _iso(-0.235, -0.215, z_int1),
            _iso(0.235, -0.215, z_int1),
            _iso(0.235, 0.215, z_int1),
            _iso(-0.235, 0.215, z_int1),
        ]
        ax.add_patch(Polygon(
            pts, closed=True, facecolor="#C9DCF0", edgecolor=OUR_BLUE,
            linewidth=0.36, alpha=0.22, ls="--", zorder=zord + 0.03,
        ))

    _draw_glass_cad_box(
        ax, -ix, ix, -iy, iy, z_int0, z_int1,
        top_fc="#DCE8F4", left_fc="#C4DAEE", right_fc="#AAC8E4", bot_fc="#B5D0EA",
        alpha_side=0.44, alpha_top=0.38, alpha_bot=0.22,
        ec=CAD_EDGE, back_ec=CAD_BACK, lw=0.50, zorder=2.0,
        internal_fn=_draw_interposer_tsvs,
    )

    boxes = get_chiplet_boxes(SPREADER_LX, SPREADER_LY)
    macros = get_v100_macros(SPREADER_LX, SPREADER_LY)
    draw_order = ["HBM3", "HBM1", "GPU", "HBM4", "HBM2"]

    for idx_b, cname in enumerate(draw_order):
        bx0, by0, bl, bw = boxes[cname]
        x0 = to_norm_x(bx0)
        x1 = to_norm_x(bx0 + bl)
        y0 = to_norm_y(by0)
        y1 = to_norm_y(by0 + bw)
        zord = 3.5 + idx_b * 1.1

        if cname == "GPU":
            def _draw_gpu_tsvs(z_in: float) -> None:
                for tx in np.linspace(x0 + 0.05, x1 - 0.05, 11):
                    for ty in np.linspace(y0 + 0.08, y1 - 0.08, 9):
                        p0 = _iso(float(tx), float(ty), z_gpu0 + 0.005)
                        p1 = _iso(float(tx), float(ty), z_gpu0 + 0.068)
                        ax.plot([p0[0], p1[0]], [p0[1], p1[1]],
                                color="#5D84AD", lw=0.26, alpha=0.40, zorder=z_in)

            _draw_glass_cad_box(
                ax, x0, x1, y0, y1, z_gpu0, z_gpu1,
                top_fc="#D8E5F1", left_fc="#BDD4E9", right_fc="#A4C2DF", bot_fc="#B4CCE4",
                alpha_side=0.50, alpha_top=0.45, alpha_bot=0.22,
                ec=CAD_EDGE, back_ec=CAD_BACK, lw=0.48, zorder=zord,
                draw_top=False,
                internal_fn=_draw_gpu_tsvs,
            )
            _draw_active_slice(
                ax, x0, x1, y0, y1, z_gpu1, z_gpu_act1,
                top_fc="#EBD6CA", left_fc="#B5543E", right_fc="#923B29",
                ec=ACTIVE_EDGE, lw=0.42, alpha=0.92, zorder=zord + 0.35,
            )
            for m in macros:
                if m.chiplet != "GPU":
                    continue
                mx0, mx1 = to_norm_x(m.x0), to_norm_x(m.x1)
                my0, my1 = to_norm_y(m.y0), to_norm_y(m.y1)
                if m.name.startswith("SMG"):
                    fc, alpha = "#C65A42", 0.90
                elif m.name.startswith("L2"):
                    fc, alpha = "#E4A455", 0.92
                else:
                    fc, alpha = "#EFE4DA", 0.95
                _draw_iso_quad(
                    ax, mx0, mx1, my0, my1, z_gpu_act1,
                    fc=fc, ec=ACTIVE_EDGE, lw=0.30, alpha=alpha, zorder=zord + 0.45,
                )
            _draw_iso_quad(
                ax, x0, x1, y0, y1, z_gpu_act1,
                fc="none", ec=ACTIVE_EDGE, lw=0.48, alpha=1.0, zorder=zord + 0.50,
            )
        else:
            _draw_glass_cad_box(
                ax, x0, x1, y0, y1, z_hbm_t1_0, z_hbm_t1_1,
                top_fc="#D4E3F0", left_fc="#B8D0E6", right_fc="#9DBCD9", bot_fc="#B0C9E2",
                alpha_side=0.52, alpha_top=0.42, alpha_bot=0.22,
                ec=CAD_EDGE, back_ec=CAD_BACK, lw=0.44, zorder=zord,
                draw_top=False,
            )
            _draw_active_slice(
                ax, x0, x1, y0, y1, z_hbm_t1_1, z_hbm_t1_act,
                top_fc="#DF9D76", left_fc="#B86442", right_fc="#96492D",
                ec=ACTIVE_EDGE, lw=0.35, alpha=0.90, zorder=zord + 0.30,
            )
            for mx in np.linspace(x0 + 0.025, x1 - 0.025, 4):
                for my in np.linspace(y0 + 0.035, y1 - 0.035, 5):
                    p0 = _iso(float(mx), float(my), z_hbm_t1_act)
                    p1 = _iso(float(mx), float(my), z_hbm_t2_0)
                    ax.plot([p0[0], p1[0]], [p0[1], p1[1]],
                            color="#5B7087", lw=0.32, alpha=0.65, zorder=zord + 0.38)
            _draw_glass_cad_box(
                ax, x0, x1, y0, y1, z_hbm_t2_0, z_hbm_t2_1,
                top_fc="#D8E6F2", left_fc="#BED5EA", right_fc="#A2C0DD", bot_fc="#B5CEE5",
                alpha_side=0.52, alpha_top=0.42, alpha_bot=0.20,
                ec=CAD_EDGE, back_ec=CAD_BACK, lw=0.44, zorder=zord + 0.44,
                draw_top=False,
            )
            _draw_active_slice(
                ax, x0, x1, y0, y1, z_hbm_t2_1, z_hbm_t2_act,
                top_fc="#E4A882", left_fc="#C06C49", right_fc="#9D4E31",
                ec=ACTIVE_EDGE, lw=0.35, alpha=0.92, zorder=zord + 0.72,
            )

    for axw, ayw in [(-0.13, 0.08), (0.00, 0.00), (0.13, -0.08)]:
        p0 = _iso(axw, ayw, z_gpu_act1 + 0.012)
        p1 = _iso(axw, ayw, z_gpu_act1 + 0.210)
        ax.annotate(
            "", xy=p1, xytext=p0,
            arrowprops=dict(
                arrowstyle="-|>,head_length=0.32,head_width=0.17",
                color=BAD_RED, lw=1.05, shrinkA=0, shrinkB=0,
            ),
            zorder=12.0,
        )

    u_min, u_max = -0.76, 0.76
    dv = (u_max - u_min) * (H_ROW / W_A)
    v_bot = -0.71
    v_top = v_bot + dv
    ax.set_xlim(u_min, u_max)
    ax.set_ylim(v_bot, v_top)

    ax.text(
        0.00, 1.145, "249 W flux (q\u2033)",
        color=BAD_RED, fontsize=8.2, fontweight="bold", ha="center", va="top", zorder=15,
    )

    hbm1_x0, hbm1_y0, hbm1_l, hbm1_w = boxes["HBM1"]
    p_hbm = _iso(to_norm_x(hbm1_x0 + 0.45 * hbm1_l), to_norm_y(hbm1_y0 + 0.55 * hbm1_w), z_hbm_t2_act)
    ax.plot([p_hbm[0], -0.46], [p_hbm[1], 0.56], color=INK, lw=0.60, solid_capstyle="round", zorder=13)
    ax.scatter([p_hbm[0]], [p_hbm[1]], s=6.5, color=INK, edgecolor=WHITE, linewidth=0.45, zorder=14)
    ax.text(-0.745, 0.785, "4\u00d7 HBM2", color=INK, fontsize=7.6, fontweight="bold", ha="left", va="bottom", zorder=15)
    ax.text(-0.745, 0.740, "48 W (2-tier)", color=INK, fontsize=7.5, ha="left", va="top", zorder=15)

    p_gpu = _iso(0.08, 0.14, z_gpu_act1)
    ax.plot([p_gpu[0], 0.34], [p_gpu[1], 0.57], color=INK, lw=0.60, solid_capstyle="round", zorder=13)
    ax.scatter([p_gpu[0]], [p_gpu[1]], s=6.5, color=INK, edgecolor=WHITE, linewidth=0.45, zorder=14)
    ax.text(0.745, 0.785, "GPU (201 W)", color=INK, fontsize=7.6, fontweight="bold", ha="right", va="bottom", zorder=15)
    ax.text(0.745, 0.740, "11 macros", color=INK, fontsize=7.5, ha="right", va="top", zorder=15)

    p_int = _iso(-0.28, -0.37, 0.5 * (z_int0 + z_int1))
    p_tsv = _iso(-0.02, -0.24, 0.028)
    ax.plot([p_int[0], -0.26], [p_int[1], -0.370], color=INK, lw=0.60, solid_capstyle="round", zorder=13)
    ax.scatter([p_int[0]], [p_int[1]], s=6.5, color=INK, edgecolor=WHITE, linewidth=0.45, zorder=14)
    ax.plot([p_tsv[0], 0.34], [p_tsv[1], -0.370], color=OUR_BLUE, lw=0.58, solid_capstyle="round", zorder=13)
    ax.scatter([p_tsv[0]], [p_tsv[1]], s=6.0, color=OUR_BLUE, edgecolor=WHITE, linewidth=0.45, zorder=14)
    ax.text(0.00, -0.415, "Si interposer & TSVs", color=INK, fontsize=7.6, fontweight="bold", ha="center", va="top", zorder=15)
    ax.text(0.00, -0.560, "44 \u00d7 38 mm active core", color=INK, fontsize=7.5, ha="center", va="top", zorder=15)

    return fig


def build_fig9b_fins_pair(
    imgs_cu: list[np.ndarray],
    metrics: dict[str, dict],
    comsol_grids: dict[str, np.ndarray],
) -> plt.Figure:
    """Matched 15-fin copper heatsink comparison (Fig. 9b)."""
    fig = plt.figure(figsize=(W_B, H_ROW), facecolor=WHITE, dpi=300)

    specs = [
        ("fpfhs_15y", "Classical 15-fin", False),
        ("drwalk_15fin_matched", "DR.Walk 15-fin", True),
    ]
    base_tmax = float(metrics["fpfhs_15y"]["tmax_c"])
    base_vol = float(metrics["fpfhs_15y"]["vol_cm3"])

    x0_l = 0.014
    w_col = 0.812
    x_gap = 0.054
    x0_r = x0_l + w_col + x_gap
    x_cb = x0_r + w_col + 0.034
    w_cb = 0.048

    y0_hm = 0.044
    h_hm = w_col
    y0_3d = y0_hm + h_hm + 0.036
    h_3d = 0.428

    im_ref = None
    col_x0s = [x0_l, x0_r]

    for col, (key, title, is_ours) in enumerate(specs):
        m = metrics[key]
        grid = comsol_grids[key]
        xc = col_x0s[col]

        ax3d = fig.add_axes([xc / W_B, y0_3d / H_ROW, w_col / W_B, h_3d / H_ROW], facecolor=WHITE)
        img_cu = imgs_cu[col]
        ih, iw = img_cu.shape[:2]
        ax3d.imshow(img_cu, interpolation="lanczos")
        box_aspect = w_col / h_3d
        target_w = ih * box_aspect
        pad_x = max(0.0, 0.5 * (target_w - iw))
        ax3d.set_xlim(-pad_x, iw + pad_x)
        ax3d.set_ylim(ih, 0)
        ax3d.set_aspect("equal", adjustable="box")
        ax3d.set_xticks([])
        ax3d.set_yticks([])
        for sp in ax3d.spines.values():
            sp.set_visible(True)
            sp.set_edgecolor(OUR_BLUE if is_ours else INK)
            sp.set_linewidth(1.50 if is_ours else 0.75)

        fig.text(
            (xc + 0.5 * w_col) / W_B,
            (y0_3d + h_3d + 0.025) / H_ROW,
            title,
            ha="center", va="bottom", fontsize=8.0, fontweight="bold",
            color=OUR_BLUE if is_ours else INK,
        )

        ax_t = fig.add_axes([xc / W_B, y0_hm / H_ROW, w_col / W_B, h_hm / H_ROW])
        im = ax_t.imshow(
            grid.T, origin="lower", extent=[0.0, 60.0, 0.0, 60.0],
            cmap=DRW_CMAP, vmin=TEMP_VMIN, vmax=TEMP_VMAX,
            aspect="equal", interpolation="bilinear",
        )
        im_ref = im
        _draw_v100_outlines(ax_t)

        ax_t.set_xticks([])
        ax_t.set_yticks([])
        for sp in ax_t.spines.values():
            sp.set_visible(True)
            sp.set_edgecolor(OUR_BLUE if is_ours else INK)
            sp.set_linewidth(1.50 if is_ours else 0.75)

        badge_font = "Arial Narrow"
        if is_ours:
            dt = float(m["tmax_c"]) - base_tmax
            dv_pct = 100.0 * (float(m["vol_cm3"]) - base_vol) / base_vol
            top_txt = f"{m['tmax_c']:.2f}\u00b0C (\u2212{abs(dt):.2f} K)"
            bot_txt = f"{m['vol_cm3']:.2f} cm\u00b3 (\u2212{abs(dv_pct):.1f}%)"
            ax_t.text(
                0.50, 0.966, top_txt, transform=ax_t.transAxes,
                ha="center", va="top", fontsize=7.65, fontfamily=badge_font, fontweight="bold", color=OUR_BLUE,
                bbox=dict(boxstyle="round,pad=0.08", facecolor=WHITE, edgecolor=OUR_BLUE, linewidth=0.80),
                zorder=6,
            )
            ax_t.text(
                0.50, 0.034, bot_txt, transform=ax_t.transAxes,
                ha="center", va="bottom", fontsize=7.65, fontfamily=badge_font, fontweight="bold", color=WHITE,
                bbox=dict(boxstyle="round,pad=0.08", facecolor=OUR_BLUE, edgecolor=WHITE, linewidth=0.45),
                zorder=6,
            )
        else:
            top_txt = f"Tmax {m['tmax_c']:.2f}\u00b0C"
            bot_txt = f"{m['vol_cm3']:.2f} cm\u00b3 Cu"
            ax_t.text(
                0.50, 0.966, top_txt, transform=ax_t.transAxes,
                ha="center", va="top", fontsize=7.65, fontfamily=badge_font, fontweight="bold", color=INK,
                bbox=dict(boxstyle="round,pad=0.09", facecolor=WHITE, edgecolor=INK, linewidth=0.65),
                zorder=6,
            )
            ax_t.text(
                0.50, 0.034, bot_txt, transform=ax_t.transAxes,
                ha="center", va="bottom", fontsize=7.65, fontfamily=badge_font, fontweight="bold", color=WHITE,
                bbox=dict(boxstyle="round,pad=0.09", facecolor=INK, edgecolor="none", alpha=0.86),
                zorder=6,
            )

    assert im_ref is not None
    ax_cb = fig.add_axes([x_cb / W_B, y0_hm / H_ROW, w_cb / W_B, h_hm / H_ROW])
    cbar = fig.colorbar(im_ref, cax=ax_cb)
    cbar.set_ticks([48, 56, 64])
    cbar.ax.set_yticklabels(["48", "56", "64"], fontsize=7.55, color=INK)
    cbar.ax.tick_params(length=2.0, width=0.60, pad=1.5, direction="out", colors=INK)
    cbar.outline.set_edgecolor(INK)
    cbar.outline.set_linewidth(0.70)
    fig.text(
        (x_cb + 0.5 * w_cb + 0.035) / W_B,
        (y0_hm + h_hm + 0.032) / H_ROW,
        "\u00b0C",
        ha="center", va="bottom", fontsize=7.9, fontweight="bold", color=INK,
    )

    return fig


def build_fig13_pins_pair(
    imgs_cu: list[np.ndarray],
    metrics: dict[str, dict],
    comsol_grids: dict[str, np.ndarray],
) -> plt.Figure:
    """Matched 15x15-pin copper heatsink comparison (App. E.2 Fig. 13)."""
    fig = plt.figure(figsize=(W_PINS, H_PINS), facecolor=WHITE, dpi=300)

    specs = [
        ("pfhs_15x15", "Classical 15\u00d715-pin", False),
        ("drwalk_15x15pin_matched", "DR.Walk 15\u00d715-pin", True),
    ]
    base_tmax = float(metrics["pfhs_15x15"]["tmax_c"])
    base_vol = float(metrics["pfhs_15x15"]["vol_cm3"])

    x_left_margin = 0.286
    w_col = 0.812
    x_gap = 0.104
    cb_gap = 0.036
    w_cb = 0.048

    x0_l = x_left_margin
    x0_r = x0_l + w_col + x_gap
    x0_cb = x0_r + w_col + cb_gap

    y0_hm = 0.280
    h_hm = w_col
    y0_3d = y0_hm + h_hm + 0.100
    h_3d = 0.544

    im_ref = None
    col_x0s = [x0_l, x0_r]

    for col, (key, title, is_ours) in enumerate(specs):
        m = metrics[key]
        grid = comsol_grids[key]
        xc = col_x0s[col]

        ax3d = fig.add_axes([xc / W_PINS, y0_3d / H_PINS, w_col / W_PINS, h_3d / H_PINS], facecolor=WHITE)
        img_cu = imgs_cu[col]
        ih, iw = img_cu.shape[:2]
        ax3d.imshow(img_cu, interpolation="lanczos")
        box_aspect = w_col / h_3d
        target_w = ih * box_aspect
        pad_x = max(0.0, 0.5 * (target_w - iw))
        ax3d.set_xlim(-pad_x, iw + pad_x)
        ax3d.set_ylim(ih, 0)
        ax3d.set_aspect("equal", adjustable="box")
        ax3d.set_xticks([])
        ax3d.set_yticks([])
        for sp in ax3d.spines.values():
            sp.set_visible(True)
            sp.set_edgecolor(OUR_BLUE if is_ours else INK)
            sp.set_linewidth(1.50 if is_ours else 0.75)

        fig.text(
            (xc + 0.5 * w_col) / W_PINS,
            (y0_3d + h_3d + 0.042) / H_PINS,
            title,
            ha="center", va="bottom", fontsize=6.75, fontweight="bold",
            color=OUR_BLUE if is_ours else INK,
        )

        ax_t = fig.add_axes([xc / W_PINS, y0_hm / H_PINS, w_col / W_PINS, h_hm / H_PINS])
        im = ax_t.imshow(
            grid.T, origin="lower", extent=[0.0, 60.0, 0.0, 60.0],
            cmap=DRW_CMAP, vmin=TEMP_VMIN, vmax=TEMP_VMAX,
            aspect="equal", interpolation="bilinear",
        )
        im_ref = im
        _draw_v100_outlines(ax_t)

        ax_t.set_xticks([0, 30, 60])
        ax_t.set_xticklabels(["0", "30", "60"], fontsize=6.5, color=INK)
        ax_t.tick_params(axis="x", length=2.2, width=0.65, pad=1.8, direction="out", colors=INK)

        xtlabs = ax_t.get_xticklabels()
        if col == 0:
            xtlabs[-1].set_transform(
                xtlabs[-1].get_transform() + ScaledTranslation(-2.0 / 72.0, 0.0, fig.dpi_scale_trans)
            )
            ax_t.set_yticks([0, 30, 60])
            ax_t.set_yticklabels(["0", "30", "60"], fontsize=6.5, color=INK)
            ax_t.tick_params(axis="y", length=2.2, width=0.65, pad=1.8, direction="out", colors=INK)
            ax_t.set_ylabel("y (mm)", fontsize=6.8, color=INK, labelpad=1.6)
        else:
            xtlabs[0].set_transform(
                xtlabs[0].get_transform() + ScaledTranslation(1.5 / 72.0, 0.0, fig.dpi_scale_trans)
            )
            ax_t.set_yticks([])
            ax_t.tick_params(axis="y", length=0)

        ax_t.set_xlabel("x (mm)", fontsize=6.8, color=INK, labelpad=1.6)

        for sp in ax_t.spines.values():
            sp.set_visible(True)
            sp.set_edgecolor(OUR_BLUE if is_ours else INK)
            sp.set_linewidth(1.50 if is_ours else 0.75)

        if is_ours:
            dt = float(m["tmax_c"]) - base_tmax
            dv_pct = 100.0 * (float(m["vol_cm3"]) - base_vol) / base_vol
            top_txt = f"{m['tmax_c']:.2f}\u00b0C (\u2212{abs(dt):.2f} K)"
            bot_txt = f"{m['vol_cm3']:.2f} cm\u00b3 (\u2212{abs(dv_pct):.1f}%)"
            ax_t.text(
                0.50, 0.962, top_txt, transform=ax_t.transAxes,
                ha="center", va="top", fontsize=6.45, fontweight="bold", color=OUR_BLUE,
                bbox=dict(boxstyle="round,pad=0.09", facecolor=WHITE, edgecolor=OUR_BLUE, linewidth=0.80),
                zorder=6,
            )
            ax_t.text(
                0.50, 0.036, bot_txt, transform=ax_t.transAxes,
                ha="center", va="bottom", fontsize=6.40, fontweight="bold", color=WHITE,
                bbox=dict(boxstyle="round,pad=0.09", facecolor=OUR_BLUE, edgecolor=WHITE, linewidth=0.45),
                zorder=6,
            )
        else:
            top_txt = f"Tmax {m['tmax_c']:.2f}\u00b0C"
            bot_txt = f"{m['vol_cm3']:.2f} cm\u00b3 Cu"
            ax_t.text(
                0.50, 0.962, top_txt, transform=ax_t.transAxes,
                ha="center", va="top", fontsize=6.90, fontweight="bold", color=INK,
                bbox=dict(boxstyle="round,pad=0.10", facecolor=WHITE, edgecolor=INK, linewidth=0.65),
                zorder=6,
            )
            ax_t.text(
                0.50, 0.036, bot_txt, transform=ax_t.transAxes,
                ha="center", va="bottom", fontsize=6.80, fontweight="bold", color=WHITE,
                bbox=dict(boxstyle="round,pad=0.10", facecolor=INK, edgecolor="none", alpha=0.86),
                zorder=6,
            )

    assert im_ref is not None
    ax_cb = fig.add_axes([x0_cb / W_PINS, y0_hm / H_PINS, w_cb / W_PINS, h_hm / H_PINS])
    cbar = fig.colorbar(im_ref, cax=ax_cb)
    cbar.set_ticks([48, 52, 56, 60, 64])
    cbar.ax.set_yticklabels(["48", "52", "56", "60", "64"], fontsize=6.5, color=INK)
    cbar.ax.tick_params(length=2.0, width=0.60, pad=1.5, direction="out", colors=INK)
    cbar.outline.set_edgecolor(INK)
    cbar.outline.set_linewidth(0.70)
    fig.text(
        (x0_cb + 0.5 * w_cb + 0.030) / W_PINS,
        (y0_hm + h_hm + 0.028) / H_PINS,
        "\u00b0C",
        ha="center", va="bottom", fontsize=7.1, fontweight="bold", color=INK,
    )

    return fig


def build_fig9_preview(png_a: Path, png_b: Path, out_path: Path) -> None:
    """Single-column preview combining Fig. 9a and Fig. 9b."""
    cap_h = 0.24
    tot_h = H_ROW + cap_h + 0.04
    fig = plt.figure(figsize=(ICML_COL_W, tot_h), facecolor=WHITE, dpi=300)

    gap = ICML_COL_W - (W_A + W_B)
    y0 = (cap_h + 0.02) / tot_h
    hf = H_ROW / tot_h

    ax_a = fig.add_axes([0.0, y0, W_A / ICML_COL_W, hf])
    ax_a.imshow(imread(png_a))
    ax_a.axis("off")

    ax_b = fig.add_axes([(W_A + gap) / ICML_COL_W, y0, W_B / ICML_COL_W, hf])
    ax_b.imshow(imread(png_b))
    ax_b.axis("off")

    fig.text((0.5 * W_A) / ICML_COL_W, 0.035 / tot_h, "(a) V100 249 W chip stack",
             ha="center", va="bottom", fontsize=7.5, color=INK)
    fig.text((W_A + gap + 0.5 * W_B) / ICML_COL_W, 0.035 / tot_h, "(b) Matched 15-fin pair",
             ha="center", va="bottom", fontsize=7.5, color=INK)

    fig.savefig(out_path, dpi=300, facecolor=WHITE)
    plt.close(fig)


def render_all_v100_figures(
    out_dir: Path,
    *,
    data_dir: Path = DATA_DIR,
    tiles_dir: Path | None = None,
) -> dict[str, tuple[Path, Path]]:
    """Render Fig. 9a, Fig. 9b, and Fig. 13 into ``out_dir``."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tiles_dir = tiles_dir or (data_dir / "render_tiles")

    metrics = json.loads((data_dir / "v100_matched_pairs_comsol.json").read_text(encoding="utf-8"))
    comsol_grids = dict(np.load(data_dir / "v100_matched_pairs_comsol.npz"))

    img_fpfhs = _load_cropped_copper(tiles_dir, "cu_fpfhs_15y.png")
    img_drw_fin = _load_cropped_copper(tiles_dir, "cu_drwalk_15fin.png")
    img_pfhs = _load_cropped_copper(tiles_dir, "cu_pfhs_15x15.png")
    img_drw_pin = _load_cropped_copper(tiles_dir, "cu_drwalk_15x15pin.png")

    apply_drw_style(schematic=False)
    plt.rcParams["font.sans-serif"] = ["Arial", "DejaVu Sans"]

    fig_a = build_fig9a_v100_chip()
    pdf_a, png_a = save_icml_figure(fig_a, out_dir / "fig9a_v100_chip", dpi=300)
    plt.close(fig_a)

    fig_b = build_fig9b_fins_pair([img_fpfhs, img_drw_fin], metrics, comsol_grids)
    pdf_b, png_b = save_icml_figure(fig_b, out_dir / "fig9b_fins_pair", dpi=300)
    plt.close(fig_b)

    fig_c = build_fig13_pins_pair([img_pfhs, img_drw_pin], metrics, comsol_grids)
    pdf_c, png_c = save_icml_figure(fig_c, out_dir / "fig13_pins_pair", dpi=300)
    plt.close(fig_c)

    build_fig9_preview(png_a, png_b, out_dir / "fig9_preview.png")
    return {
        "fig9a_v100_chip": (pdf_a, png_a),
        "fig9b_fins_pair": (pdf_b, png_b),
        "fig13_pins_pair": (pdf_c, png_c),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Render V100 copper heatsink publication figures (Fig. 9a-b, Fig. 13)")
    ap.add_argument("--data-dir", type=Path, default=DATA_DIR)
    ap.add_argument("--tiles-dir", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, default=SUITE_DIR / "outputs" / "figures")
    args = ap.parse_args()

    out = render_all_v100_figures(args.out_dir, data_dir=args.data_dir, tiles_dir=args.tiles_dir)
    for key, (pdf_p, png_p) in out.items():
        print(f"Saved {key}: {pdf_p} & {png_p}")


if __name__ == "__main__":
    main()
