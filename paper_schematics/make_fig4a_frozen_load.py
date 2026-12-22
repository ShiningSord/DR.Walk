#!/usr/bin/env python3
"""Figure 5(a) (`fig4a_frozen_load.pdf`): Reusing sensor errors via cached boundary lookup.

Pure-white 1.90 x 1.48 in canvas (matching fig4b_moving_robin.pdf) using drwalk.viz_style
with STIX serif math and TrueType Type 42 fonts (zero Type-3 fonts).
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/drwalk_mpl_cache")

if importlib.util.find_spec("drwalk") is None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, Rectangle

from drwalk.viz_style import (
    ACCENT_OCHRE,
    INK,
    MONO_MID,
    OUR_BLUE,
    WHITE,
    apply_drw_style,
    halo_effect,
)

DEFAULT_OUT_DIR = Path(__file__).resolve().parent / "outputs"

FIG_W, FIG_H = 1.90, 1.48

CELL_FILLS = [
    "#E1E5EB",
    "#F1F3F6",
    "#FCEBD2",  # warm ochre tint for active cell Q_j
    "#D7DCE3",
    "#F6F7F9",
    "#E6E9EE",
]
ACTIVE_CELL = 2


def _build_wost_chain(
    start: tuple[float, float],
    polar_steps: list[tuple[float, float]],
    hit: tuple[float, float],
) -> tuple[list[tuple[float, float]], list[tuple[tuple[float, float], float]]]:
    pts = [start]
    balls: list[tuple[tuple[float, float], float]] = []
    cx, cy = start
    for radius, angle_deg in polar_steps:
        balls.append(((cx, cy), radius))
        rad = np.deg2rad(angle_deg)
        cx = cx + radius * float(np.cos(rad))
        cy = cy + radius * float(np.sin(rad))
        pts.append((cx, cy))
    pts.append(hit)
    return pts, balls


def _draw_adjoint_walk(
    ax: plt.Axes,
    pts: list[tuple[float, float]],
    balls: list[tuple[tuple[float, float], float]],
    hit_ring_color: str = OUR_BLUE,
) -> None:
    for (cx, cy), radius in balls:
        ax.add_patch(
            Circle((cx, cy), radius, facecolor="none", edgecolor=MONO_MID, linewidth=0.68, linestyle=(0, (2.3, 1.9)), alpha=0.65, zorder=3)
        )
    xs, ys = zip(*pts[:-1])
    ax.plot(xs, ys, color=OUR_BLUE, linewidth=1.55, solid_joinstyle="round", solid_capstyle="round", zorder=5)
    ax.add_patch(
        FancyArrowPatch(pts[-2], pts[-1], arrowstyle="-|>,head_length=4.2,head_width=2.3", color=OUR_BLUE, linewidth=1.55, shrinkA=0.0, shrinkB=2.8, zorder=6)
    )
    ax.scatter([pts[0][0]], [pts[0][1]], s=24, facecolor=OUR_BLUE, edgecolor=WHITE, linewidth=0.80, zorder=7)
    if len(pts) > 2:
        mx, my = zip(*pts[1:-1])
        ax.scatter(mx, my, s=15, facecolor=WHITE, edgecolor=OUR_BLUE, linewidth=1.05, zorder=7)
    ax.scatter([pts[-1][0]], [pts[-1][1]], s=28, facecolor=WHITE, edgecolor=hit_ring_color, linewidth=1.40, zorder=10)


def build_figure() -> plt.Figure:
    apply_drw_style(schematic=True)
    fig = plt.figure(figsize=(FIG_W, FIG_H))
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0.0, FIG_W)
    ax.set_ylim(0.0, FIG_H)
    ax.set_aspect("equal", adjustable="box")
    ax.axis("off")

    x_left, x_right = 0.09, 1.81
    y_wall = 1.09
    cell_h = 0.26
    n_cells = len(CELL_FILLS)
    cell_w = (x_right - x_left) / n_cells

    for k, fill in enumerate(CELL_FILLS):
        cx0 = x_left + k * cell_w
        ax.add_patch(
            Rectangle((cx0, y_wall), cell_w, cell_h, facecolor=fill, edgecolor=WHITE if k == ACTIVE_CELL else INK, linewidth=0.65, zorder=4)
        )
    ax.plot([x_left, x_right], [y_wall, y_wall], color=INK, linewidth=1.80, solid_capstyle="butt", zorder=6)

    qj_x0 = x_left + ACTIVE_CELL * cell_w
    qj_xc = qj_x0 + 0.5 * cell_w
    pad = 0.011
    ax.add_patch(
        Rectangle((qj_x0 - pad, y_wall - pad), cell_w + 2 * pad, cell_h + 2 * pad, facecolor=CELL_FILLS[ACTIVE_CELL], edgecolor=ACCENT_OCHRE, linewidth=2.0, joinstyle="miter", zorder=8)
    )
    ax.text(qj_xc, y_wall + 0.5 * cell_h - 0.005, r"$Q_j$", fontsize=10.5, color=INK, fontweight="bold", ha="center", va="center", zorder=9)
    ax.text(x_left + 0.01, y_wall - 0.065, r"$\Gamma_{\mathrm{obs}}$", fontsize=10.2, color=INK, ha="left", va="top", zorder=9)
    ax.text(x_left + 0.02, 0.22, r"$\Omega$", fontsize=10.5, color=INK, ha="left", va="center", zorder=9)

    w1_pts, w1_balls = _build_wost_chain(start=(0.44, 0.31), polar_steps=[(0.16, 36.0), (0.23, 108.0)], hit=(0.535, y_wall))
    _draw_adjoint_walk(ax, w1_pts, w1_balls, hit_ring_color=OUR_BLUE)

    w2_pts, w2_balls = _build_wost_chain(start=(1.22, 0.30), polar_steps=[(0.16, 136.0), (0.22, 120.0)], hit=(qj_xc + 0.01, y_wall))
    _draw_adjoint_walk(ax, w2_pts, w2_balls, hit_ring_color=ACCENT_OCHRE)

    ax.add_patch(
        FancyArrowPatch(
            (qj_x0 + cell_w - 0.005, y_wall - 0.018),
            (1.13, 0.915),
            connectionstyle="arc3,rad=0.22",
            arrowstyle="-|>,head_length=4.0,head_width=2.2",
            color=ACCENT_OCHRE,
            linewidth=1.40,
            shrinkA=2.0,
            shrinkB=1.5,
            zorder=9,
        )
    )
    ax.text(1.18, 0.94, r"$\boldsymbol{O}(\mathbf{1})$", fontsize=10.2, color=OUR_BLUE, fontweight="bold", ha="left", va="center", zorder=10, path_effects=halo_effect(1.6, WHITE))
    ax.text(1.18, 0.775, r"$\hat{e}_{\mathrm{obs}}(Q_j)$", fontsize=10.2, color=INK, ha="left", va="center", zorder=10, path_effects=halo_effect(1.6, WHITE))
    return fig


def render(out_dir: Path = DEFAULT_OUT_DIR, *, save_png: bool = False) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fig = build_figure()
    pdf_path = out_dir / "fig4a_frozen_load.pdf"
    fig.savefig(pdf_path, dpi=300, bbox_inches=None)
    if save_png:
        fig.savefig(out_dir / "fig4a_frozen_load.png", dpi=300, bbox_inches=None)
    plt.close(fig)
    return pdf_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Figure 5(a) cached-load lookup schematic.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Output directory for PDF.")
    parser.add_argument("--png", action="store_true", help="Also export a 300 DPI PNG.")
    args = parser.parse_args()
    pdf_path = render(args.out_dir, save_png=args.png)
    print(f"Saved: {pdf_path}")


if __name__ == "__main__":
    main()
