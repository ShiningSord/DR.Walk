#!/usr/bin/env python3
"""Figure 4(a) (`fig3a_interface_c0.pdf`): Matching interface values across Gamma_I (Thm. 3.1).

Exact panel size: 1.90 in x 1.52 in (aligns with fig3b_biharmonic_lift.pdf).
Uses unified DR.Walk publication palette from drwalk.viz_style (zero Type-3 fonts).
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
from matplotlib.patches import Circle

from drwalk.viz_style import (
    BAD_RED,
    INK,
    MONO_MID,
    OUR_BLUE,
    OUR_BLUE_PALE,
    RULE,
    WHITE,
    apply_drw_style,
)

DEFAULT_OUT_DIR = Path(__file__).resolve().parent / "outputs"

FIG_W = 1.90
FIG_H = 1.52
Y_DIV = 0.75


def build_figure() -> plt.Figure:
    apply_drw_style(schematic=True)

    fig = plt.figure(figsize=(FIG_W, FIG_H))
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0.0, FIG_W)
    ax.set_ylim(0.0, FIG_H)
    ax.set_aspect("equal")
    ax.axis("off")

    x_i = 0.84
    x_min, x_max = 0.03, FIG_W - 0.03

    ax.plot([x_min, x_max], [Y_DIV, Y_DIV], color=RULE, lw=0.65, solid_capstyle="butt", zorder=2)

    y_hdr = 1.415
    ax.text(0.43, y_hdr, r"$\Omega_1,\, k_1$", fontsize=9.6, color=INK, ha="center", va="center", zorder=6)
    ax.text(x_i, y_hdr, r"$\Gamma_I$", fontsize=10.2, color=INK, ha="center", va="center", zorder=6)
    ax.text(1.36, y_hdr, r"$\Omega_2,\, k_2$", fontsize=9.6, color=INK, ha="center", va="center", zorder=6)

    ax.plot([x_i, x_i], [Y_DIV + 0.04, 1.32], color=INK, lw=0.90, dashes=(3.2, 2.0), zorder=2)

    xl = np.linspace(0.09, x_i, 60)
    xr = np.linspace(x_i, 1.81, 60)
    tl = (xl - xl[0]) / (x_i - xl[0])
    tr = (xr - x_i) / (xr[-1] - x_i)
    yl_top = 0.98 + 0.255 * (tl**1.25)
    yr_top = 0.90 - 0.055 * (tr**1.15)

    ax.plot(xl, yl_top, color=BAD_RED, lw=2.0, solid_capstyle="round", zorder=4)
    ax.plot(xr, yr_top, color=BAD_RED, lw=2.0, solid_capstyle="round", zorder=4)
    ax.scatter(x_i, yl_top[-1], s=26, facecolor=BAD_RED, edgecolor=WHITE, lw=0.75, zorder=6)
    ax.scatter(x_i, yr_top[0], s=28, facecolor=WHITE, edgecolor=BAD_RED, lw=1.35, zorder=6)

    x_arr = x_i + 0.075
    ax.annotate(
        "",
        xy=(x_arr, yr_top[0] + 0.012),
        xytext=(x_arr, yl_top[-1] - 0.012),
        arrowprops=dict(arrowstyle="<->", color=BAD_RED, lw=0.95, mutation_scale=6.5, shrinkA=0, shrinkB=0),
        zorder=5,
    )
    ax.text(x_arr + 0.06, 0.5 * (yl_top[-1] + yr_top[0]) - 0.008, r"$[\![\tilde{u}]\!]\neq 0$", fontsize=9.8, color=INK, ha="left", va="center", zorder=6)
    ax.text(1.84, 1.235, r"$\times$ Dipole", fontsize=9.8, color=BAD_RED, ha="right", va="center", zorder=6)

    ax.plot([x_i, x_i], [0.045, Y_DIV - 0.04], color=INK, lw=0.90, dashes=(3.2, 2.0), zorder=2)

    yc = 0.375
    r_ball = 0.195
    ax.add_patch(Circle((x_i, yc), r_ball, facecolor=OUR_BLUE_PALE, edgecolor="none", alpha=0.92, zorder=1.5))
    ax.add_patch(Circle((x_i, yc), r_ball, facecolor="none", edgecolor=MONO_MID, lw=0.85, linestyle=(0, (3.0, 1.9)), zorder=3))

    yl_bot = yc - 0.275 * ((x_i - xl) / (x_i - xl[0])) ** 1.08
    yr_bot = yc - 0.125 * (tr**1.15)
    ax.plot(xl, yl_bot, color=OUR_BLUE, lw=2.1, solid_capstyle="round", zorder=4)
    ax.plot(xr, yr_bot, color=OUR_BLUE, lw=2.1, solid_capstyle="round", zorder=4)

    for deg in (136.0, 42.0):
        rad = np.deg2rad(deg)
        r0, r1 = 0.040, r_ball - 0.012
        ax.annotate(
            "",
            xy=(x_i + r1 * np.cos(rad), yc + r1 * np.sin(rad)),
            xytext=(x_i + r0 * np.cos(rad), yc + r0 * np.sin(rad)),
            arrowprops=dict(arrowstyle="-|>", color=OUR_BLUE, lw=1.15, mutation_scale=7.5, shrinkA=0, shrinkB=0),
            zorder=5,
        )

    ax.scatter(x_i, yc, s=32, facecolor=OUR_BLUE, edgecolor=WHITE, lw=0.85, zorder=6)
    ax.text(0.07, 0.645, r"$[\![\tilde{u}]\!]=0$", fontsize=9.8, color=INK, ha="left", va="center", zorder=6)
    ax.text(1.84, 0.645, r"$\checkmark$ Flux kink", fontsize=9.8, color=OUR_BLUE, ha="right", va="center", zorder=6)
    ax.text(1.45, 0.105, r"$p_m\,\propto\,\alpha_m k_m$", fontsize=9.6, color=INK, ha="center", va="center", zorder=6)
    return fig


def render(out_dir: Path = DEFAULT_OUT_DIR, *, save_png: bool = False) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fig = build_figure()
    pdf_path = out_dir / "fig3a_interface_c0.pdf"
    fig.savefig(pdf_path, bbox_inches=None)
    if save_png:
        fig.savefig(out_dir / "fig3a_interface_c0.png", dpi=300, bbox_inches=None)
    plt.close(fig)
    return pdf_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Figure 4(a) interface continuity schematic.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Output directory for PDF.")
    parser.add_argument("--png", action="store_true", help="Also export a 300 DPI PNG.")
    args = parser.parse_args()
    pdf_path = render(args.out_dir, save_png=args.png)
    print(f"Saved: {pdf_path}")


if __name__ == "__main__":
    main()
