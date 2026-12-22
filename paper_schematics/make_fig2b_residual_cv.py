#!/usr/bin/env python3
"""Figure 2(b): Residual control variate on one step in a unit ball.

Two-accent publication schematic using drwalk.viz_style:
  - Quiet charcoal Raw baseline (INK_SUB) + outer variance bracket.
  - Terracotta Red (BAD_RED) dashed biased Prior (mean 26).
  - Cobalt Blue (OUR_BLUE) bold DR.Walk + inner variance bracket.

Exact panel canvas: 1.85 in x 1.55 in (matching fig2a_wost.pdf).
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

from drwalk.viz_style import (
    BAD_RED,
    BAD_RED_LIGHT,
    INK,
    INK_SUB,
    MONO_LIGHT,
    OUR_BLUE,
    OUR_BLUE_LIGHT,
    RULE,
    WHITE,
    apply_drw_style,
)

DEFAULT_OUT_DIR = Path(__file__).resolve().parent / "outputs"


def _draw_spread_bracket(
    ax: plt.Axes,
    x: float,
    y_lo: float,
    y_hi: float,
    color: str,
    fill_color: str,
    fill_alpha: float,
    lw: float,
    cap_half: float = 0.062,
    bar_half: float = 0.036,
    zorder: float = 4.0,
) -> None:
    """Draw a vertical spread bar with end caps and midpoint dot."""
    ax.fill_between(
        [x - bar_half, x + bar_half],
        [y_lo, y_lo],
        [y_hi, y_hi],
        color=fill_color,
        alpha=fill_alpha,
        edgecolor="none",
        zorder=zorder - 0.5,
    )
    ax.plot([x, x], [y_lo, y_hi], color=color, lw=lw, solid_capstyle="butt", zorder=zorder)
    ax.plot([x - cap_half, x + cap_half], [y_lo, y_lo], color=color, lw=lw * 0.9, zorder=zorder)
    ax.plot([x - cap_half, x + cap_half], [y_hi, y_hi], color=color, lw=lw * 0.9, zorder=zorder)
    ax.plot(
        x,
        0.5 * (y_lo + y_hi),
        marker="o",
        ms=2.6,
        mfc=WHITE,
        mec=color,
        mew=0.95,
        zorder=zorder + 0.4,
    )


def render(out_dir: Path = DEFAULT_OUT_DIR, *, save_png: bool = False) -> Path:
    apply_drw_style(schematic=True)

    z1 = np.array([-1.0, 0.0, 1.0])
    prior = 26.0 + 2.0 * z1
    raw = 20.0 + 4.0 * z1
    drwalk = raw - (prior - 26.0)

    fig = plt.figure(figsize=(1.85, 1.55))
    ax = fig.add_axes([0.265, 0.245, 0.720, 0.715])

    x_min, x_max = -1.14, 2.08
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(14.8, 29.8)
    ax.spines["bottom"].set_bounds(-1.14, 1.05)
    ax.spines["left"].set_bounds(15.2, 28.4)

    ax.set_xticks([-1, 0, 1])
    ax.set_xticklabels([r"$-1$", r"$0$", r"$1$"])
    ax.set_yticks([16, 20, 24, 28])
    ax.tick_params(axis="both", labelsize=9.0, colors=INK, pad=2.4, length=2.6)

    x_zero_frac = (0.0 - x_min) / (x_max - x_min)
    ax.set_xlabel(r"Exit coordinate $z_1$", fontsize=10.0, color=INK, labelpad=2.4, x=x_zero_frac)
    ax.set_ylabel("Temperature", fontsize=10.0, color=INK, labelpad=2.6)

    ax.plot([-1.14, 0.0], [20.0, 20.0], color=INK_SUB, lw=0.85, ls=(0, (1.6, 1.8)), zorder=1.5)
    ax.plot([-1.14, 0.0], [26.0, 26.0], color=BAD_RED_LIGHT, lw=0.75, ls=(0, (1.6, 1.8)), zorder=1.2)

    x_drw_bar = 1.38
    x_raw_bar = 1.72

    ax.plot([1.04, x_drw_bar - 0.065], [22.0, 22.0], color=OUR_BLUE_LIGHT, lw=0.70, ls=":", alpha=0.85, zorder=1.3)
    ax.plot([1.04, x_raw_bar - 0.065], [24.0, 24.0], color=RULE, lw=0.75, ls=":", alpha=0.90, zorder=1.3)
    ax.plot([-0.96, x_drw_bar - 0.065], [18.0, 18.0], color=OUR_BLUE_LIGHT, lw=0.65, ls=":", alpha=0.45, zorder=1.1)
    ax.plot([-0.96, x_raw_bar - 0.065], [16.0, 16.0], color=RULE, lw=0.70, ls=":", alpha=0.65, zorder=1.1)

    _draw_spread_bracket(ax, x=x_drw_bar, y_lo=18.0, y_hi=22.0, color=OUR_BLUE, fill_color=OUR_BLUE_LIGHT, fill_alpha=0.30, lw=2.0, zorder=4.2)
    _draw_spread_bracket(ax, x=x_raw_bar, y_lo=16.0, y_hi=24.0, color=INK_SUB, fill_color=MONO_LIGHT, fill_alpha=0.75, lw=1.45, zorder=4.0)

    ax.plot(z1, prior, color=BAD_RED, lw=1.85, ls=(0, (3.8, 2.0)), marker="o", ms=3.2, mfc=BAD_RED, mec=WHITE, mew=0.45, markevery=[0, 2], zorder=3.2)
    ax.plot(0.0, 26.0, marker="o", ms=3.9, mfc=WHITE, mec=BAD_RED, mew=1.15, zorder=4.2)
    ax.plot(z1, raw, color=INK_SUB, lw=1.45, ls="-", marker="o", ms=3.0, mfc=INK_SUB, mec=WHITE, mew=0.45, markevery=[0, 2], zorder=3.5)
    ax.plot(z1, drwalk, color=OUR_BLUE, lw=2.30, ls="-", marker="o", ms=3.6, mfc=OUR_BLUE, mec=WHITE, mew=0.50, markevery=[0, 2], zorder=4.0)
    ax.plot(0.0, 20.0, marker="o", ms=4.8, mfc=INK, mec=WHITE, mew=0.75, zorder=5.0)

    ax.text(-0.98, 27.75, "Prior (26)", fontsize=9.8, color=BAD_RED, ha="left", va="bottom", zorder=6)
    ax.text(-1.00, 20.75, "Mean 20", fontsize=9.5, color=INK, ha="left", va="bottom", zorder=6)
    ax.text(0.42, 23.20, "Raw", fontsize=9.6, color=INK, ha="center", va="bottom", zorder=6)
    ax.text(0.52, 19.45, "DR.Walk", fontsize=9.5, color=OUR_BLUE, fontweight="bold", ha="center", va="top", zorder=6)
    ax.text(0.5 * (x_drw_bar + x_raw_bar), 26.20, "4× less\nvar.", fontsize=9.2, color=OUR_BLUE, fontweight="bold", ha="center", va="center", linespacing=1.03, zorder=6.5)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = out_dir / "fig2b_residual_cv.pdf"
    fig.savefig(pdf_path, dpi=300, bbox_inches=None)
    if save_png:
        fig.savefig(out_dir / "fig2b_residual_cv.png", dpi=300, bbox_inches=None)
    plt.close(fig)
    return pdf_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Figure 2(b) residual CV schematic.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Output directory for PDF.")
    parser.add_argument("--png", action="store_true", help="Also export a 300 DPI PNG.")
    args = parser.parse_args()
    pdf_path = render(args.out_dir, save_png=args.png)
    print(f"Saved: {pdf_path}")


if __name__ == "__main__":
    main()
