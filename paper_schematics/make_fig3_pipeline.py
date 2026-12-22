#!/usr/bin/env python3
"""Figure 3: Three-stream DR.Walk method pipeline overview (3.25 in x 1.03 in).

Single-column Swiss-grid schematic with STIX serif typography, TrueType Type 42 fonts
(zero Type-3 fonts), and unified palette from drwalk.viz_style:
  - Warm Ochre: Stream 0 (cached observation error e_obs)
  - Cobalt Blue: Stream 1 (primal walk) & Stream 2 (adjoint walk)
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
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from drwalk.viz_style import (
    ACCENT_OCHRE,
    ACCENT_OCHRE_PALE,
    INK,
    MONO_MID,
    OUR_BLUE,
    OUR_BLUE_PALE,
    WHITE,
    apply_drw_style,
)

DEFAULT_OUT_DIR = Path(__file__).resolve().parent / "outputs"

FIG_W = 3.25
FIG_H = 1.03

LW_BOX = 0.75
LW_ACCENT = 0.95
LW_ARROW = 0.80
LW_ANNOT = 0.62
DASH_FROZEN = (0, (3.0, 1.8))
CORNER_R = 0.036
ARROW_STYLE = "-|>,head_length=3.2,head_width=1.8"
ANNOT_ARROW_STYLE = "->,head_length=2.3,head_width=1.5"


def _draw_box(
    ax: plt.Axes,
    x0: float,
    y0: float,
    w: float,
    h: float,
    *,
    facecolor: str = WHITE,
    edgecolor: str = INK,
    lw: float = LW_BOX,
    linestyle: object = "solid",
    zorder: float = 4,
) -> tuple[float, float, float, float]:
    patch = FancyBboxPatch(
        (x0, y0),
        w,
        h,
        boxstyle=f"round,pad=0.0,rounding_size={CORNER_R}",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=lw,
        linestyle=linestyle,
        joinstyle="round",
        zorder=zorder,
    )
    ax.add_patch(patch)
    return (x0, y0, x0 + w, y0 + h)


def _draw_arrow(
    ax: plt.Axes,
    p0: tuple[float, float],
    p1: tuple[float, float],
    *,
    lw: float = LW_ARROW,
    color: str = INK,
    zorder: float = 5,
) -> None:
    ax.add_patch(
        FancyArrowPatch(
            p0,
            p1,
            arrowstyle=ARROW_STYLE,
            color=color,
            linewidth=lw,
            shrinkA=0.0,
            shrinkB=0.0,
            joinstyle="miter",
            capstyle="butt",
            zorder=zorder,
        )
    )


def _draw_annot_arrow(
    ax: plt.Axes,
    p0: tuple[float, float],
    p1: tuple[float, float],
    *,
    lw: float = LW_ANNOT,
    color: str = MONO_MID,
    zorder: float = 6,
) -> None:
    ax.add_patch(
        FancyArrowPatch(
            p0,
            p1,
            arrowstyle=ANNOT_ARROW_STYLE,
            color=color,
            linewidth=lw,
            shrinkA=0.0,
            shrinkB=0.0,
            joinstyle="round",
            capstyle="round",
            zorder=zorder,
        )
    )


def _draw_mixed_centered_baseline(
    ax: plt.Axes,
    renderer: object,
    xc: float,
    y_base: float,
    parts: list[tuple[str, float, str]],
    *,
    zorder: float = 8,
) -> float:
    dpi = ax.figure.dpi
    widths: list[float] = []
    temps = []
    for txt, fs, fw in parts:
        t = ax.text(0.0, y_base, txt, fontsize=fs, fontweight=fw, color=INK, ha="left", va="baseline", zorder=zorder)
        bb = t.get_window_extent(renderer=renderer)
        widths.append(bb.width / dpi)
        temps.append(t)
    total_w = sum(widths)
    cur_x = xc - 0.5 * total_w
    for t, w in zip(temps, widths):
        t.set_x(cur_x)
        cur_x += w
    return total_w


def build_figure() -> plt.Figure:
    apply_drw_style(schematic=True)

    fig = plt.figure(figsize=(FIG_W, FIG_H), dpi=300)
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0.0, FIG_W)
    ax.set_ylim(0.0, FIG_H)
    ax.set_aspect("equal", adjustable="box")
    ax.axis("off")

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()

    x_left, x_right = 0.020, 3.230
    x_mid = 0.5 * (x_left + x_right)

    w_r1_side = 1.090
    w_r1_mid = 0.800
    gap_r1 = 0.115
    x_r1L0, x_r1L1 = x_left, x_left + w_r1_side
    x_r1C0, x_r1C1 = x_r1L1 + gap_r1, x_r1L1 + gap_r1 + w_r1_mid
    x_r1R0, x_r1R1 = x_r1C1 + gap_r1, x_right
    x_r1Lc = 0.5 * (x_r1L0 + x_r1L1)
    x_r1Cc = x_mid
    x_r1Rc = 0.5 * (x_r1R0 + x_r1R1)

    w_r2 = 1.330
    x_r2L0, x_r2L1 = x_left, x_left + w_r2
    x_r2R0, x_r2R1 = x_right - w_r2, x_right
    x_r2Lc = 0.5 * (x_r2L0 + x_r2L1)
    x_r2Rc = 0.5 * (x_r2R0 + x_r2R1)

    y_r3_0, y_r3_1 = 0.015, 0.209
    y_r3_mid = 0.5 * (y_r3_0 + y_r3_1)

    y_r2_0, y_r2_1 = 0.322, 0.607
    y_r2_mid = 0.5 * (y_r2_0 + y_r2_1)

    y_r1_0, y_r1_1 = 0.720, 1.015
    y_r1_mid = 0.5 * (y_r1_0 + y_r1_1)

    y_r1_b1 = y_r1_mid + 0.013
    y_r1_b2 = y_r1_mid - 0.105
    y_r2_b1 = y_r2_mid + 0.027
    y_r2_b2 = y_r2_mid - 0.091

    _draw_box(ax, x_r1L0, y_r1_0, w_r1_side, y_r1_1 - y_r1_0, linestyle=DASH_FROZEN)
    ax.text(x_r1Lc, y_r1_b1, r"Primal prior$\,\to\,\tilde{u}$", fontsize=7.9, color=INK, ha="center", va="baseline", zorder=8)
    ax.text(x_r1Lc, y_r1_b2, "frozen, smooth \u00b7 \u00a73.1\u20133.2", fontsize=6.9, color=INK, ha="center", va="baseline", zorder=8)

    _draw_box(ax, x_r1C0, y_r1_0, w_r1_mid, y_r1_1 - y_r1_0, facecolor=ACCENT_OCHRE_PALE, edgecolor=ACCENT_OCHRE, lw=LW_ACCENT)
    _draw_mixed_centered_baseline(ax, renderer, x_r1Cc, y_r1_b1, [("Stream 0", 7.9, "bold"), (" \u00b7 \u00a74.3", 6.9, "normal")])
    ax.text(x_r1Cc, y_r1_b2, r"cache $\hat{e}_{\mathrm{obs}}$", fontsize=7.3, color=INK, ha="center", va="baseline", zorder=8)

    _draw_box(ax, x_r1R0, y_r1_0, w_r1_side, y_r1_1 - y_r1_0, linestyle=DASH_FROZEN)
    ax.text(x_r1Rc, y_r1_b1, r"Adjoint prior$\,\to\,\tilde{\lambda}$", fontsize=7.9, color=INK, ha="center", va="baseline", zorder=8)
    ax.text(x_r1Rc, y_r1_b2, r"given $\hat{e}_{\mathrm{obs}}$" + " \u00b7 \u00a74.3", fontsize=6.9, color=INK, ha="center", va="baseline", zorder=8)

    _draw_arrow(ax, (x_r1L1, y_r1_mid), (x_r1C0, y_r1_mid))
    _draw_arrow(ax, (x_r1C1, y_r1_mid), (x_r1R0, y_r1_mid))

    _draw_box(ax, x_r2L0, y_r2_0, w_r2, y_r2_1 - y_r2_0, facecolor=OUR_BLUE_PALE, edgecolor=OUR_BLUE, lw=LW_ACCENT)
    ax.text(x_r2Lc, y_r2_b1, "Stream 1: primal walk", fontsize=7.9, fontweight="bold", color=INK, ha="center", va="baseline", zorder=8)
    _draw_mixed_centered_baseline(ax, renderer, x_r2Lc, y_r2_b2, [(r"unbiased $u,\,\nabla u$", 7.4, "normal"), (" \u00b7 \u00a73.1", 6.9, "normal")])

    _draw_box(ax, x_r2R0, y_r2_0, w_r2, y_r2_1 - y_r2_0, facecolor=OUR_BLUE_PALE, edgecolor=OUR_BLUE, lw=LW_ACCENT)
    ax.text(x_r2Rc, y_r2_b1, "Stream 2: adjoint walk", fontsize=7.9, fontweight="bold", color=INK, ha="center", va="baseline", zorder=8)
    _draw_mixed_centered_baseline(ax, renderer, x_r2Rc, y_r2_b2, [(r"unbiased $\lambda,\,\nabla\lambda$", 7.4, "normal"), (" \u00b7 \u00a74.3", 6.9, "normal")])

    _draw_arrow(ax, (x_r2Lc, y_r1_0), (x_r2Lc, y_r2_1))
    _draw_arrow(ax, (x_r2Rc, y_r1_0), (x_r2Rc, y_r2_1))

    t_indep = ax.text(x_mid, y_r2_mid, "indep.", fontsize=6.9, color=INK, ha="center", va="center", zorder=8)
    bb_indep = t_indep.get_window_extent(renderer=renderer)
    indep_hw = 0.5 * (bb_indep.width / fig.dpi)
    indep_hh = 0.5 * (bb_indep.height / fig.dpi)

    _draw_annot_arrow(ax, (x_mid, y_r2_mid + indep_hh + 0.025), (x_mid, y_r1_0 - 0.030))
    _draw_annot_arrow(ax, (x_mid - indep_hw - 0.026, y_r2_mid), (x_r2L1 + 0.030, y_r2_mid))
    _draw_annot_arrow(ax, (x_mid + indep_hw + 0.026, y_r2_mid), (x_r2R0 - 0.030, y_r2_mid))

    _draw_arrow(ax, (x_r2Lc, y_r2_0), (x_r2Lc, y_r3_1))
    _draw_arrow(ax, (x_r2Rc, y_r2_0), (x_r2Rc, y_r3_1))

    _draw_box(ax, x_left, y_r3_0, x_right - x_left, y_r3_1 - y_r3_0)
    ax.text(
        x_mid,
        y_r3_mid - 0.002,
        r"First-order shape gradient $\nabla_\theta\mathcal{J}\,$" + " (\u00a74.1\u20134.2)" + r"$\,\to\,$update $\theta$",
        fontsize=7.9,
        color=INK,
        ha="center",
        va="center",
        zorder=8,
    )
    return fig


def render(out_dir: Path = DEFAULT_OUT_DIR, *, save_png: bool = False) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fig = build_figure()
    pdf_path = out_dir / "fig3_pipeline.pdf"
    fig.savefig(pdf_path, bbox_inches=None)
    if save_png:
        fig.savefig(out_dir / "fig3_pipeline.png", dpi=300, bbox_inches=None)
    plt.close(fig)
    return pdf_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Figure 3 three-stream pipeline schematic.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Output directory for PDF.")
    parser.add_argument("--png", action="store_true", help="Also export a 300 DPI PNG.")
    args = parser.parse_args()
    pdf_path = render(args.out_dir, save_png=args.png)
    print(f"Saved: {pdf_path}")


if __name__ == "__main__":
    main()
