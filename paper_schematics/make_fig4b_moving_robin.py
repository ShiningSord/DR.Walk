#!/usr/bin/env python3
"""Figure 5(b) (`fig4b_moving_robin.pdf`): Moving a Robin wall via weak shape calculus.

Pure-white 1.90 x 1.48 in canvas (matching fig4a_frozen_load.pdf) using drwalk.viz_style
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
from matplotlib.patches import FancyArrowPatch, Polygon
from matplotlib.path import Path as MplPath

from drwalk.viz_style import (
    BAD_RED,
    INK,
    INK_SUB,
    MONO_MID,
    OUR_BLUE,
    RULE,
    WHITE,
    apply_drw_style,
    halo_effect,
)

DEFAULT_OUT_DIR = Path(__file__).resolve().parent / "outputs"

FIG_W, FIG_H = 1.90, 1.48


def _draw_white_alpha_fade(
    ax: plt.Axes,
    x0: float,
    x1: float,
    y_bot: float,
    y_top: float,
    power: float = 1.15,
    zorder: float = 2.8,
) -> None:
    t = np.linspace(0.0, 1.0, 256)[:, None]
    alpha = t**power
    rgba = np.ones((256, 4, 4), dtype=float)
    rgba[:, :, 3] = alpha
    ax.imshow(rgba, extent=[x0, x1, y_bot, y_top], origin="lower", aspect="auto", interpolation="bicubic", zorder=zorder)


def build_figure() -> plt.Figure:
    apply_drw_style(schematic=True)
    fig = plt.figure(figsize=(FIG_W, FIG_H))
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0.0, FIG_W)
    ax.set_ylim(0.0, FIG_H)
    ax.set_aspect("equal", adjustable="box")
    ax.axis("off")

    x_left, x_right = 0.09, 1.81
    cx = 0.5 * FIG_W

    r_curv = 1.58
    y_apex = 0.94
    cy = y_apex - r_curv
    dx_half = 0.5 * (x_right - x_left)
    theta_span = np.arcsin(dx_half / r_curv)
    angs = np.linspace(0.5 * np.pi - theta_span, 0.5 * np.pi + theta_span, 200)
    arc_x = cx + r_curv * np.cos(angs)
    arc_y = cy + r_curv * np.sin(angs)

    dr = 0.19
    r_shift = r_curv + dr
    theta_span_p = np.arcsin(dx_half / r_shift)
    angs_p = np.linspace(0.5 * np.pi - theta_span_p, 0.5 * np.pi + theta_span_p, 200)
    arc2_x = cx + r_shift * np.cos(angs_p)
    arc2_y = cy + r_shift * np.sin(angs_p)

    y_obs_top = 1.45
    obs_hatch_verts = np.vstack([np.column_stack([arc2_x, arc2_y]), [[x_left, y_obs_top], [x_right, y_obs_top]]])
    hatch_clip = Polygon(obs_hatch_verts, closed=True, facecolor="none", edgecolor="none")
    ax.add_patch(hatch_clip)
    for offset in np.arange(-1.0, 2.3, 0.11):
        hx = np.array([x_left, x_right])
        hy = hx - offset + 0.72
        (line,) = ax.plot(hx, hy, color=RULE, linewidth=0.55, alpha=0.80, zorder=2)
        line.set_clip_path(hatch_clip)

    _draw_white_alpha_fade(ax, x0=x_left - 0.02, x1=x_right + 0.02, y_bot=1.18, y_top=y_obs_top, power=1.2, zorder=2.8)

    sweep_tint = "#F3F4F6"
    ribbon_verts = np.vstack([np.column_stack([arc_x, arc_y]), np.column_stack([arc2_x[::-1], arc2_y[::-1]])])
    ax.add_patch(Polygon(ribbon_verts, closed=True, facecolor=sweep_tint, edgecolor="none", zorder=3))

    ax.plot(arc_x, arc_y, color=INK, linewidth=2.0, solid_capstyle="round", zorder=6)
    ax.plot(arc2_x, arc2_y, color=INK_SUB, linewidth=1.3, linestyle=(0, (4.0, 2.5)), dash_capstyle="round", zorder=5)

    xb = np.array([cx, y_apex])
    n_tip = xb + np.array([0.0, dr + 0.25])
    ax.add_patch(
        FancyArrowPatch(tuple(xb), tuple(n_tip), arrowstyle="-|>,head_length=4.8,head_width=2.6", color=BAD_RED, linewidth=1.70, shrinkA=2.0, shrinkB=0.0, zorder=8)
    )
    ax.scatter([xb[0]], [xb[1]], s=28, facecolor=INK, edgecolor=WHITE, linewidth=0.90, zorder=10)
    ax.text(xb[0] + 0.08, n_tip[1] - 0.055, r"$V_n\mathbf{n}$", fontsize=10.5, color=BAD_RED, fontweight="bold", ha="left", va="center", zorder=10, path_effects=halo_effect(2.0, WHITE))
    ax.text(xb[0] - 0.08, xb[1] + 0.095, r"$\mathbf{x}_b$", fontsize=10.2, color=INK, ha="right", va="center", zorder=10, path_effects=halo_effect(1.6, sweep_tint))

    r_tan = r_curv - 0.165
    d_ang_arrow = np.deg2rad(15.2)
    d_ang_probe = np.deg2rad(9.4)
    t_angs = np.linspace(0.5 * np.pi - d_ang_arrow, 0.5 * np.pi + d_ang_arrow, 90)
    tx = cx + r_tan * np.cos(t_angs)
    ty = cy + r_tan * np.sin(t_angs)

    x_mid = np.array([cx, cy + r_tan])
    ax.plot([xb[0], x_mid[0]], [xb[1], x_mid[1]], color=MONO_MID, linewidth=0.85, linestyle=(0, (2.2, 1.9)), zorder=5)

    tan_path = MplPath(np.column_stack([tx, ty]))
    ax.add_patch(
        FancyArrowPatch(path=tan_path, arrowstyle="<|-|>,head_length=4.4,head_width=2.3", color=OUR_BLUE, linewidth=1.70, joinstyle="miter", zorder=7)
    )
    for ang_p, is_center in [(0.5 * np.pi - d_ang_probe, False), (0.5 * np.pi, True), (0.5 * np.pi + d_ang_probe, False)]:
        px = cx + r_tan * np.cos(ang_p)
        py = cy + r_tan * np.sin(ang_p)
        ax.scatter(
            [px],
            [py],
            s=22 if is_center else 19,
            facecolor=OUR_BLUE if is_center else WHITE,
            edgecolor=WHITE if is_center else OUR_BLUE,
            linewidth=0.85 if is_center else 1.25,
            zorder=9,
        )

    ax.text(cx, 0.54, r"$\nabla_\Gamma u,\;\nabla_\Gamma \lambda$", fontsize=10.4, color=OUR_BLUE, ha="center", va="center", zorder=10)
    ax.text(0.10, 0.60, r"$\mathcal{S}\subset\Gamma_R$", fontsize=10.0, color=INK, ha="left", va="top", zorder=10)
    ax.text(1.58, 1.07, r"$\mathcal{S}'$", fontsize=10.2, color=INK, ha="left", va="bottom", zorder=10, path_effects=halo_effect(1.8, WHITE))
    ax.text(0.11, 0.22, r"$\Omega$", fontsize=10.5, color=INK, ha="left", va="center", zorder=9)
    ax.text(1.45, 0.22, r"$H = -H_{\mathrm{obj}}$", fontsize=10.0, color=INK, ha="center", va="center", zorder=9)
    return fig


def render(out_dir: Path = DEFAULT_OUT_DIR, *, save_png: bool = False) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fig = build_figure()
    pdf_path = out_dir / "fig4b_moving_robin.pdf"
    fig.savefig(pdf_path, dpi=300, bbox_inches=None)
    if save_png:
        fig.savefig(out_dir / "fig4b_moving_robin.png", dpi=300, bbox_inches=None)
    plt.close(fig)
    return pdf_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Figure 5(b) moving Robin wall schematic.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Output directory for PDF.")
    parser.add_argument("--png", action="store_true", help="Also export a 300 DPI PNG.")
    args = parser.parse_args()
    pdf_path = render(args.out_dir, save_png=args.png)
    print(f"Saved: {pdf_path}")


if __name__ == "__main__":
    main()
