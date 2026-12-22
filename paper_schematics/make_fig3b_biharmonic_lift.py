#!/usr/bin/env python3
"""Figure 4(b) (`fig3b_biharmonic_lift.pdf`): Filtering grid noise via biharmonic lift (Prop. 3.2).

Exact panel size: 1.90 in x 1.52 in (aligns with fig3a_interface_c0.pdf).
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

from drwalk.viz_style import (
    BAD_RED,
    INK,
    INK_SUB,
    MONO_MID,
    OUR_BLUE,
    OUR_BLUE_LIGHT,
    RULE,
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

    x_min, x_max = 0.03, FIG_W - 0.03
    ax.plot([x_min, x_max], [Y_DIV, Y_DIV], color=RULE, lw=0.65, solid_capstyle="butt", zorder=1)

    n_pts = 27
    s = np.linspace(0.0, 1.0, n_pts)
    s_fine = np.linspace(0.0, 1.0, 200)

    def _u_true(t: np.ndarray) -> np.ndarray:
        return 0.50 + 0.35 * np.sin(1.42 * np.pi * t - 0.14)

    u_clean = _u_true(s)
    u_clean_fine = _u_true(s_fine)

    rng = np.random.default_rng(11)
    envelope = 0.62 + 0.38 * np.sin(4.4 * s + 0.25)
    jitter = 0.108 * ((-1.0) ** np.arange(n_pts)) * envelope + 0.026 * rng.normal(size=n_pts)
    jitter[0] = jitter[-1] = 0.0
    u_raw = u_clean + jitter

    lap_raw = np.zeros_like(u_raw)
    lap_raw[1:-1] = u_raw[2:] - 2.0 * u_raw[1:-1] + u_raw[:-2]

    u_lo, u_hi = u_raw.min(), u_raw.max()

    def _norm(vals: np.ndarray) -> np.ndarray:
        return (vals - u_lo) / (u_hi - u_lo)

    xL_0, xL_1 = 0.06, 0.77
    xR_0, xR_1 = 1.12, 1.84
    xL = xL_0 + (xL_1 - xL_0) * s
    xL_fine = xL_0 + (xL_1 - xL_0) * s_fine
    xR = xR_0 + (xR_1 - xR_0) * s
    xR_fine = xR_0 + (xR_1 - xR_0) * s_fine

    y_top_hdr = 1.415
    ax.text(xL_0, y_top_hdr, r"Raw $\hat{u}$", fontsize=9.8, color=INK, ha="left", va="center", zorder=6)
    ax.text(xR_1, y_top_hdr, r"$\times$ Noise amplified", fontsize=9.4, color=BAD_RED, ha="right", va="center", zorder=6)

    y_top_base = 0.97
    ax.plot([xL_0, xL_1], [y_top_base, y_top_base], color=INK_SUB, lw=0.65, zorder=1)
    for gx in xL[::3]:
        ax.plot([gx, gx], [y_top_base - 0.017, y_top_base + 0.014], color=INK_SUB, lw=0.55, zorder=1)
    ax.text(0.5 * (xL_0 + xL_1), 0.855, r"grid spacing $h$", fontsize=9.4, color=INK, ha="center", va="center", zorder=6)

    y_sig_top_0, y_sig_top_h = 1.02, 0.30
    ax.plot(xL, y_sig_top_0 + y_sig_top_h * _norm(u_raw), color=BAD_RED, lw=1.45, solid_joinstyle="bevel", zorder=3)
    ax.plot(xL_fine, y_sig_top_0 + y_sig_top_h * _norm(u_clean_fine), color=INK_SUB, lw=0.90, linestyle=(0, (1.4, 1.6)), alpha=0.80, zorder=4)

    y_mid_top = 1.158
    ax.annotate("", xy=(1.07, y_mid_top), xytext=(0.82, y_mid_top), arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.15, mutation_scale=8.2, shrinkA=0, shrinkB=0), zorder=4)
    ax.text(0.945, y_mid_top + 0.036, r"$\Delta_h$", fontsize=10.2, color=INK, ha="center", va="bottom", zorder=6)

    ax.plot([xR_0, xR_1], [y_mid_top, y_mid_top], color=MONO_MID, lw=0.65, linestyle=(0, (1.5, 2.0)), alpha=0.85, zorder=1)
    lap_scale = 0.148 / max(float(np.max(np.abs(lap_raw))), 1e-9)
    ax.plot(xR, y_mid_top + lap_raw * lap_scale, color=BAD_RED, lw=1.25, solid_joinstyle="bevel", zorder=3)
    ax.text(xR_1, 0.858, r"$\mathrm{Var}\,\propto\,(R/h)^4\sigma_\eta^2$", fontsize=9.4, color=INK, ha="right", va="center", zorder=6)

    y_bot_hdr = 0.645
    ax.text(xL_0, y_bot_hdr, r"$\tilde{u} = \mathcal{P}_\gamma \hat{u}$", fontsize=9.8, color=INK, ha="left", va="center", zorder=6)
    ax.text(xR_1, y_bot_hdr, r"$\checkmark$ Smooth $\Delta\tilde{u}$", fontsize=9.6, color=OUR_BLUE, ha="right", va="center", zorder=6)

    y_bot_base = 0.205
    ax.plot([xL_0, xL_1], [y_bot_base, y_bot_base], color=INK_SUB, lw=0.65, zorder=1)
    for gx in xL[::3]:
        ax.plot([gx, gx], [y_bot_base - 0.015, y_bot_base + 0.012], color=RULE, lw=0.55, zorder=1)
    ax.text(0.5 * (xL_0 + xL_1), 0.105, "Biharmonic lift", fontsize=9.4, color=INK, ha="center", va="center", zorder=6)

    y_sig_bot_0, y_sig_bot_h = 0.255, 0.295
    y_raw_bot = y_sig_bot_0 + y_sig_bot_h * _norm(u_raw)
    y_clean_bot = y_sig_bot_0 + y_sig_bot_h * _norm(u_clean_fine)

    ax.plot(xL, y_raw_bot, color=MONO_MID, lw=0.75, alpha=0.35, solid_joinstyle="bevel", zorder=2)
    ax.scatter(xL[::2], y_raw_bot[::2], s=6.5, facecolor=MONO_MID, edgecolor="none", alpha=0.45, zorder=2.2)
    ax.plot(xL_fine, y_clean_bot, color=OUR_BLUE, lw=2.1, solid_capstyle="round", zorder=4)

    y_mid_bot = 0.39
    ax.annotate("", xy=(1.07, y_mid_bot), xytext=(0.82, y_mid_bot), arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.15, mutation_scale=8.2, shrinkA=0, shrinkB=0), zorder=4)
    ax.text(0.945, y_mid_bot + 0.05, r"$\Delta$", fontsize=10.2, color=INK, ha="center", va="bottom", zorder=6)

    ax.plot([xR_0, xR_1], [y_mid_bot, y_mid_bot], color=MONO_MID, lw=0.65, linestyle=(0, (1.5, 2.0)), alpha=0.85, zorder=1)
    y_lap_clean = y_mid_bot - 0.058 * np.sin(1.42 * np.pi * s_fine - 0.14)
    ax.fill_between(xR_fine, y_mid_bot, y_lap_clean, color=OUR_BLUE_LIGHT, alpha=0.25, edgecolor="none", zorder=2)
    ax.plot(xR_fine, y_lap_clean, color=OUR_BLUE, lw=2.0, solid_capstyle="round", zorder=4)
    return fig


def render(out_dir: Path = DEFAULT_OUT_DIR, *, save_png: bool = False) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fig = build_figure()
    pdf_path = out_dir / "fig3b_biharmonic_lift.pdf"
    fig.savefig(pdf_path, bbox_inches=None)
    if save_png:
        fig.savefig(out_dir / "fig3b_biharmonic_lift.png", dpi=300, bbox_inches=None)
    plt.close(fig)
    return pdf_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Figure 4(b) biharmonic lift schematic.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Output directory for PDF.")
    parser.add_argument("--png", action="store_true", help="Also export a 300 DPI PNG.")
    args = parser.parse_args()
    pdf_path = render(args.out_dir, save_png=args.png)
    print(f"Saved: {pdf_path}")


if __name__ == "__main__":
    main()
