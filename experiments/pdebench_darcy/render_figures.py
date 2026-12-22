"""Publication renderer for Fig. 7a-c (Sec. 5.2 PDEBench 2D Darcy Benchmark).

Zero PyTorch and zero HDF5 dependency: renders cleanly from `references/darcy_summary.json`
and `references/canonical_design_202.npz` (or from a fresh `--json` produced by `run_darcy.py`).

Outputs:
  - `fig7a_darcy_debias.{pdf,png}`  — Physical L2 error correction across 4 regimes + a(x) inset
  - `fig7b_darcy_ewc.{pdf,png}`     — Equal-Wall-Clock speedup & adaptive crash-guard protection
  - `fig7c_darcy_sobolev.{pdf,png}` — Biharmonic Sobolev length ell-sweep (U-Net & FNO)
  - `fig7_preview.png`              — Combined 6.75 in single-row preview plate
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.image as mpimg
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import NullFormatter
import numpy as np

from drwalk.viz_style import (
    ACCENT_OCHRE,
    BAD_RED,
    BAD_RED_LIGHT,
    ICML_FULL_W,
    INK,
    OUR_BLUE,
    OUR_BLUE_LIGHT,
    WHITE,
    apply_drw_style,
    halo_effect,
    save_figure,
    style_axis,
)

from . import REF_DIR, SUITE_DIR

DEFAULT_SUMMARY_JSON = REF_DIR / "darcy_summary.json"
CANONICAL_NPZ = REF_DIR / "canonical_design_202.npz"
REGIMES = ("id_pdebench", "inhomogeneous_source", "contrast_1000", "mixed_neumann")
REGIME_LABELS = ("ID 10×", "Spatial", "1000×", "Mixed N.")

FIG_H = 1.74
W_P1 = 2.32
W_P2 = 2.28
W_P3 = 2.02
Y_BOT = 0.238
Y_TOP = 0.778
H_AX = Y_TOP - Y_BOT


def _perm_cmap() -> LinearSegmentedColormap:
    return LinearSegmentedColormap.from_list("drw_perm", ["#243E5C", "#4C6E91", "#D8CFC0", "#F2E9DA"], N=256)


def load_summary_and_canonical(
    json_path: Path = DEFAULT_SUMMARY_JSON,
    *,
    strict_paper_check: bool = False,
) -> tuple[dict, np.ndarray, np.ndarray]:
    """Load Darcy summary JSON and canonical #202 64x64 permeability + 25 probe positions."""
    data = json.loads(json_path.read_text(encoding="utf-8"))
    canon = np.load(CANONICAL_NPZ)
    a_canon = np.asarray(canon["permeability"], dtype=float)
    probes = np.asarray(data.get("B1_probes", canon["probes"]), dtype=float)

    if strict_paper_check:
        b1 = data["B1"]
        sob = data["sobolev"]
        cal = sob["independent_ID_calibration"]
        ops = data["neural_operators"]
        assert ops["unet"]["parameter_count"] == 7768371
        assert ops["fno"]["parameter_count"] == 465377
        assert ops["unet"]["training_steps"] == 0 and ops["fno"]["training_steps"] == 0
        exp_pure_u = (8.56, 66.34, 270.50, 58.61)
        exp_pure_f = (14.36, 66.77, 113.09, 59.03)
        exp_drw_u = (0.2252, 0.5307, 0.4316, 0.3152)
        exp_drw_f = (0.2420, 0.5324, 0.4328, 0.3110)
        for i, r in enumerate(REGIMES):
            assert abs(100.0 * b1[r]["pure"]["unet"]["relative_l2"] - exp_pure_u[i]) < 0.02
            assert abs(100.0 * b1[r]["pure"]["fno"]["relative_l2"] - exp_pure_f[i]) < 0.02
            assert abs(100.0 * b1[r]["cross_instance_mc"]["adaptive_unet"]["relative_l2"] - exp_drw_u[i]) < 0.005
            assert abs(100.0 * b1[r]["cross_instance_mc"]["adaptive_fno"]["relative_l2"] - exp_drw_f[i]) < 0.005
        assert float(sob["smooth_length_by_model"]["unet"]) == 0.024
        assert float(sob["smooth_length_by_model"]["fno"]) == 0.024
        assert len(cal["unet"]["0.024"]) == 16 and len(cal["fno"]["0.024"]) == 16

    return data, a_canon, probes


def render_fig7a_debias(data: dict, a_canon: np.ndarray, probes: np.ndarray, out_dir: Path) -> tuple[Path, Path]:
    """Fig. 7a: Physical L2 error correction across 4 shift regimes + canonical a(x) inset."""
    b1 = data["B1"]
    pure_u = np.array([100.0 * b1[r]["pure"]["unet"]["relative_l2"] for r in REGIMES])
    pure_f = np.array([100.0 * b1[r]["pure"]["fno"]["relative_l2"] for r in REGIMES])
    drw_u = np.array([100.0 * b1[r]["cross_instance_mc"]["adaptive_unet"]["relative_l2"] for r in REGIMES])
    drw_f = np.array([100.0 * b1[r]["cross_instance_mc"]["adaptive_fno"]["relative_l2"] for r in REGIMES])

    drw_min = float(min(drw_u.min(), drw_f.min()))
    drw_max = float(max(drw_u.max(), drw_f.max()))
    drop_ratio = float(pure_u[2] / drw_u[2])

    apply_drw_style(schematic=False)
    plt.rcParams["font.sans-serif"] = ["Arial", "Helvetica", "DejaVu Sans"]
    with mpl.rc_context({"hatch.linewidth": 0.58}):
        fig = plt.figure(figsize=(W_P1, FIG_H), facecolor=WHITE)
        ax = fig.add_axes([0.250, Y_BOT, 0.730, H_AX])

        x = np.arange(len(REGIMES), dtype=float)
        y_floor = 0.13
        bar_w = 0.155
        specs = (
            (pure_u, -0.295, BAD_RED, BAD_RED, None),
            (drw_u, -0.130, OUR_BLUE, OUR_BLUE, None),
            (pure_f, +0.130, BAD_RED_LIGHT, BAD_RED, "///"),
            (drw_f, +0.295, OUR_BLUE_LIGHT, OUR_BLUE, "///"),
        )
        for vals, dx, fc, ec, hatch in specs:
            bars = ax.bar(x + dx, vals - y_floor, bottom=y_floor, width=bar_w, facecolor=fc, edgecolor=ec, linewidth=0.68, zorder=3)
            if hatch:
                for b in bars:
                    b.set_hatch(hatch)
                    b.set_edgecolor(ec)

        ax.axhline(drw_max, color=OUR_BLUE, lw=0.72, ls=":", zorder=2)

        x_pure_c = 2.0 - 0.295
        x_pure_r = x_pure_c + 0.5 * bar_w
        x_arrow = 2.0 - 0.115
        ax.plot([x_pure_r, 2.50], [pure_u[2], pure_u[2]], color=OUR_BLUE, lw=0.82, zorder=5)
        ax.annotate(
            "",
            xy=(x_arrow, drw_u[2] * 1.55),
            xytext=(x_arrow, pure_u[2]),
            arrowprops=dict(arrowstyle="-|>", color=OUR_BLUE, lw=1.22, mutation_scale=6.2, shrinkA=0.0, shrinkB=0.0),
            zorder=6,
        )
        ax.text(
            x_pure_c - 0.04,
            pure_u[2] * 1.24,
            f"{pure_u[2]:.1f}%",
            fontsize=7.3,
            color=BAD_RED,
            fontweight="bold",
            ha="center",
            va="bottom",
            path_effects=halo_effect(1.5),
            zorder=7,
        )
        ax.text(
            3.02,
            pure_u[2] * 0.96,
            rf"{drop_ratio:.0f}×$\downarrow$",
            fontsize=7.6,
            color=OUR_BLUE,
            fontweight="bold",
            ha="center",
            va="center",
            bbox=dict(boxstyle="round,pad=0.14", facecolor=WHITE, edgecolor=OUR_BLUE, lw=0.80),
            zorder=7,
        )
        ax.text(
            3.24,
            0.72,
            f"{drw_min:.2f}–\n{drw_max:.2f}%",
            fontsize=6.9,
            color=OUR_BLUE,
            fontweight="bold",
            ha="left",
            va="bottom",
            linespacing=1.05,
            path_effects=halo_effect(1.5),
            zorder=7,
        )

        ax.set_yscale("log")
        ax.set_ylim(y_floor, 1400.0)
        ax.set_xlim(-0.56, 4.02)
        ax.set_xticks(x)
        ax.set_xticklabels(REGIME_LABELS, fontsize=7.2)
        ax.set_yticks([0.2, 1.0, 10.0, 100.0])
        ax.set_yticklabels(["0.2%", "1%", "10%", "100%"])
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.set_ylabel(r"Rel. $L_2$ error (%)", fontsize=8.4, labelpad=1.6, color=INK)
        ax.set_xlabel("Darcy shift regime", fontsize=8.3, labelpad=2.2, color=INK)
        style_axis(ax, grid_axis=None, despine=True, spine_color=INK)
        ax.tick_params(labelsize=7.2, length=2.2, pad=1.8, colors=INK)

        sq_in = 0.272
        ins_x = 0.250 + 0.044
        ins_y = Y_BOT + H_AX - (sq_in / FIG_H) - 0.002
        ax_ins = fig.add_axes([ins_x, ins_y, sq_in / W_P1, sq_in / FIG_H])
        ax_ins.imshow(np.log10(a_canon), origin="lower", extent=[0.0, 1.0, 0.0, 1.0], cmap=_perm_cmap(), vmin=-1.15, vmax=0.15, interpolation="nearest")
        ax_ins.scatter(probes[:, 0], probes[:, 1], s=2.4, facecolors=ACCENT_OCHRE, edgecolors=INK, linewidths=0.28, zorder=5)
        ax_ins.set_xticks([])
        ax_ins.set_yticks([])
        for sp in ("top", "right", "bottom", "left"):
            ax_ins.spines[sp].set_visible(True)
            ax_ins.spines[sp].set_color(INK)
            ax_ins.spines[sp].set_linewidth(0.75)
        ax_ins.text(0.5, -0.09, r"$a(x)$ ($64^2$)", transform=ax_ins.transAxes, fontsize=6.9, color=INK, fontweight="bold", ha="center", va="top", path_effects=halo_effect(1.4))

        leg_handles = [
            Patch(facecolor=BAD_RED, edgecolor=BAD_RED, lw=0.68, label="Pure U-Net"),
            Patch(facecolor=BAD_RED_LIGHT, edgecolor=BAD_RED, hatch="///", lw=0.68, label="Pure FNO"),
            Patch(facecolor=OUR_BLUE, edgecolor=OUR_BLUE, lw=0.68, label="DR.Walk (U-Net)"),
            Patch(facecolor=OUR_BLUE_LIGHT, edgecolor=OUR_BLUE, hatch="///", lw=0.68, label="DR.Walk (FNO)"),
        ]
        fig.legend(
            handles=leg_handles,
            loc="upper center",
            bbox_to_anchor=(0.54, 0.998),
            ncols=2,
            frameon=False,
            fontsize=7.4,
            handlelength=1.05,
            handletextpad=0.30,
            columnspacing=0.60,
            labelspacing=0.20,
        )

        pdf_path, png_path = save_figure(fig, out_dir / "fig7a_darcy_debias", dpi=300, bbox_inches=None)
        plt.close(fig)
        return pdf_path, png_path


def render_fig7b_ewc(data: dict, out_dir: Path) -> tuple[Path, Path]:
    """Fig. 7b: Equal-Wall-Clock speedup & adaptive crash-guard vs. Fixed beta=1."""
    b1 = data["B1"]
    ewc_cross = {
        m: np.array([b1[r]["cross_instance_mc"][m]["equal_wall_clock_speedup"] for r in REGIMES])
        for m in ("adaptive_unet", "adaptive_fno", "fixed_unet", "fixed_fno")
    }

    apply_drw_style(schematic=False)
    plt.rcParams["font.sans-serif"] = ["Arial", "Helvetica", "DejaVu Sans"]
    with mpl.rc_context({"hatch.linewidth": 0.58}):
        fig = plt.figure(figsize=(W_P2, FIG_H), facecolor=WHITE)
        ax = fig.add_axes([0.260, Y_BOT, 0.720, H_AX])
        x = np.arange(len(REGIMES), dtype=float)

        ax.axhline(1.0, color=INK, lw=0.92, ls="--", zorder=2)
        ax.text(0.50, 0.65, "1× Vanilla", fontsize=7.1, color=INK, fontweight="bold", ha="center", va="top", path_effects=halo_effect(1.4), zorder=4)

        bar_specs = (
            ("adaptive_unet", -0.295, OUR_BLUE, None, OUR_BLUE),
            ("adaptive_fno", -0.130, OUR_BLUE_LIGHT, "///", OUR_BLUE),
            ("fixed_unet", +0.130, BAD_RED, None, BAD_RED),
            ("fixed_fno", +0.295, BAD_RED_LIGHT, "///", BAD_RED),
        )
        bar_w = 0.152
        for mkey, dx, fc, hatch, ec in bar_specs:
            vals = ewc_cross[mkey]
            for idx in range(len(REGIMES)):
                xi = x[idx] + dx
                v = float(vals[idx])
                b = ax.bar(xi, abs(v - 1.0), bottom=min(v, 1.0), width=bar_w, facecolor=fc, edgecolor=ec, linewidth=0.68, zorder=3)[0]
                if hatch:
                    b.set_hatch(hatch)
                    b.set_edgecolor(ec)

        ax.text(-0.52, 3.95, f"{ewc_cross['adaptive_unet'][0]:.2f}×/{ewc_cross['adaptive_fno'][0]:.2f}×", fontsize=7.0, color=OUR_BLUE, fontweight="bold", ha="left", va="bottom", path_effects=halo_effect(1.5), zorder=7)
        ax.text(0.94, 1.38, f"{ewc_cross['adaptive_unet'][1]:.2f}×/\n{ewc_cross['adaptive_fno'][1]:.2f}×", fontsize=6.45, color=OUR_BLUE, fontweight="bold", ha="center", va="bottom", linespacing=0.98, path_effects=halo_effect(1.5), zorder=7)
        c_drw_u, c_drw_f = float(ewc_cross["adaptive_unet"][2]), float(ewc_cross["adaptive_fno"][2])
        ax.text(1.84, 1.30, f"{min(c_drw_u, c_drw_f):.2f}×\n(gated)", fontsize=6.80, color=OUR_BLUE, fontweight="bold", ha="center", va="bottom", linespacing=1.02, path_effects=halo_effect(1.5), zorder=7)
        ax.text(2.94, 2.12, f"{ewc_cross['adaptive_unet'][3]:.2f}×/{ewc_cross['adaptive_fno'][3]:.2f}×", fontsize=6.95, color=OUR_BLUE, fontweight="bold", ha="center", va="bottom", path_effects=halo_effect(1.5), zorder=7)

        c_fixed_u, c_fixed_f = float(ewc_cross["fixed_unet"][2]), float(ewc_cross["fixed_fno"][2])
        ax.text(2.10, c_fixed_u * 0.78, f"{1.0 / c_fixed_u:.1f}×↓\n({c_fixed_u:.3f}×)", fontsize=6.85, color=BAD_RED, fontweight="bold", ha="center", va="top", linespacing=1.04, path_effects=halo_effect(1.5), zorder=7)
        ax.text(2.38, c_fixed_f * 0.80, f"{c_fixed_f:.2f}×", fontsize=6.3, color=BAD_RED, fontweight="bold", ha="left", va="top", path_effects=halo_effect(1.4), zorder=7)

        ax.set_yscale("log")
        ax.set_ylim(0.012, 8.8)
        ax.set_xlim(-0.56, 3.68)
        ax.set_xticks(x)
        ax.set_xticklabels(REGIME_LABELS, fontsize=7.2)
        ax.set_yticks([0.1, 0.3, 1.0, 3.0])
        ax.set_yticklabels(["0.1×", "0.3×", "1×", "3×"])
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.set_xlabel("Darcy shift regime", fontsize=8.3, labelpad=2.2, color=INK)
        ax.set_ylabel("EWC speedup vs. Vanilla", fontsize=8.0, labelpad=1.6, color=INK, y=0.42)
        style_axis(ax, grid_axis=None, despine=True, spine_color=INK)
        ax.tick_params(labelsize=7.2, length=2.2, pad=1.8, colors=INK)

        leg_handles = [
            Patch(facecolor=OUR_BLUE, edgecolor=OUR_BLUE, lw=0.68, label="DR.Walk (U-Net)"),
            Patch(facecolor=OUR_BLUE_LIGHT, edgecolor=OUR_BLUE, hatch="///", lw=0.68, label="DR.Walk (FNO)"),
            Patch(facecolor=BAD_RED, edgecolor=BAD_RED, lw=0.68, label=r"Fixed $\beta{=}1$ (U-Net)"),
            Patch(facecolor=BAD_RED_LIGHT, edgecolor=BAD_RED, hatch="///", lw=0.68, label=r"Fixed $\beta{=}1$ (FNO)"),
        ]
        fig.legend(
            handles=leg_handles,
            loc="upper center",
            bbox_to_anchor=(0.555, 0.998),
            ncols=2,
            frameon=False,
            fontsize=6.95,
            handlelength=0.90,
            handletextpad=0.24,
            columnspacing=0.40,
            labelspacing=0.20,
        )

        pdf_path, png_path = save_figure(fig, out_dir / "fig7b_darcy_ewc", dpi=300, bbox_inches=None)
        plt.close(fig)
        return pdf_path, png_path


def render_fig7c_sobolev(data: dict, out_dir: Path) -> tuple[Path, Path]:
    """Fig. 7c: Biharmonic Sobolev filter length ell-sweep across 16 ID calibration designs."""
    sob = data["sobolev"]
    cal = sob["independent_ID_calibration"]
    ell_keys = sorted(cal["unet"].keys(), key=float)
    ells = np.array([float(k) for k in ell_keys], dtype=float)
    ell_star = float(sob["smooth_length_by_model"]["unet"])
    star_idx = int(np.argmin(np.abs(ells - ell_star)))

    unet_med = np.array([float(np.median(cal["unet"][k])) for k in ell_keys], dtype=float)
    fno_med = np.array([float(np.median(cal["fno"][k])) for k in ell_keys], dtype=float)

    apply_drw_style(schematic=False)
    plt.rcParams["font.sans-serif"] = ["Arial", "Helvetica", "DejaVu Sans"]
    fig = plt.figure(figsize=(W_P3, FIG_H), facecolor=WHITE)
    ax = fig.add_axes([0.245, Y_BOT, 0.725, H_AX])

    ax.plot([ell_star, ell_star], [0.58, 4.66], color=ACCENT_OCHRE, lw=1.10, ls=":", zorder=1)
    ax.plot(ells, unet_med, color=OUR_BLUE, lw=1.65, ls="-", marker="o", markersize=3.8, markerfacecolor=OUR_BLUE, markeredgecolor=WHITE, markeredgewidth=0.55, zorder=4)
    ax.plot(ells, fno_med, color=OUR_BLUE, lw=1.40, ls="--", marker="s", markersize=3.5, markerfacecolor=WHITE, markeredgecolor=OUR_BLUE, markeredgewidth=1.00, zorder=3)
    ax.scatter([ell_star, ell_star], [unet_med[star_idx], fno_med[star_idx]], s=68, marker="*", facecolor=ACCENT_OCHRE, edgecolor=INK, linewidth=0.68, zorder=6)

    ax.text(ell_star + 0.001, 5.04, rf"Optimal $\mathbf{{\ell^{{\!*}}={ell_star:.3f}}}$", fontsize=7.3, color=ACCENT_OCHRE, fontweight="bold", ha="center", va="center", path_effects=halo_effect(1.4), zorder=7)
    ax.text(0.0032, 0.96, f"{unet_med[0]:.2f}/{fno_med[0]:.2f}×", fontsize=6.55, color=INK, ha="left", va="center", path_effects=halo_effect(1.5), zorder=7)
    ax.text(ell_star + 0.0030, unet_med[star_idx] + 0.14, f"{unet_med[star_idx]:.2f}×", fontsize=7.3, color=OUR_BLUE, fontweight="bold", ha="left", va="bottom", path_effects=halo_effect(1.6), zorder=7)
    ax.text(ell_star + 0.0020, fno_med[star_idx] - 0.36, f"{fno_med[star_idx]:.2f}×", fontsize=7.0, color=INK, ha="left", va="top", path_effects=halo_effect(1.6), zorder=7)
    ax.text(ells[-1] - 0.0005, unet_med[-1] + 0.24, f"{unet_med[-1]:.2f}×", fontsize=6.85, color=OUR_BLUE, fontweight="bold", ha="center", va="bottom", path_effects=halo_effect(1.5), zorder=7)
    ax.text(ells[-1] - 0.0005, fno_med[-1] - 0.26, f"{fno_med[-1]:.2f}×", fontsize=6.8, color=INK, ha="center", va="top", path_effects=halo_effect(1.5), zorder=7)
    ax.text(0.0167, 1.80, "← Under-\nsmooth", fontsize=5.85, color=INK, ha="center", va="center", linespacing=1.02, path_effects=halo_effect(1.4), zorder=5)
    ax.text(0.0385, 1.80, "Over-\nsmooth →", fontsize=5.85, color=INK, ha="center", va="center", linespacing=1.02, path_effects=halo_effect(1.4), zorder=5)

    ax.set_xlim(-0.0045, 0.0550)
    ax.set_ylim(0.50, 5.48)
    ax.set_xticks([0.0, 0.012, 0.024, 0.036, 0.048])
    ax.set_xticklabels(["0", ".012", ".024", ".036", ".048"], fontsize=7.1)
    ax.set_yticks([1.0, 2.0, 3.0, 4.0, 5.0])
    ax.set_yticklabels(["1×", "2×", "3×", "4×", "5×"])
    ax.set_xlabel(r"Sobolev length $\ell$", fontsize=8.3, labelpad=2.2, color=INK)
    ax.set_ylabel("Median var. reduction", fontsize=8.3, labelpad=1.6, color=INK, y=0.45)
    style_axis(ax, grid_axis=None, despine=True, spine_color=INK)
    ax.tick_params(labelsize=7.1, length=2.2, pad=1.8, colors=INK)

    for tick_lbl in ax.get_xticklabels():
        if tick_lbl.get_text() == ".024":
            tick_lbl.set_fontweight("bold")
            tick_lbl.set_color(ACCENT_OCHRE)

    n_cal = len(cal["unet"][ell_keys[0]])
    leg_r1 = [
        Line2D([], [], color=OUR_BLUE, lw=1.60, ls="-", marker="o", markersize=3.8, markerfacecolor=OUR_BLUE, markeredgecolor=WHITE, markeredgewidth=0.50, label="U-Net (7.76M)"),
        Line2D([], [], color=OUR_BLUE, lw=1.40, ls="--", marker="s", markersize=3.5, markerfacecolor=WHITE, markeredgecolor=OUR_BLUE, markeredgewidth=0.95, label="FNO (465K)"),
    ]
    leg_r2 = [
        Line2D([], [], color=ACCENT_OCHRE, lw=1.10, ls=":", marker="*", markersize=6.0, markerfacecolor=ACCENT_OCHRE, markeredgecolor=INK, markeredgewidth=0.60, label=rf"Selected $\ell^{{\!*}}={ell_star:.3f}$ ({n_cal} ID cal.)"),
    ]
    fig.legend(handles=leg_r1, loc="upper center", bbox_to_anchor=(0.575, 0.998), ncols=2, frameon=False, fontsize=7.2, handlelength=1.10, handletextpad=0.24, columnspacing=0.48)
    fig.legend(handles=leg_r2, loc="upper center", bbox_to_anchor=(0.575, 0.895), ncols=1, frameon=False, fontsize=7.0, handlelength=1.15, handletextpad=0.24)

    pdf_path, png_path = save_figure(fig, out_dir / "fig7c_darcy_sobolev", dpi=300, bbox_inches=None)
    plt.close(fig)
    return pdf_path, png_path


def render_preview_plate(p1_png: Path, p2_png: Path, p3_png: Path, out_dir: Path) -> Path:
    """Assemble exact 6.75 in single-row preview plate for Fig. 7a-c."""
    prev_h = FIG_H + 0.30
    gap = (ICML_FULL_W - (W_P1 + W_P2 + W_P3)) / 2.0
    panels = (
        (p1_png, 0.0, W_P1, r"(a) Physical $L_2$ correction (inset: $a$)"),
        (p2_png, W_P1 + gap, W_P2, r"(b) EWC speedup & crash guard"),
        (p3_png, W_P1 + W_P2 + 2.0 * gap, W_P3, r"(c) Sobolev $\ell$-sweep (Prop. 3.2)"),
    )
    apply_drw_style(schematic=False)
    fig = plt.figure(figsize=(ICML_FULL_W, prev_h), facecolor=WHITE)
    for img_path, x0, w_in, cap in panels:
        img = mpimg.imread(str(img_path))
        ax = fig.add_axes([x0 / ICML_FULL_W, (prev_h - FIG_H) / prev_h, w_in / ICML_FULL_W, FIG_H / prev_h])
        ax.imshow(img, interpolation="lanczos")
        ax.axis("off")
        fig.text((x0 + 0.5 * w_in) / ICML_FULL_W, 0.12 / prev_h, cap, fontsize=7.0, color=INK, ha="center", va="center")
    out_path = out_dir / "fig7_preview.png"
    tmp_path = out_path.with_suffix(".png.tmp")
    fig.savefig(tmp_path, format="png", dpi=300, facecolor=WHITE, edgecolor=WHITE)
    tmp_path.replace(out_path)
    plt.close(fig)
    return out_path


def render_all(
    out_dir: str | Path,
    *,
    json_path: str | Path | None = None,
    strict_paper_check: bool | None = None,
) -> dict[str, Path]:
    """Render Fig. 7a, Fig. 7b, Fig. 7c, and combined preview plate."""
    out = Path(out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    jp = Path(json_path).resolve() if json_path is not None else DEFAULT_SUMMARY_JSON
    strict = (jp == DEFAULT_SUMMARY_JSON) if strict_paper_check is None else bool(strict_paper_check)

    data, a_canon, probes = load_summary_and_canonical(jp, strict_paper_check=strict)
    p1_pdf, p1_png = render_fig7a_debias(data, a_canon, probes, out)
    p2_pdf, p2_png = render_fig7b_ewc(data, out)
    p3_pdf, p3_png = render_fig7c_sobolev(data, out)
    prev_png = render_preview_plate(p1_png, p2_png, p3_png, out)
    return dict(
        fig7a_pdf=p1_pdf,
        fig7a_png=p1_png,
        fig7b_pdf=p2_pdf,
        fig7b_png=p2_png,
        fig7c_pdf=p3_pdf,
        fig7c_png=p3_png,
        preview_png=prev_png,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--json", type=Path, default=None, help="Input Darcy summary JSON (defaults to references/darcy_summary.json)")
    ap.add_argument("--out-dir", type=Path, default=SUITE_DIR / "outputs" / "figures")
    ap.add_argument("--strict-paper-check", action="store_true", help="Assert exact locked paper metrics")
    args = ap.parse_args()
    paths = render_all(args.out_dir, json_path=args.json, strict_paper_check=True if args.strict_paper_check else None)
    print("Generated Fig. 7a-c:")
    for k, p in paths.items():
        print(f"  {k:12s}: {p}")


__all__ = [
    "load_summary_and_canonical",
    "render_all",
    "render_fig7a_debias",
    "render_fig7b_ewc",
    "render_fig7c_sobolev",
    "render_preview_plate",
]

if __name__ == "__main__":
    main()
