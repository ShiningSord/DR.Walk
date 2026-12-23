#!/usr/bin/env python3
"""Publication figure renderer for Suite 6: Real-Laboratory KTC 2023 Saline-Tank EIT.

Generates Fig. 14 (`fig14_ktc_recon_gallery.{pdf,png}`, App. E.3, Tab. 10) from the
compact locked summary JSON (`data/ktc2023_summary.json`) using the unified DR.Walk
palette (`drwalk.viz_style`) with TrueType Type 42 fonts (0 Type-3 fonts).

Optionally renders the 3-panel hardware + CEM schematic strip (`ktc_hardware_cem.{pdf,png}`)
when `--figure all` and `--photo <path/to/instr-001.png>` are provided.
"""

from __future__ import annotations

import argparse
import base64
import importlib.util
import json
import os
import sys
import zlib
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/drwalk_mpl_cache")

if importlib.util.find_spec("drwalk") is None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.cm import ScalarMappable
from matplotlib.collections import LineCollection
from matplotlib.colors import BoundaryNorm, ListedColormap, TwoSlopeNorm
from matplotlib.patches import Arc, Circle, Ellipse, FancyBboxPatch, Rectangle
from PIL import Image
from scipy import ndimage

from drwalk.viz_style import (
    BAD_RED,
    BAD_RED_LIGHT,
    BAD_RED_PALE,
    BASE_TEAL,
    DOMAIN_FILL,
    INK,
    INK_SUB,
    MONO_MID,
    MONO_WASH,
    OUR_BLUE,
    OUR_BLUE_LIGHT,
    OUR_BLUE_PALE,
    PHYS_NEUMANN,
    PHYS_ROBIN,
    RULE,
    WHITE,
    apply_drw_style,
    halo_effect,
    save_figure,
)

SUITE_DIR = Path(__file__).resolve().parent
DEFAULT_SUMMARY = SUITE_DIR / "data" / "ktc2023_summary.json"
DEFAULT_OUT_DIR = SUITE_DIR / "outputs" / "figures"

# Exact KTC 2023 physical / grid constants
ELECTRODES = 32
HALF_WIDTH = np.pi / 64.0
GRID = 16
ACTIVE_RADIUS = 0.94
TRAIN_SEED = 14153

# Ground-truth & UI colors harmonized with drwalk.viz_style
GT_RESISTIVE = OUR_BLUE      # #1B5E9E
GT_CONDUCTIVE = "#C85A28"    # Warm terracotta-amber
OCHRE_HDR = "#B86618"        # Deep readable ochre for Fixed beta=1 header
DRW_COL_TINT = "#F2F6FB"     # Soft cobalt highlight column backdrop
OCCL_TICK = "#C4CAD2"        # Muted gray tick for occluded electrodes

_LINES = np.linspace(-1.0, 1.0, GRID + 1)
_FAR = np.maximum(_LINES[1:] ** 2, _LINES[:-1] ** 2)
ACTIVE_MASK = (_FAR[:, None] + _FAR) < ACTIVE_RADIUS**2
assert int(ACTIVE_MASK.sum()) == 148

_PIXEL_AXIS = (np.arange(256) + 0.5) / 128.0 - 1.0
_PIXEL_X, _PIXEL_Y = np.meshgrid(_PIXEL_AXIS, -_PIXEL_AXIS)
PIXEL_XY = np.stack((_PIXEL_X, _PIXEL_Y), axis=-1)

_EL_ANGLES = 2.0 * np.pi * np.arange(ELECTRODES) / ELECTRODES
EL_XY = np.column_stack((-np.sin(_EL_ANGLES), np.cos(_EL_ANGLES)))


def decode_mask(payload: str) -> np.ndarray:
    """Decode base64+zlib 256x256 uint8 KTC official ground-truth mask."""
    return np.frombuffer(zlib.decompress(base64.b64decode(payload)), dtype=np.uint8).reshape(256, 256)


def full_theta(theta_active: list[float] | np.ndarray) -> np.ndarray:
    """Expand 148 active log-conductivity values onto the 16x16 Cartesian grid."""
    th = np.zeros((GRID, GRID), dtype=float)
    th[ACTIVE_MASK] = np.asarray(theta_active, dtype=float)
    return th


def interpolate_disk(theta: np.ndarray) -> np.ndarray:
    """Exact bilinear interpolation from 16x16 cell centers to 256x256 pixels."""
    coords = (PIXEL_XY[..., ::-1] + 1.0) * (GRID / 2.0) - 0.5
    return ndimage.map_coordinates(
        theta, np.moveaxis(coords, -1, 0), order=1, mode="grid-constant", cval=0.0
    )


def estimate_field(run: dict) -> tuple[np.ndarray, dict]:
    """Reconstruct final 256x256 log(k / k_0) field from stored run checkpoint."""
    ck = run["checkpoints"][-1]
    img = interpolate_disk(full_theta(ck["theta_active"])) + float(np.log(ck["alpha"]))
    return img, ck


def load_lab_photo_square(photo_path: Path) -> np.ndarray:
    """Load real Kuopio lab tank overhead photo cropped cleanly to a centered square."""
    with Image.open(photo_path) as im:
        rgb = im.convert("RGB")
        w, h = rgb.size
        x0 = (w - h) // 2
        return np.asarray(rgb.crop((x0, 0, x0 + h, h)))


def sample_synthetic_train_circles(
    indices: tuple[int, ...],
) -> list[tuple[str, list[tuple[float, float, float]]]]:
    """Deterministically replay the exact synthetic_circles(seed=14153) geometry."""
    rng = np.random.default_rng(TRAIN_SEED)
    out = {}
    max_idx = max(indices)
    for idx in range(max_idx + 1):
        low, high = (0.22, 0.55) if rng.random() < 0.5 else (1.8, 4.5)
        n = int(rng.integers(1, 3))
        radii = rng.uniform(0.16, 0.34, n)
        while True:
            angle = rng.uniform(0.0, 2.0 * np.pi, n)
            xy = (0.56 * np.sqrt(rng.random(n)))[:, None] * np.column_stack(
                (np.cos(angle), np.sin(angle))
            )
            if n == 1 or np.linalg.norm(xy[0] - xy[1]) > radii.sum() + 0.035:
                break
        _ = np.exp(rng.uniform(np.log(low), np.log(high), n))
        if idx in indices:
            regime = "res" if low < 1.0 else "cond"
            circles = [(float(xy[k, 0]), float(xy[k, 1]), float(radii[k])) for k in range(n)]
            out[idx] = (regime, circles)
    return [out[i] for i in indices]


def load_and_verify(summary_path: Path = DEFAULT_SUMMARY, *, verify_locked: bool = True) -> dict:
    """Load ktc2023_summary.json and optionally verify locked Tab. 10 / App. E.3 figures."""
    data = json.loads(Path(summary_path).read_text(encoding="utf-8"))
    if not verify_locked:
        return data

    assert data["protocol"]["electrodes"] == 32
    assert data["protocol"]["active_cells"] == 148
    assert abs(data["protocol"]["active_radius"] - 0.94) < 1e-9
    assert abs(data["protocol"]["saline_reference"] - 0.792919) < 1e-6
    assert abs(data["protocol"]["contact_impedance"] - 1e-6) < 1e-12
    assert data["surrogate"]["train_count"] == 512
    assert data["surrogate"]["train_augmented_count"] == 4096
    assert abs(data["surrogate"]["voltage_r2"] - 0.9991) < 2e-4

    canon = data["canonical"]["runs"]
    assert abs(np.mean([r["checkpoints"][-1]["fem_active_residual"] for r in canon["diff_reswost"]]) - 0.2212) < 2e-4
    assert abs(np.mean([r["checkpoints"][-1]["ktc_ssim"] for r in canon["diff_reswost"]]) - 0.7815) < 2e-4

    gal = data["gallery"]
    assert abs(gal["L4_d1"]["runs"]["pure_neural"][0]["checkpoints"][-1]["fem_active_residual"] - 0.2965) < 2e-4
    assert abs(gal["L4_d1"]["runs"]["diff_reswost"][0]["checkpoints"][-1]["fem_active_residual"] - 0.2517) < 2e-4
    assert abs(gal["L4_d1"]["runs"]["diff_reswost"][0]["checkpoints"][-1]["ktc_ssim"] - 0.7544) < 2e-4
    assert abs(gal["L4_d1"]["runs"]["diff_reswost"][0]["checkpoints"][-1]["inclusion_dice"] - 0.7979) < 2e-4

    assert abs(gal["L6_d3"]["runs"]["pure_neural"][0]["checkpoints"][-1]["fem_active_residual"] - 0.2421) < 2e-4
    assert abs(gal["L6_d3"]["runs"]["pure_neural"][0]["checkpoints"][-1]["fem_occluded_only_residual"] - 0.6507) < 2e-4
    assert abs(gal["L6_d3"]["runs"]["diff_reswost"][0]["checkpoints"][-1]["fem_active_residual"] - 0.1971) < 2e-4
    assert abs(gal["L6_d3"]["runs"]["diff_reswost"][0]["checkpoints"][-1]["fem_occluded_only_residual"] - 0.3467) < 2e-4
    assert abs(gal["L6_d3"]["runs"]["diff_reswost"][0]["checkpoints"][-1]["ktc_ssim"] - 0.3740) < 2e-4

    assert abs(gal["L7_d2"]["runs"]["pure_neural"][0]["checkpoints"][-1]["fem_active_residual"] - 0.4186) < 2e-4
    assert abs(gal["L7_d2"]["runs"]["diff_reswost"][0]["checkpoints"][-1]["fem_active_residual"] - 0.3424) < 2e-4
    assert abs(gal["L7_d2"]["runs"]["diff_reswost"][0]["checkpoints"][-1]["ktc_ssim"] - 0.2055) < 2e-4
    assert abs(data["saline_drift"]["experiment"]["runs"]["diff_reswost"][0]["checkpoints"][-1]["alpha"] - 1.0752) < 2e-4
    return data


def _draw_occluded_arc(ax: plt.Axes, removed: list[int], radius: float = 1.095, lw: float = 1.25) -> None:
    if not removed:
        return
    k_min = min(removed) - 1
    k_max = max(removed) - 1
    hw_deg = np.degrees(HALF_WIDTH)
    step = 360.0 / ELECTRODES
    t1 = 90.0 + k_min * step - hw_deg - 1.5
    t2 = 90.0 + k_max * step + hw_deg + 1.5
    ax.add_patch(
        Arc(
            (0.0, 0.0),
            2.0 * radius,
            2.0 * radius,
            angle=0.0,
            theta1=t1,
            theta2=t2,
            color=MONO_MID,
            linewidth=lw,
            linestyle=(0, (2.8, 1.8)),
            capstyle="round",
            zorder=5,
        )
    )


def _draw_tank_tile(
    ax: plt.Axes,
    array: np.ndarray,
    *,
    cmap,
    norm,
    removed: list[int],
    rim_color: str = INK,
    rim_lw: float = 0.72,
    tick_lw: float = 0.85,
) -> None:
    rim = Circle((0.0, 0.0), 1.0, facecolor="none", edgecolor=rim_color, linewidth=rim_lw, zorder=4)
    im = ax.imshow(
        array,
        extent=(-1.0, 1.0, -1.0, 1.0),
        origin="upper",
        cmap=cmap,
        norm=norm,
        interpolation="nearest" if array.dtype == np.uint8 else "bilinear",
        rasterized=True,
        zorder=2,
    )
    ax.add_patch(rim)
    im.set_clip_path(rim)

    removed_set = set(removed)
    segs_active, segs_occl = [], []
    for k in range(ELECTRODES):
        p0 = 1.005 * EL_XY[k]
        p1 = 1.060 * EL_XY[k]
        if (k + 1) in removed_set:
            segs_occl.append([p0, p1])
        else:
            segs_active.append([p0, p1])

    if segs_active:
        ax.add_collection(LineCollection(segs_active, colors=INK, linewidths=tick_lw, capstyle="butt", zorder=5))
    if segs_occl:
        ax.add_collection(
            LineCollection(segs_occl, colors=OCCL_TICK, linewidths=tick_lw * 0.85, capstyle="butt", zorder=4)
        )

    _draw_occluded_arc(ax, removed, radius=1.095, lw=1.25)
    ax.scatter([0.0], [1.000], s=10.5, facecolor=BAD_RED, edgecolor=WHITE, linewidth=0.55, zorder=7)
    ax.set_xlim(-1.145, 1.145)
    ax.set_ylim(-1.135, 1.145)
    ax.set_aspect("equal")
    ax.axis("off")


def render_fig14_recon_gallery(data: dict, out_dir: Path = DEFAULT_OUT_DIR) -> tuple[Path, Path]:
    """Render Fig. 14: 4-row x 5-column KTC 2023 reconstruction gallery (6.75 x 5.58 in)."""
    apply_drw_style(schematic=False)
    plt.rcParams["font.sans-serif"] = ["Arial", "Helvetica", "DejaVu Sans"]

    fig_w, fig_h = 6.75, 5.58
    fig = plt.figure(figsize=(fig_w, fig_h), facecolor=WHITE)

    ax_bg = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax_bg.set_xlim(0.0, fig_w)
    ax_bg.set_ylim(0.0, fig_h)
    ax_bg.axis("off")

    def _add_inch_axes(x_in: float, y_in: float, w_in: float, h_in: float) -> plt.Axes:
        return fig.add_axes([x_in / fig_w, y_in / fig_h, w_in / fig_w, h_in / fig_h])

    col_specs = [
        ("truth", "Official\nGround Truth", INK),
        ("pure_neural", "Pure Neural GD", BAD_RED),
        ("vanilla_diffwos", "Vanilla DiffWoS", BASE_TEAL),
        ("fixed_beta1", r"Fixed $\beta=1$", OCHRE_HDR),
        ("diff_reswost", "DR.Walk (Ours)", OUR_BLUE),
    ]
    col_centers = [1.56, 2.69, 3.82, 4.95, 6.10]
    tile_d = 0.805

    row_specs = [
        ("train_data1", "train_data1", "L1 · 0 occl.", "2,356 · seed 101", "Circle +\ntrapezoid"),
        ("L4_d1", "L4_d1", "L4 · 6 occl.", "1,200 active", "Triangle +\npentagon"),
        ("L6_d3", "L6_d3", "L6 · 10 occl.", "630 active", "Finland +\nsplit disc"),
        ("L7_d2", "L7_d2", "L7 · 12 occl.", "513 active", "4 dense\ninclusions"),
    ]
    row_y_centers = [4.75, 3.63, 2.51, 1.39]
    y_col_hdr = 5.37

    ax_bg.add_patch(
        FancyBboxPatch(
            (col_centers[4] - 0.565, 0.675),
            1.13,
            4.855,
            boxstyle="round,pad=0.02,rounding_size=0.06",
            facecolor=DRW_COL_TINT,
            edgecolor=OUR_BLUE,
            linewidth=1.10,
            zorder=0,
        )
    )

    for r_idx in range(3):
        y_div = row_y_centers[r_idx] - 0.708
        ax_bg.plot([0.04, col_centers[4] - 0.61], [y_div, y_div], color=RULE, lw=0.50, zorder=1)

    for cx, (_, title, col) in zip(col_centers, col_specs):
        ax_bg.text(
            cx,
            y_col_hdr,
            title,
            fontsize=10.2,
            fontweight="bold",
            color=col,
            ha="center",
            va="center",
            linespacing=1.08,
            zorder=3,
        )

    truth_cmap = ListedColormap([WHITE, GT_RESISTIVE, GT_CONDUCTIVE])
    truth_norm = BoundaryNorm([-0.5, 0.5, 1.5, 2.5], truth_cmap.N)
    heat_norm = TwoSlopeNorm(vmin=-2.3, vcenter=0.0, vmax=2.3)

    for r_idx, (gkey, r_title, r_sub1, r_sub2, gt_desc) in enumerate(row_specs):
        yc = row_y_centers[r_idx]
        group = data["gallery"][gkey]
        removed = group["target"]["removed_electrodes"]
        truth_mask = decode_mask(group["truth"])

        ax_bg.text(1.03, yc + 0.165, r_title, fontsize=9.8, fontweight="bold", color=INK, ha="right", va="center")
        ax_bg.text(1.03, yc - 0.030, r_sub1, fontsize=9.1, color=INK_SUB, ha="right", va="center")
        ax_bg.text(1.03, yc - 0.215, r_sub2, fontsize=8.8, color=MONO_MID, ha="right", va="center")

        ax_gt = _add_inch_axes(col_centers[0] - tile_d / 2.0, yc - tile_d / 2.0, tile_d, tile_d)
        _draw_tank_tile(ax_gt, truth_mask, cmap=truth_cmap, norm=truth_norm, removed=removed)
        ax_bg.text(
            col_centers[0],
            yc - tile_d / 2.0 - 0.145,
            gt_desc,
            fontsize=9.0,
            color=INK_SUB,
            ha="center",
            va="center",
            linespacing=1.12,
        )

        for c_idx in range(1, 5):
            method_key = col_specs[c_idx][0]
            cx = col_centers[c_idx]
            img, ck = estimate_field(group["runs"][method_key][0])

            ax_m = _add_inch_axes(cx - tile_d / 2.0, yc - tile_d / 2.0, tile_d, tile_d)
            _draw_tank_tile(
                ax_m,
                img,
                cmap="RdBu_r",
                norm=heat_norm,
                removed=removed,
                rim_color=OUR_BLUE if method_key == "diff_reswost" else INK,
                rim_lw=0.88 if method_key == "diff_reswost" else 0.72,
            )

            fem_val = ck["fem_active_residual"]
            ssim_val = ck["ktc_ssim"]
            badge_txt = f"FEM {fem_val:.3f}\nSSIM {ssim_val:.3f}"
            is_ours = method_key == "diff_reswost"
            ax_bg.text(
                cx,
                yc - tile_d / 2.0 - 0.145,
                badge_txt,
                fontsize=9.0,
                fontweight="bold" if is_ours else "normal",
                color=OUR_BLUE if is_ours else INK,
                ha="center",
                va="center",
                linespacing=1.10,
                bbox=dict(
                    boxstyle="round,pad=0.14",
                    facecolor=OUR_BLUE_PALE if is_ours else MONO_WASH,
                    edgecolor=OUR_BLUE_LIGHT if is_ours else "none",
                    linewidth=0.55 if is_ours else 0.0,
                ),
                zorder=4,
            )

            if gkey == "L6_d3" and method_key == "pure_neural":
                ax_m.add_patch(
                    Ellipse(
                        (0.05, 0.78),
                        width=0.64,
                        height=0.34,
                        angle=0.0,
                        facecolor="none",
                        edgecolor=BAD_RED,
                        linestyle=(0, (2.6, 1.6)),
                        linewidth=1.10,
                        zorder=8,
                    )
                )
                occl_val = ck.get("fem_occluded_only_residual")
                occl_lbl = f"Hallucination\nOccl. {occl_val:.3f}" if occl_val is not None else "Hallucination"
                ax_m.annotate(
                    occl_lbl,
                    xy=(-0.08, 0.61),
                    xytext=(-0.42, -0.37),
                    fontsize=8.8,
                    fontweight="bold",
                    color=BAD_RED,
                    ha="center",
                    va="center",
                    linespacing=1.08,
                    clip_on=False,
                    bbox=dict(boxstyle="round,pad=0.14", facecolor=WHITE, edgecolor=BAD_RED, lw=0.70, alpha=0.96),
                    arrowprops=dict(
                        arrowstyle="-|>", color=BAD_RED, lw=0.90, mutation_scale=6.0, connectionstyle="arc3,rad=0.14"
                    ),
                    zorder=9,
                )

            if gkey == "L6_d3" and method_key == "diff_reswost":
                ax_m.add_patch(
                    Ellipse(
                        (0.05, 0.78),
                        width=0.64,
                        height=0.34,
                        angle=0.0,
                        facecolor="none",
                        edgecolor=OUR_BLUE,
                        linestyle=(0, (2.6, 1.6)),
                        linewidth=1.00,
                        zorder=8,
                    )
                )
                occl_val = ck.get("fem_occluded_only_residual")
                occl_lbl = f"Suppressed\nOccl. {occl_val:.3f}" if occl_val is not None else "Suppressed"
                ax_m.annotate(
                    occl_lbl,
                    xy=(-0.08, 0.61),
                    xytext=(-0.42, -0.37),
                    fontsize=8.8,
                    fontweight="bold",
                    color=OUR_BLUE,
                    ha="center",
                    va="center",
                    linespacing=1.08,
                    clip_on=False,
                    bbox=dict(boxstyle="round,pad=0.14", facecolor=WHITE, edgecolor=OUR_BLUE, lw=0.70, alpha=0.96),
                    arrowprops=dict(
                        arrowstyle="-|>", color=OUR_BLUE, lw=0.90, mutation_scale=6.0, connectionstyle="arc3,rad=0.14"
                    ),
                    zorder=9,
                )

    ax_bg.add_patch(Rectangle((0.06, 0.405), 0.12, 0.090, facecolor=GT_RESISTIVE, edgecolor=INK, lw=0.55))
    ax_bg.text(0.22, 0.450, r"Resistive ($k < k_0$)", fontsize=9.0, color=INK, ha="left", va="center")
    ax_bg.add_patch(Rectangle((0.06, 0.185), 0.12, 0.090, facecolor=GT_CONDUCTIVE, edgecolor=INK, lw=0.55))
    ax_bg.text(0.22, 0.230, r"Conductive ($k > k_0$)", fontsize=9.0, color=INK, ha="left", va="center")

    cax = _add_inch_axes(2.22, 0.415, 2.24, 0.110)
    cb = fig.colorbar(
        ScalarMappable(norm=heat_norm, cmap="RdBu_r"),
        cax=cax,
        orientation="horizontal",
        ticks=(-2, -1, 0, 1, 2),
        extend="both",
    )
    cb.outline.set_edgecolor(INK)
    cb.outline.set_linewidth(0.55)
    cb.ax.tick_params(labelsize=9.0, length=2.4, width=0.60, pad=2.0, colors=INK)
    cb.set_ticklabels([r"$-2$", r"$-1$", r"$0$", r"$+1$", r"$+2$"])
    cb.set_label(r"Log-conductivity $\log(k / k_0)$", fontsize=9.6, color=INK, labelpad=2.5)

    x_leg_r = 4.78
    ax_bg.plot([x_leg_r, x_leg_r + 0.20], [0.515, 0.515], color=INK, lw=1.35)
    ax_bg.text(x_leg_r + 0.26, 0.515, "Active electrode", fontsize=9.0, color=INK, ha="left", va="center")
    ax_bg.plot([x_leg_r, x_leg_r + 0.20], [0.340, 0.340], color=MONO_MID, lw=1.40, ls=(0, (2.6, 1.7)))
    ax_bg.text(x_leg_r + 0.26, 0.340, "Occluded arc", fontsize=9.0, color=INK, ha="left", va="center")
    ax_bg.scatter([x_leg_r + 0.10], [0.165], s=16, facecolor=BAD_RED, edgecolor=WHITE, lw=0.55, zorder=5)
    ax_bg.text(x_leg_r + 0.26, 0.165, r"Electrode $e_1$ (north)", fontsize=9.0, color=INK, ha="left", va="center")

    paths = save_figure(fig, Path(out_dir) / "fig14_ktc_recon_gallery", dpi=300, bbox_inches=None)
    plt.close(fig)
    return paths


def render_hardware_cem(
    data: dict,
    photo_path: Path,
    out_dir: Path = DEFAULT_OUT_DIR,
) -> tuple[Path, Path]:
    """Render optional 3-panel Kuopio tank photo + 32-electrode CEM + OOD prior strip."""
    apply_drw_style(schematic=False)

    fig_w, fig_h = 6.75, 2.12
    fig = plt.figure(figsize=(fig_w, fig_h), facecolor=WHITE)

    def _add_inch_axes(x_in: float, y_in: float, w_in: float, h_in: float) -> plt.Axes:
        return fig.add_axes([x_in / fig_w, y_in / fig_h, w_in / fig_w, h_in / fig_h])

    ax_bg = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax_bg.set_xlim(0.0, fig_w)
    ax_bg.set_ylim(0.0, fig_h)
    ax_bg.axis("off")

    for x_sep in (1.74, 4.46):
        ax_bg.plot([x_sep, x_sep], [0.06, 2.04], color=RULE, lw=0.65, zorder=1)
    y_title = 1.985

    ax_bg.text(0.86, y_title, "(a) Kuopio Lab Tank", fontsize=7.9, fontweight="bold", color=INK, ha="center", va="center")
    photo_size = 1.40
    ax_p = _add_inch_axes(0.86 - photo_size / 2.0, 0.44, photo_size, photo_size)
    photo_rgb = load_lab_photo_square(photo_path)
    ax_p.imshow(photo_rgb, origin="upper", interpolation="bilinear", rasterized=True)
    ax_p.set_xticks([])
    ax_p.set_yticks([])
    for sp in ax_p.spines.values():
        sp.set_visible(True)
        sp.set_edgecolor(INK)
        sp.set_linewidth(0.75)

    ax_p.annotate(
        r"$e_1$",
        xy=(photo_rgb.shape[1] * 0.495, photo_rgb.shape[0] * 0.055),
        xytext=(photo_rgb.shape[1] * 0.63, photo_rgb.shape[0] * 0.15),
        fontsize=7.2,
        fontweight="bold",
        color=WHITE,
        ha="left",
        va="center",
        path_effects=halo_effect(1.6, INK),
        arrowprops=dict(arrowstyle="-|>", color=WHITE, lw=0.85, mutation_scale=5.5, shrinkA=1, shrinkB=1),
        zorder=6,
    )
    ax_bg.text(0.86, 0.275, r"$R = 11.5\,\mathrm{cm}$, $k_0 = 0.793\,\mathrm{S/m}$", fontsize=6.85, color=INK, ha="center", va="center")
    ax_bg.text(0.86, 0.115, r"32 steel electrodes $\cdot$ $z = 10^{-6}\,\Omega\!\cdot\!\mathrm{m}^2$", fontsize=6.45, color=INK_SUB, ha="center", va="center")

    ax_bg.text(3.10, y_title, "(b) 32-Electrode CEM & Active Ring", fontsize=7.9, fontweight="bold", color=INK, ha="center", va="center")
    ax_b = _add_inch_axes(1.78, 0.40, 1.46, 1.46)
    ax_b.set_xlim(-1.24, 1.18)
    ax_b.set_ylim(-1.16, 1.22)
    ax_b.set_aspect("equal")
    ax_b.axis("off")

    ax_b.add_patch(Circle((0.0, 0.0), 1.0, facecolor=DOMAIN_FILL, edgecolor="none", zorder=0))
    h = 2.0 / GRID
    for j in range(GRID):
        for i in range(GRID):
            if ACTIVE_MASK[j, i]:
                ax_b.add_patch(Rectangle((i * h - 1.0, j * h - 1.0), h, h, facecolor=OUR_BLUE_PALE, edgecolor="#9CB6D1", linewidth=0.34, zorder=1))
    for i, j in ((4, 9), (5, 9), (4, 10), (5, 10)):
        ax_b.add_patch(Rectangle((i * h - 1.0, j * h - 1.0), h, h, facecolor=OUR_BLUE_LIGHT, alpha=0.58, edgecolor="none", zorder=2))
    ax_b.add_patch(Rectangle((4 * h - 1.0, 9 * h - 1.0), 2 * h, 2 * h, facecolor="none", edgecolor=INK, linewidth=1.12, zorder=3))
    for i, j in ((9, 5), (10, 5), (10, 6), (11, 5)):
        ax_b.add_patch(Rectangle((i * h - 1.0, j * h - 1.0), h, h, facecolor=BAD_RED_LIGHT, alpha=0.58, edgecolor="none", zorder=2))
    cond_outline = [
        (9 * h - 1, 5 * h - 1), (12 * h - 1, 5 * h - 1), (12 * h - 1, 6 * h - 1),
        (11 * h - 1, 6 * h - 1), (11 * h - 1, 7 * h - 1), (10 * h - 1, 7 * h - 1),
        (10 * h - 1, 6 * h - 1), (9 * h - 1, 6 * h - 1), (9 * h - 1, 5 * h - 1),
    ]
    ax_b.plot([p[0] for p in cond_outline], [p[1] for p in cond_outline], color=INK, lw=1.05, zorder=3)
    ax_b.add_patch(Circle((0.0, 0.0), ACTIVE_RADIUS, facecolor="none", edgecolor=OUR_BLUE, linestyle=(0, (3.2, 2.0)), linewidth=0.95, zorder=4))
    ax_b.add_patch(Circle((0.0, 0.0), 1.0, facecolor="none", edgecolor=PHYS_NEUMANN, linewidth=1.0, zorder=4))

    occluded_l6 = set(range(1, 11))
    hw_deg = np.degrees(HALF_WIDTH)
    step_deg = 360.0 / ELECTRODES
    for idx in range(ELECTRODES):
        theta_deg = 90.0 + idx * step_deg
        is_occl = (idx + 1) in occluded_l6
        ax_b.add_patch(
            Arc(
                (0.0, 0.0), 2.0, 2.0, angle=0.0,
                theta1=theta_deg - hw_deg, theta2=theta_deg + hw_deg,
                color="#B8C0CA" if is_occl else PHYS_ROBIN,
                linewidth=2.2 if is_occl else 2.65, capstyle="butt", zorder=5,
            )
        )
    _draw_occluded_arc(ax_b, list(range(1, 11)), radius=1.105, lw=1.2)
    ax_b.scatter([0.0], [1.00], s=14, facecolor=BAD_RED, edgecolor=WHITE, lw=0.6, zorder=7)
    ax_b.text(0.09, 1.07, r"$e_1$", fontsize=7.1, fontweight="bold", color=BAD_RED, ha="left", va="bottom")
    ax_b.text(-0.375, 0.25, r"$\Gamma_I$", fontsize=7.5, fontweight="bold", color=INK, ha="center", va="center", path_effects=halo_effect(2.0), zorder=7)
    ax_b.text(0.00, -0.57, r"$r \leq 0.94$", fontsize=6.55, fontweight="bold", color=OUR_BLUE, ha="center", va="center", path_effects=halo_effect(2.0), zorder=7)

    leg_x = 3.26
    leg_rows = [
        ("line", PHYS_ROBIN, 2.6, "-", r"$\Gamma_R$: Robin ($z\!=\!10^{-6}$)"),
        ("line", PHYS_NEUMANN, 1.2, "-", r"$\Gamma_N$: Insul. gaps"),
        ("line", OUR_BLUE, 1.1, (0, (3.0, 1.8)), r"Safe ring ($r\!\leq\!0.94$)"),
        ("box", OUR_BLUE_PALE, 0.85, "-", r"148 cells $\cdot$ $\Gamma_I$ jump"),
        ("line", MONO_MID, 1.2, (0, (2.6, 1.7)), r"Occluded ($e_1\text{–}e_{10}$)"),
    ]
    for k, (kind, col, lw, ls, lbl) in enumerate(leg_rows):
        yk = 1.62 - k * 0.25
        if kind == "line":
            ax_bg.plot([leg_x, leg_x + 0.16], [yk, yk], color=col, lw=lw, ls=ls, solid_capstyle="butt")
        else:
            ax_bg.add_patch(Rectangle((leg_x + 0.02, yk - 0.052), 0.12, 0.104, facecolor=col, edgecolor=INK, lw=0.75))
        ax_bg.text(leg_x + 0.20, yk, lbl, fontsize=6.45, color=INK, ha="left", va="center")

    ax_bg.text(3.10, 0.275, r"Split: $\psi_m = \psi_{0,m} + v_m$,  $\mu_\ell = R/(k_0 z_\ell) \approx 1.45\!\times\!10^5$", fontsize=6.6, color=INK, ha="center", va="center")
    ax_bg.text(3.10, 0.115, r"Homog. Robin on $\Gamma_R$ $\cdot$ single-layer flux jump on $\Gamma_I$", fontsize=6.4, color=INK_SUB, ha="center", va="center")

    c_mid = 5.595
    ax_bg.text(c_mid, y_title, "(c) Zero-Leakage Prior vs. Real OOD", fontsize=7.8, fontweight="bold", color=INK, ha="center", va="center")
    ax_bg.text(c_mid, 1.795, "U-Net Train: 1–2 circles (0 real scans)", fontsize=6.6, fontweight="bold", color=OUR_BLUE, ha="center", va="center")

    syn_samples = sample_synthetic_train_circles((5, 10, 13))
    mini_d = 0.50
    mini_centers = [4.91, 5.595, 6.28]
    for mc, (regime, circles) in zip(mini_centers, syn_samples):
        ax_s = _add_inch_axes(mc - mini_d / 2.0, 1.22, mini_d, mini_d)
        ax_s.set_xlim(-1.08, 1.08)
        ax_s.set_ylim(-1.08, 1.08)
        ax_s.set_aspect("equal")
        ax_s.axis("off")
        bg_disk = Circle((0.0, 0.0), 1.0, facecolor=WHITE, edgecolor="none", zorder=1)
        ax_s.add_patch(bg_disk)
        fill_col = GT_RESISTIVE if regime == "res" else GT_CONDUCTIVE
        for cx, cy, cr in circles:
            patch = Circle((cx, cy), cr, facecolor=fill_col, edgecolor="none", zorder=2)
            ax_s.add_patch(patch)
            patch.set_clip_path(bg_disk)
        ax_s.add_patch(Circle((0.0, 0.0), 1.0, facecolor="none", edgecolor=INK, linewidth=0.72, zorder=5))

    ax_bg.text(
        c_mid, 1.07,
        r"Frozen U-Net: ID $R^2\!=\!0.999$ $\to$ OOD $38\text{–}40\%$ err",
        fontsize=6.25, fontweight="bold", color=BAD_RED, ha="center", va="center",
        bbox=dict(boxstyle="round,pad=0.17", facecolor=BAD_RED_PALE, edgecolor=BAD_RED_LIGHT, lw=0.65),
        zorder=5,
    )
    ax_bg.text(c_mid, 0.895, "Unseen Real KTC Shapes (mixed contrast)", fontsize=6.4, fontweight="bold", color=INK, ha="center", va="center")

    truth_cmap = ListedColormap([WHITE, GT_RESISTIVE, GT_CONDUCTIVE])
    truth_norm = BoundaryNorm([-0.5, 0.5, 1.5, 2.5], truth_cmap.N)
    real_items = [
        (decode_mask(data["saline_drift"]["experiment"]["truth"]), "data4 (+8.3%)"),
        (decode_mask(data["gallery"]["L4_d1"]["truth"]), "L4_d1"),
        (decode_mask(data["gallery"]["L6_d3"]["truth"]), "L6_d3"),
    ]
    for mc, (mask, tag) in zip(mini_centers, real_items):
        ax_r = _add_inch_axes(mc - mini_d / 2.0, 0.315, mini_d, mini_d)
        ax_r.set_xlim(-1.08, 1.08)
        ax_r.set_ylim(-1.08, 1.08)
        ax_r.set_aspect("equal")
        ax_r.axis("off")
        rim_r = Circle((0.0, 0.0), 1.0, facecolor="none", edgecolor=INK, linewidth=0.72, zorder=4)
        im_r = ax_r.imshow(mask, extent=(-1.0, 1.0, -1.0, 1.0), origin="upper", cmap=truth_cmap, norm=truth_norm, interpolation="nearest", rasterized=True, zorder=2)
        ax_r.add_patch(rim_r)
        im_r.set_clip_path(rim_r)
        ax_bg.text(mc, 0.235, tag, fontsize=6.15, color=INK_SUB, ha="center", va="center")

    key_y = 0.095
    ax_bg.add_patch(Rectangle((4.68, key_y - 0.036), 0.095, 0.072, facecolor=GT_RESISTIVE, edgecolor=INK, lw=0.45))
    ax_bg.text(4.805, key_y, r"$k < k_0$ (resistive)", fontsize=6.15, color=INK_SUB, ha="left", va="center")
    ax_bg.add_patch(Rectangle((5.67, key_y - 0.036), 0.095, 0.072, facecolor=GT_CONDUCTIVE, edgecolor=INK, lw=0.45))
    ax_bg.text(5.795, key_y, r"$k > k_0$ (conductive)", fontsize=6.15, color=INK_SUB, ha="left", va="center")

    paths = save_figure(fig, Path(out_dir) / "ktc_hardware_cem", dpi=300, bbox_inches=None)
    plt.close(fig)
    return paths


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY, help="Path to KTC 2023 summary JSON")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Output directory for rendered figures")
    parser.add_argument("--figure", choices=("fig14", "all"), default="fig14", help="Which figure(s) to render")
    parser.add_argument("--photo", type=Path, default=None, help="Optional path to instr-001.png for --figure all")
    parser.add_argument("--no-verify-locked", action="store_true", help="Skip locked Tab. 10 numerical assertions")
    args = parser.parse_args(argv)

    data = load_and_verify(args.summary, verify_locked=not args.no_verify_locked)
    pdf14, png14 = render_fig14_recon_gallery(data, args.out_dir)
    print(f"Saved: {pdf14} ({pdf14.stat().st_size:,} bytes)")
    print(f"Saved: {png14} ({png14.stat().st_size:,} bytes)")

    if args.figure == "all":
        photo = args.photo
        if photo is not None and photo.is_file():
            pdf_hw, png_hw = render_hardware_cem(data, photo, args.out_dir)
            print(f"Saved: {pdf_hw} ({pdf_hw.stat().st_size:,} bytes)")
            print(f"Saved: {png_hw} ({png_hw.stat().st_size:,} bytes)")
        else:
            print("[Note] Skipped optional ktc_hardware_cem (pass --photo <path/to/instr-001.png> to render it).")


if __name__ == "__main__":
    main()
