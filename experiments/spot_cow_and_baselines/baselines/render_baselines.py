"""Publication-ready unified Appendix D.4 Baseline Comparison figure (Fig. 12).

Top Row:    Track 1 — 3D Moving-Dirichlet Spot Cow (DiffWoS home turf, 600 s)
Bottom Row: Track 2 — 2D Insulating-Neumann Fish   (DWoSt home turf, sigma = 0)

Generates:
  - fig12_baselines.pdf  (vector typography, fonttype=42, 0 Type-3 fonts)
  - fig12_baselines.png  (300 DPI raster preview)

Uses `drwalk.viz_style` and reads verified locked JSON files from:
  - baselines/track1_diffwos/data/spot_sculpt_results.json
  - baselines/track2_dwost_fish/data/track2_fish_fd_audit.json
  - baselines/track2_dwost_fish/data/track2_fish_opt.json
"""

from __future__ import annotations

import argparse
import json
import math
from math import isqrt
import os
from pathlib import Path
from tempfile import TemporaryDirectory

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_cache")
os.environ.setdefault("DRJIT_CACHE_DIR", "/tmp/drjit_cache")

import matplotlib
matplotlib.use("Agg")
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.image import imread, imsave
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyBboxPatch
import numpy as np

from drwalk.viz_style import (
    BAD_RED,
    BASE_TEAL,
    INK,
    OUR_BLUE,
    PHYS_DIRICHLET,
    PHYS_NEUMANN,
    RULE,
    WHITE,
    apply_drw_style,
)

BASELINES_DIR = Path(__file__).resolve().parent
T1_DIR = BASELINES_DIR / "track1_diffwos"
T2_DIR = BASELINES_DIR / "track2_dwost_fish"
TILES_DIR = T1_DIR / "data" / "tiles"

SPOT_GT_PATH = T1_DIR / "assets" / "spot_gt.obj"
TRACK1_JSON = T1_DIR / "data" / "spot_sculpt_results.json"
TRACK2_AUDIT_JSON = T2_DIR / "data" / "track2_fish_fd_audit.json"
TRACK2_OPT_JSON = T2_DIR / "data" / "track2_fish_opt.json"
DEFAULT_OUT_DIR = BASELINES_DIR.parent / "outputs" / "figures"


def _to_srgb(linear: np.ndarray) -> np.ndarray:
    lin = np.maximum(linear, 0.0)
    srgb = np.where(lin <= 0.0031308, 12.92 * lin, 1.055 * np.power(lin, 1.0 / 2.4) - 0.055)
    return np.where(lin >= 1.0, 1.0, srgb)


def _to_linear(srgb: np.ndarray) -> np.ndarray:
    s = np.clip(srgb, 0.0, 1.0)
    return np.where(s <= 0.04045, s / 12.92, np.power((s + 0.055) / 1.055, 2.4))


def _hex_to_linear(hex_color: str) -> tuple[float, float, float]:
    h = hex_color.lstrip("#")
    srgb = np.array([int(h[i : i + 2], 16) / 255.0 for i in (0, 2, 4)], dtype=np.float64)
    lin = _to_linear(srgb)
    return (float(lin[0]), float(lin[1]), float(lin[2]))


def _display_linear(hdr: np.ndarray, exposure: float = 0.78) -> np.ndarray:
    linear = np.maximum(hdr, 0.0) * (2.0**exposure)
    luma = linear @ np.array([0.2126, 0.7152, 0.0722], dtype=linear.dtype)
    knee = 0.80
    highlight = np.maximum(luma - knee, 0.0)
    mapped = np.minimum(luma, knee) + (1.0 - knee) * highlight / (highlight + 1.0 - knee)
    scale = mapped / np.maximum(luma, np.finfo(linear.dtype).tiny)
    return np.clip(linear * scale[..., None], 0.0, 1.0)


def _render_t1_tile_mitsuba(
    obj_path: Path,
    out_path: Path,
    *,
    hex_color: str = PHYS_DIRICHLET,
    width: int = 520,
    height: int = 440,
    spp: int = 64,
    seed: int = 0,
) -> np.ndarray:
    """Render a clean 3-point studio satin-clay Spot Cow tile on exact #FFFFFF via Mitsuba 3."""
    import mitsuba as mi
    mi.set_variant("scalar_rgb")

    c_lin = _hex_to_linear(hex_color)
    t_xform = mi.ScalarAffineTransform4f()

    def _rgb(v: tuple[float, float, float]) -> dict:
        return {"type": "rgb", "value": [float(x) for x in v]}

    def _light(pos, sz, rad) -> dict:
        return {
            "type": "rectangle",
            "to_world": t_xform.look_at(origin=list(pos), target=[0.0, 0.0, 0.0], up=(0, 0, 1))
            @ t_xform.scale((0.5 * sz[0], 0.5 * sz[1], 1.0)),
            "emitter": {"type": "area", "radiance": _rgb(rad)},
        }

    clay_bsdf = {
        "type": "roughplastic",
        "distribution": "ggx",
        "alpha": 0.34,
        "int_ior": 1.46,
        "ext_ior": 1.0,
        "nonlinear": True,
        "diffuse_reflectance": _rgb(c_lin),
    }
    scene_dict = {
        "type": "scene",
        "integrator": {"type": "path", "max_depth": 6, "hide_emitters": True},
        "sensor": {
            "type": "perspective",
            "to_world": t_xform.look_at(origin=(0.54, -1.56, 0.34), target=(0.0, 0.0, 0.0), up=(0, 0, 1)),
            "fov": 25.0,
            "fov_axis": "x",
            "sampler": {"type": "stratified" if isqrt(spp) ** 2 == spp else "independent", "sample_count": spp},
            "film": {
                "type": "hdrfilm", "width": width, "height": height, "pixel_format": "rgba",
                "rfilter": {"type": "gaussian", "stddev": 0.50},
            },
        },
        "spot": {
            "type": "obj",
            "filename": str(Path(obj_path).resolve(strict=True)),
            "face_normals": False,
            "bsdf": {"type": "twosided", "material": clay_bsdf},
        },
        "ambient": {"type": "constant", "radiance": _rgb((0.20, 0.20, 0.21))},
        "key": _light((-1.5, -2.4, 2.8), (1.8, 1.5), (12.5, 11.8, 11.2)),
        "fill": _light((2.4, -1.1, 1.1), (2.0, 1.6), (2.6, 2.8, 3.2)),
        "rim": _light((-0.7, 2.2, 2.3), (1.6, 1.3), (14.5, 13.8, 13.0)),
    }
    rgba = np.asarray(mi.render(mi.load_dict(scene_dict), seed=seed), dtype=np.float32).copy()
    alpha = np.clip(rgba[..., 3:4], 0.0, 1.0)
    straight = np.divide(rgba[..., :3], alpha, out=np.zeros_like(rgba[..., :3]), where=alpha > 1e-7)
    lin_fg = _display_linear(straight, exposure=0.82)
    comp_lin = lin_fg * alpha + (1.0 - alpha)
    rgb = _to_srgb(np.clip(comp_lin, 0.0, 1.0)).astype(np.float32)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out_path.parent) as work:
        staged = Path(work) / out_path.name
        imsave(staged, np.clip(rgb, 0.0, 1.0))
        staged.replace(out_path)
    return rgb


def _load_or_render_t1_tile(
    tile_name: str,
    obj_path: Path,
    *,
    tiles_dir: Path = TILES_DIR,
    re_render: bool = False,
    spp: int = 64,
    seed: int = 0,
) -> np.ndarray:
    tile_path = tiles_dir / f"{tile_name}.png"
    if tile_path.exists() and not re_render:
        return imread(tile_path)[..., :3]
    print(f"[baselines] Rendering Track 1 tile {tile_path.name} ({spp} spp)...", flush=True)
    return _render_t1_tile_mitsuba(obj_path, tile_path, hex_color=PHYS_DIRICHLET, spp=spp, seed=seed)


def _fmt_sci(val: float, digits: int = 2, bold: bool = False) -> str:
    if val <= 0.0:
        return "0"
    exp = int(math.floor(math.log10(abs(val))))
    mant = val / (10.0 ** exp)
    mant_str = f"{mant:.1f}" if digits == 1 else f"{mant:.2f}"
    if bold:
        return rf"$\mathbf{{{mant_str}\times 10^{{{exp}}}}}$"
    return rf"${mant_str}\times 10^{{{exp}}}$"


def _fmt_gain(g: float) -> str:
    if g >= 1e3:
        return f"{g/1e3:.0f}k×" if g >= 1e4 else f"{g/1e3:.1f}k×"
    if g >= 100:
        return f"{g:.0f}×"
    return f"{g:.1f}×"


def _close_loop(pts: np.ndarray) -> np.ndarray:
    return np.vstack([pts, pts[0:1]])


def build_unified_figure(
    t1_json: Path = TRACK1_JSON,
    t2_audit_json: Path = TRACK2_AUDIT_JSON,
    t2_opt_json: Path = TRACK2_OPT_JSON,
    out_dir: Path = DEFAULT_OUT_DIR,
    *,
    tiles_dir: Path = TILES_DIR,
    re_render: bool = False,
    spp: int = 64,
) -> dict[str, Path]:
    """Compose and save Fig. 12 (`fig12_baselines.{pdf,png}`)."""
    apply_drw_style(schematic=False)

    t1_data = json.loads(t1_json.read_text(encoding="utf-8"))
    t1 = t1_data["track1_dirichlet"]
    t2_audit = json.loads(t2_audit_json.read_text(encoding="utf-8"))
    t2_opt = json.loads(t2_opt_json.read_text(encoding="utf-8"))
    budget_t1 = int(round(float(t1_data.get("budget_s", 600.0))))

    fig_w, fig_h = 6.75, 5.12
    fig = Figure(figsize=(fig_w, fig_h), dpi=300, facecolor=WHITE)
    FigureCanvasAgg(fig)

    left_strip, right_margin = 0.36, 0.05
    top_margin, bot_margin, row_gap = 0.07, 0.08, 0.22
    top_row_h = 1.94
    bot_row_h = fig_h - top_margin - bot_margin - row_gap - top_row_h
    y_top_bot = fig_h - top_margin - top_row_h
    y_bot_bot = bot_margin
    y_bot_top = y_bot_bot + bot_row_h

    # =========================================================================
    # TOP ROW — Track 1: 3D Moving-Dirichlet Spot Cow
    # =========================================================================
    bar_x = 0.05 / fig_w
    fig.patches.append(FancyBboxPatch(
        (bar_x, (y_top_bot + 0.05) / fig_h), 0.036 / fig_w, (top_row_h - 0.10) / fig_h,
        boxstyle="round,pad=0.0,rounding_size=0.004",
        transform=fig.transFigure, facecolor=PHYS_DIRICHLET, edgecolor="none",
    ))
    fig.text(
        0.210 / fig_w, (y_top_bot + 0.5 * top_row_h) / fig_h,
        "Track 1: 3D Moving Dirichlet\n" + rf"($k{{=}}1,\;\sigma{{=}}4,\;{budget_t1}\,$s)",
        ha="center", va="center", rotation=90,
        fontsize=8.2, fontweight="bold", color=INK, linespacing=1.18,
    )

    def _resolve_t1_obj(rel: str) -> Path:
        p = Path(rel)
        if p.is_absolute() or p.is_file():
            return p
        cand = t1_json.parent / p
        return cand if cand.is_file() else (T1_DIR / p)

    t1_panels = [
        {"tile": "t1_diffwos", "title": "DiffWoS (Miller '24)", "accent": BAD_RED,
         "obj": _resolve_t1_obj(t1["t1_diffwos"]["mesh_path"]), "rec": t1["t1_diffwos"]},
        {"tile": "t1_drwalk_no_prior", "title": "DR.Walk w/o prior", "accent": BASE_TEAL,
         "obj": _resolve_t1_obj(t1["t1_drwalk_no_prior"]["mesh_path"]), "rec": t1["t1_drwalk_no_prior"]},
        {"tile": "t1_drwalk_prior", "title": "DR.Walk + FVM prior", "accent": OUR_BLUE,
         "obj": _resolve_t1_obj(t1["t1_drwalk_prior"]["mesh_path"]), "rec": t1["t1_drwalk_prior"]},
        {"tile": "t1_spot_gt", "title": "Target Spot", "accent": INK, "obj": SPOT_GT_PATH, "rec": None},
    ]

    col_gap_t1 = 0.060
    card_w = (fig_w - left_strip - right_margin - 3 * col_gap_t1) / 4.0
    title_h, footer_h, img_pad = 0.24, 0.39, 0.025
    img_h = top_row_h - title_h - footer_h - 2 * img_pad
    img_w = card_w - 2 * img_pad

    for c_idx, p in enumerate(t1_panels):
        x_card_left = left_strip + c_idx * (card_w + col_gap_t1)
        accent = p["accent"]
        lw = 1.35 if accent == OUR_BLUE else (0.95 if accent != INK else 0.85)
        ls = "--" if accent == INK else "-"

        fig.patches.append(FancyBboxPatch(
            (x_card_left / fig_w, y_top_bot / fig_h), card_w / fig_w, top_row_h / fig_h,
            boxstyle="round,pad=0.0,rounding_size=0.008",
            transform=fig.transFigure, facecolor="none", edgecolor=accent, linewidth=lw, linestyle=ls, zorder=10,
        ))
        fig.text(
            (x_card_left + 0.5 * card_w) / fig_w, (y_top_bot + top_row_h - 0.125) / fig_h,
            p["title"], ha="center", va="center", fontsize=8.4, fontweight="bold", color=accent,
        )

        tile = _load_or_render_t1_tile(p["tile"], p["obj"], tiles_dir=tiles_dir, re_render=re_render, spp=spp, seed=10 * c_idx)
        ax_img = fig.add_axes([
            (x_card_left + img_pad) / fig_w, (y_top_bot + footer_h + img_pad) / fig_h,
            img_w / fig_w, img_h / fig_h,
        ])
        ax_img.imshow(tile, interpolation="lanczos")
        ax_img.set_axis_off()

        sep_y = (y_top_bot + footer_h) / fig_h
        fig.lines.append(Line2D(
            [(x_card_left + 0.06) / fig_w, (x_card_left + card_w - 0.06) / fig_w],
            [sep_y, sep_y], transform=fig.transFigure, color=RULE, linewidth=0.55,
        ))

        rec = p["rec"]
        if rec is None:
            line1, line2 = "Ground Truth (5,856 faces)", "IoU 1.000 · CD 0.0 mm"
        else:
            mse = float(rec["blind_eval"]["blind_pde_mse"])
            iou = float(rec["geometry"]["iou_128"])
            cd = float(rec["geometry"]["chamfer_l1_mm"])
            line1 = f"MSE {_fmt_sci(mse, bold=(accent == OUR_BLUE))}"
            line2 = f"IoU {iou:.3f} · CD {cd:.1f} mm"

        fig.text((x_card_left + 0.5 * card_w) / fig_w, (y_top_bot + 0.260) / fig_h, line1,
                 ha="center", va="center", fontsize=7.95 if rec is None else 8.0,
                 fontweight="bold" if accent == OUR_BLUE else "normal", color=INK)
        fig.text((x_card_left + 0.5 * card_w) / fig_w, (y_top_bot + 0.105) / fig_h, line2,
                 ha="center", va="center", fontsize=8.0,
                 fontweight="bold" if accent == OUR_BLUE else "normal", color=INK)

    y_div = (y_bot_bot + bot_row_h + 0.5 * row_gap) / fig_h
    fig.lines.append(Line2D([left_strip / fig_w, (fig_w - right_margin) / fig_w],
                            [y_div, y_div], transform=fig.transFigure, color=RULE, linewidth=0.65))

    # =========================================================================
    # BOTTOM ROW — Track 2: 2D Insulating-Neumann Fish
    # =========================================================================
    fig.patches.append(FancyBboxPatch(
        (bar_x, (y_bot_bot + 0.05) / fig_h), 0.036 / fig_w, (bot_row_h - 0.10) / fig_h,
        boxstyle="round,pad=0.0,rounding_size=0.004",
        transform=fig.transFigure, facecolor=PHYS_NEUMANN, edgecolor="none",
    ))
    fig.text(
        0.210 / fig_w, (y_bot_bot + 0.5 * bot_row_h) / fig_h,
        "Track 2: 2D Insulating Neumann\n" + r"(DWoSt Fig. 12, $k{=}1,\;\sigma{=}0$)",
        ha="center", va="center", rotation=90,
        fontsize=8.2, fontweight="bold", color=INK, linespacing=1.18,
    )

    leg_handles = [
        Line2D([0], [0], color=BAD_RED, lw=1.6, label="DWoSt (Yu '25)"),
        Line2D([0], [0], color=BASE_TEAL, lw=1.6, label="DR.Walk w/o prior (Eq. 12)"),
        Line2D([0], [0], color=OUR_BLUE, lw=1.8, label="DR.Walk + Prior"),
        Line2D([0], [0], color=INK, lw=1.25, ls="--", label="Target fish"),
        Line2D([0], [0], color=INK, lw=0.95, ls=":", label="Initial shape"),
    ]
    fig.legend(
        handles=leg_handles, loc="upper center",
        bbox_to_anchor=((left_strip + 0.5 * (fig_w - left_strip - right_margin)) / fig_w, (y_bot_top + 0.025) / fig_h),
        ncol=5, frameon=False, fontsize=8.0, handlelength=1.30, handletextpad=0.38, columnspacing=0.78,
    )

    y_ax_bot = y_bot_bot + 0.42
    y_panel_title = y_bot_top - 0.36
    ax_h = (y_panel_title - 0.10) - y_ax_bot

    # Panel (a): 3-DOF Convergence + Domain Inset
    x_a0, w_ax_a = left_strip + 0.48, 1.70
    ax_a = fig.add_axes([x_a0 / fig_w, y_ax_bot / fig_h, w_ax_a / fig_w, ax_h / fig_h])
    t2a = t2_opt["track2a_3dof"]
    iters_a = np.array(t2a["methods"]["dwost"]["hist_iter"], dtype=np.float64)

    for key, lbl, col, lw in (
        ("dwost", "DWoSt (Yu '25)", BAD_RED, 1.40),
        ("drwalk_no_prior", "DR.Walk w/o prior", BASE_TEAL, 1.40),
        ("drwalk_prior", "DR.Walk + Prior", OUR_BLUE, 1.65),
    ):
        m = t2a["methods"][key]
        med = np.array(m["hist_loss_median"], dtype=np.float64)
        q25 = np.array(m["hist_loss_q25"], dtype=np.float64)
        q75 = np.array(m["hist_loss_q75"], dtype=np.float64)
        ax_a.fill_between(iters_a, np.maximum(q25, 1e-9), np.maximum(q75, 1e-9), color=col, alpha=0.16, linewidth=0.0)
        ax_a.plot(iters_a, np.maximum(med, 1e-9), color=col, linewidth=lw, label=lbl)

    ax_a.set_yscale("log")
    ax_a.set_xlim(0, 200)
    ax_a.set_ylim(1.5e-9, 3e-3)
    ax_a.set_xticks([0, 50, 100, 150, 200])
    ax_a.set_yticks([1e-8, 1e-6, 1e-4, 1e-3])
    ax_a.tick_params(labelsize=8.0, pad=2.0)
    ax_a.grid(True, which="major", axis="y", color=RULE, linewidth=0.45, linestyle=":")
    ax_a.set_xlabel("Iteration (Fig. 12: 200 steps)", fontsize=8.2, labelpad=2.5, color=INK)
    ax_a.set_ylabel("True BEM PDE Loss", fontsize=8.2, labelpad=2.0, color=INK)
    fig.text((x_a0 + 0.5 * w_ax_a) / fig_w, y_panel_title / fig_h, "(a) 3-DOF Fish (5-seed IQR)",
             ha="center", va="center", fontsize=8.4, fontweight="bold", color=INK)

    ins_w = ins_h = 0.78
    ax_ins = fig.add_axes([
        (x_a0 + w_ax_a - ins_w - 0.01) / fig_w, (y_ax_bot + ax_h - ins_h - 0.01) / fig_h,
        ins_w / fig_w, ins_h / fig_h,
    ])
    ax_ins.set_facecolor("none")
    ax_ins.add_patch(Circle((0.0, 0.0), 1.0, facecolor=WHITE, edgecolor=INK, linewidth=0.80, zorder=1))
    prb_a = np.array(t2a["probes_xy"], dtype=np.float64)
    ax_ins.scatter(prb_a[:, 0], prb_a[:, 1], s=3.4, color=INK, alpha=0.85, zorder=3, linewidths=0.0)
    init_c_a = _close_loop(np.array(t2a["init_contour_xy"], dtype=np.float64))
    tgt_c_a = _close_loop(np.array(t2a["target_contour_xy"], dtype=np.float64))
    ax_ins.plot(init_c_a[:, 0], init_c_a[:, 1], color=INK, linewidth=0.70, linestyle=":", zorder=2)
    ax_ins.plot(tgt_c_a[:, 0], tgt_c_a[:, 1], color=INK, linewidth=0.85, linestyle="--", zorder=4)
    dw_med = t2a["methods"]["dwost"]["seeds"][t2a["methods"]["dwost"]["median_seed_idx"]]
    dr_med = t2a["methods"]["drwalk_prior"]["seeds"][t2a["methods"]["drwalk_prior"]["median_seed_idx"]]
    ax_ins.plot(*_close_loop(np.array(dw_med["final_contour_xy"])).T, color=BAD_RED, linewidth=1.35, alpha=0.85, zorder=5)
    ax_ins.plot(*_close_loop(np.array(dr_med["final_contour_xy"])).T, color=OUR_BLUE, linewidth=0.95, zorder=6)
    ax_ins.set_xlim(-1.08, 1.08)
    ax_ins.set_ylim(-1.08, 1.08)
    ax_ins.set_aspect("equal")
    ax_ins.set_axis_off()

    # Panel (b): Equal-Time Gradient Rel. MSE
    x_b0, w_ax_b = x_a0 + w_ax_a + 0.52, 1.54
    ax_b = fig.add_axes([x_b0 / fig_w, y_ax_bot / fig_h, w_ax_b / fig_w, ax_h / fig_h])
    t2b_audit_key = "track2b_21dof" if "track2b_21dof" in t2_audit else "track2b_17dof"
    n_dof_2b = int(t2_audit[t2b_audit_key]["n_dof"])
    groups = [("3-DOF\n(Fig. 12)", t2_audit["track2a_3dof"]["methods"]),
              (f"{n_dof_2b}-DOF\n(Sculpting)", t2_audit[t2b_audit_key]["methods"])]
    x_centers = np.array([0.0, 1.38])
    bar_w, offsets = 0.22, [-0.32, 0.0, 0.32]
    keys_bar = ["dwost", "drwalk_no_prior", "drwalk_prior"]
    colors_bar = [BAD_RED, BASE_TEAL, OUR_BLUE]

    for g_idx, (_, mdict) in enumerate(groups):
        for k_idx, key in enumerate(keys_bar):
            val = float(mdict[key]["rel_mse_times_s"])
            gain = float(mdict[key]["equal_time_gain_vs_dwost"])
            bx = x_centers[g_idx] + offsets[k_idx]
            ax_b.bar(bx, val, width=bar_w * 0.90, color=colors_bar[k_idx], edgecolor=INK, linewidth=0.55, zorder=3)
            if k_idx > 0:
                ax_b.text(
                    bx + (0.04 if k_idx == 2 else 0.13), val * 1.42, _fmt_gain(gain),
                    ha="center", va="bottom", fontsize=7.95,
                    fontweight="bold" if k_idx == 2 else "normal", color=colors_bar[k_idx],
                    bbox=dict(facecolor=WHITE, edgecolor="none", pad=0.25, alpha=0.85), zorder=5,
                )

    ax_b.set_yscale("log")
    ax_b.set_xlim(-0.56, 2.04)
    ax_b.set_ylim(5e-3, 3.5e2)
    ax_b.set_yticks([1e-2, 1e-1, 1e0, 1e1, 1e2])
    ax_b.set_xticks(x_centers)
    ax_b.set_xticklabels([g[0] for g in groups], fontsize=8.0, color=INK)
    ax_b.tick_params(axis="y", labelsize=8.0, pad=2.0)
    ax_b.tick_params(axis="x", pad=2.0)
    ax_b.grid(True, which="major", axis="y", color=RULE, linewidth=0.45, linestyle=":")
    ax_b.set_ylabel(r"Equal-Time Rel. MSE ($\downarrow$)", fontsize=8.2, labelpad=2.0, color=INK)
    fig.text((x_b0 + 0.48 * w_ax_b) / fig_w, y_panel_title / fig_h, r"(b) Equal-Time Var. ($K{=}32$)",
             ha="center", va="center", fontsize=8.4, fontweight="bold", color=INK)

    # Panel (c): 21-DOF Free-Form Fish Sculpting
    t2b_opt_key = "track2b_21dof" if "track2b_21dof" in t2_opt else "track2b_17dof"
    t2b = t2_opt[t2b_opt_key]
    budget_2b_s = int(round(float(t2b["budget_s"])))

    x_c0 = x_b0 + w_ax_b + 0.20
    w_c_tot = (fig_w - right_margin) - x_c0
    c_footer_h = 0.54
    c_plot_top = y_panel_title - 0.11
    c_plot_bot = y_bot_bot + c_footer_h + 0.04
    c_plot_side = min(w_c_tot - 0.02, c_plot_top - c_plot_bot)
    c_plot_x = x_c0 + 0.5 * (w_c_tot - c_plot_side)
    c_plot_y = c_plot_bot + 0.5 * ((c_plot_top - c_plot_bot) - c_plot_side)

    fig.text((x_c0 + 0.50 * w_c_tot) / fig_w, y_panel_title / fig_h,
             f"(c) {t2b['n_dof']}-DOF Sculpting ({budget_2b_s} s)",
             ha="center", va="center", fontsize=8.4, fontweight="bold", color=INK)

    ax_c = fig.add_axes([c_plot_x / fig_w, c_plot_y / fig_h, c_plot_side / fig_w, c_plot_side / fig_h])
    prb_b = np.array(t2b["probes_xy"], dtype=np.float64)
    init_c_b = _close_loop(np.array(t2b["init_contour_xy"], dtype=np.float64))
    tgt_c_b = _close_loop(np.array(t2b["target_contour_xy"], dtype=np.float64))

    ax_c.scatter(prb_b[:, 0], prb_b[:, 1], s=6.5, color=INK, alpha=0.85, linewidths=0.0, zorder=2)
    ax_c.plot(init_c_b[:, 0], init_c_b[:, 1], color=INK, linewidth=0.80, linestyle=":", zorder=2)
    ax_c.plot(tgt_c_b[:, 0], tgt_c_b[:, 1], color=INK, linewidth=1.20, linestyle="--", zorder=3)

    for key, col, lw, zo in (("dwost", BAD_RED, 1.30, 4), ("drwalk_no_prior", BASE_TEAL, 1.30, 5), ("drwalk_prior", OUR_BLUE, 1.55, 6)):
        m_rec = t2b["methods"][key]
        med_run = m_rec["seeds"][m_rec["median_seed_idx"]]
        ax_c.plot(*_close_loop(np.array(med_run["final_contour_xy"])).T, color=col, linewidth=lw, zorder=zo)

    ax_c.set_xlim(-0.50, 0.50)
    ax_c.set_ylim(-0.50, 0.50)
    ax_c.set_aspect("equal")
    ax_c.set_axis_off()
    ax_c.add_patch(Circle((0.0, 0.0), 0.46, facecolor="none", edgecolor=RULE, linewidth=0.55, linestyle=":", zorder=1))

    sep_yc = (y_bot_bot + c_footer_h) / fig_h
    fig.lines.append(Line2D([(x_c0 + 0.02) / fig_w, (x_c0 + w_c_tot - 0.01) / fig_w],
                            [sep_yc, sep_yc], transform=fig.transFigure, color=RULE, linewidth=0.55))
    for r_i, (short_lbl, col, m_rec, is_bold) in enumerate((
        ("DWoSt", BAD_RED, t2b["methods"]["dwost"], False),
        ("w/o prior", BASE_TEAL, t2b["methods"]["drwalk_no_prior"], False),
        ("+ Prior", OUR_BLUE, t2b["methods"]["drwalk_prior"], True),
    )):
        yy = (y_bot_bot + c_footer_h - 0.115 - r_i * 0.165) / fig_h
        fig.text((x_c0 + 0.01) / fig_w, yy, short_lbl, ha="left", va="center", fontsize=8.0, fontweight="bold", color=col)
        fig.text(
            (x_c0 + w_c_tot - 0.01) / fig_w, yy,
            f"IoU {float(m_rec['final_iou_median']):.3f} · {_fmt_sci(float(m_rec['final_bem_loss_median']), digits=1, bold=is_bold)}",
            ha="right", va="center", fontsize=8.0, fontweight="bold" if is_bold else "normal", color=INK,
        )

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = out_dir / "fig12_baselines.pdf"
    png_path = out_dir / "fig12_baselines.png"
    fig.savefig(pdf_path, facecolor=WHITE, dpi=300)
    fig.savefig(png_path, facecolor=WHITE, dpi=300)
    print(f"[baselines] Rendered Fig. 12 -> {pdf_path} and {png_path}", flush=True)
    return {"pdf": pdf_path, "png": png_path}


def main() -> None:
    parser = argparse.ArgumentParser(description="Render Appendix D.4 Unified Baselines Figure (Fig. 12)")
    parser.add_argument("--t1-json", type=Path, default=TRACK1_JSON)
    parser.add_argument("--t2-audit-json", type=Path, default=TRACK2_AUDIT_JSON)
    parser.add_argument("--t2-opt-json", type=Path, default=TRACK2_OPT_JSON)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--tiles-dir", type=Path, default=TILES_DIR)
    parser.add_argument("--re-render", action="store_true", help="Re-render Track 1 Mitsuba tiles")
    parser.add_argument("--spp", type=int, default=64)
    args = parser.parse_args()
    build_unified_figure(
        t1_json=args.t1_json,
        t2_audit_json=args.t2_audit_json,
        t2_opt_json=args.t2_opt_json,
        out_dir=args.out_dir,
        tiles_dir=args.tiles_dir,
        re_render=args.re_render,
        spp=args.spp,
    )


if __name__ == "__main__":
    main()
