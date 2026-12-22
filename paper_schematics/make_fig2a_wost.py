#!/usr/bin/env python3
"""Figure 2(a): Classic Walk-on-Stars (WoSt) schematic in a mixed-BC domain.

Monochrome architectural geometry with strictly two focal accents from drwalk.viz_style:
  1. Star-shaped ball St(x_0) = Omega cap B(x_0, R) in signature Cobalt Blue.
  2. Visibility silhouette point `sil.` in a single crisp Warm Ochre dot.

Exact panel canvas: 1.85 in x 1.55 in (matching fig2b_residual_cv.pdf).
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
from matplotlib.patches import Polygon
from matplotlib.path import Path as MplPath

from drwalk.viz_style import (
    ACCENT_OCHRE,
    INK,
    INK_SUB,
    MONO_LIGHT,
    MONO_MID,
    OUR_BLUE,
    OUR_BLUE_LIGHT,
    OUR_BLUE_PALE,
    WHITE,
    apply_drw_style,
    halo_effect,
)

DEFAULT_OUT_DIR = Path(__file__).resolve().parent / "outputs"


def make_organic_domain(n: int = 900) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Smooth organic kidney/bean domain Omega with an upper Neumann concavity."""
    t = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    ang_notch = np.deg2rad(92.0)
    d_ang = np.arctan2(np.sin(t - ang_notch), np.cos(t - ang_notch))

    r = (
        0.362
        + 0.054 * np.cos(2.0 * t)
        + 0.010 * np.cos(t)
        - 0.018 * np.sin(t)
        - 0.172 * np.exp(-0.5 * (d_ang / 0.33) ** 2)
    )
    cx, cy = 0.515, 0.500
    x = cx + 1.06 * r * np.cos(t)
    y = cy + 0.94 * r * np.sin(t)
    pts = np.column_stack([x, y])

    dp = np.roll(pts, -1, axis=0) - np.roll(pts, 1, axis=0)
    tang = dp / np.linalg.norm(dp, axis=1, keepdims=True)
    n_in = np.column_stack([-tang[:, 1], tang[:, 0]])
    return t, pts, n_in


def ray_hit_polygon(
    origin: np.ndarray, direction: np.ndarray, poly: np.ndarray
) -> tuple[float, np.ndarray]:
    """Smallest positive distance t where ray origin + t*dir intersects poly."""
    d = direction / np.linalg.norm(direction)
    p0 = poly
    p1 = np.roll(poly, -1, axis=0)
    e = p1 - p0
    denom = d[0] * e[:, 1] - d[1] * e[:, 0]
    valid = np.abs(denom) > 1e-12

    diff = p0 - origin[None, :]
    t_vals = np.full(len(poly), np.inf)
    s_vals = np.full(len(poly), -1.0)
    t_vals[valid] = (diff[valid, 0] * e[valid, 1] - diff[valid, 1] * e[valid, 0]) / denom[valid]
    s_vals[valid] = (diff[valid, 0] * d[1] - diff[valid, 1] * d[0]) / denom[valid]

    hits = (t_vals > 1e-4) & (s_vals >= 0.0) & (s_vals <= 1.0)
    if not np.any(hits):
        return float(np.inf), origin.copy()
    best_t = float(np.min(t_vals[hits]))
    return best_t, origin + best_t * d


def find_visible_silhouette(
    origin: np.ndarray, pts: np.ndarray, n_in: np.ndarray, mask: np.ndarray
) -> tuple[int, np.ndarray, float]:
    """Closest visible silhouette point on masked arc where (p - origin) . n_in == 0."""
    v = pts - origin[None, :]
    dots = np.sum(v * n_in, axis=1)
    n = len(pts)
    best_idx = -1
    best_pt = origin.copy()
    best_dist = float(np.inf)

    for i in range(n):
        j = (i + 1) % n
        if not (mask[i] and mask[j]):
            continue
        if dots[i] * dots[j] <= 0.0:
            denom = dots[i] - dots[j]
            alpha = 0.0 if abs(denom) < 1e-12 else float(dots[i] / denom)
            alpha = float(np.clip(alpha, 0.0, 1.0))
            p = (1.0 - alpha) * pts[i] + alpha * pts[j]
            dist = float(np.linalg.norm(p - origin))
            if dist < 0.05:
                continue
            t_hit, _ = ray_hit_polygon(origin, (p - origin) / dist, pts)
            if t_hit >= dist - 0.015 and dist < best_dist:
                best_dist = dist
                best_idx = i
                best_pt = p
    return best_idx, best_pt, best_dist


def build_star_region(
    origin: np.ndarray, radius: float, poly: np.ndarray, n_rays: int = 360
) -> np.ndarray:
    """Exact star-shaped visibility polygon St(origin, radius) = Omega cap B(origin, R)."""
    angles = np.linspace(0.0, 2.0 * np.pi, n_rays, endpoint=False)
    verts = []
    for ang in angles:
        d = np.array([np.cos(ang), np.sin(ang)])
        t_hit, _ = ray_hit_polygon(origin, d, poly)
        verts.append(origin + min(radius, t_hit) * d)
    return np.asarray(verts)


def split_circle_by_domain(
    center: np.ndarray, radius: float, domain_poly: np.ndarray, n: int = 1440
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Split circle B(center, radius) into strictly non-overlapping interior & exterior arcs."""
    angles = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    cpts = np.column_stack([
        center[0] + radius * np.cos(angles),
        center[1] + radius * np.sin(angles),
    ])
    inside = MplPath(domain_poly).contains_points(cpts)
    trans = np.where(inside != np.roll(inside, 1))[0]
    if len(trans) == 0:
        closed = np.vstack([cpts, cpts[0]])
        return ([closed], []) if inside[0] else ([], [closed])

    shift = int(trans[0])
    cpts = np.roll(cpts, -shift, axis=0)
    inside = np.roll(inside, -shift)
    starts = np.where(inside != np.roll(inside, 1))[0]

    runs_in: list[np.ndarray] = []
    runs_out: list[np.ndarray] = []
    for k, s in enumerate(starts):
        e = int(starts[k + 1]) if k + 1 < len(starts) else n
        seg = cpts[s:e]
        prev_pt = 0.5 * (cpts[(s - 1) % n] + cpts[s])
        next_pt = 0.5 * (cpts[e - 1] + cpts[e % n])
        seg_full = np.vstack([prev_pt, seg, next_pt])
        if inside[s]:
            runs_in.append(seg_full)
        else:
            runs_out.append(seg_full)
    return runs_in, runs_out


def render(out_dir: Path = DEFAULT_OUT_DIR, *, save_png: bool = False) -> Path:
    apply_drw_style(schematic=True)

    t, pts, n_in = make_organic_domain(900)
    deg = np.rad2deg(t)

    mask_N = (deg >= 42.0) & (deg <= 212.0)
    mask_R = (deg >= 212.0) & (deg <= 312.0)

    idx_D = np.concatenate([np.where(deg >= 312.0)[0], np.where(deg <= 42.0)[0]])
    idx_N = np.where(mask_N)[0]
    idx_R = np.where(mask_R)[0]

    x0 = np.array([0.282, 0.486])
    sil_idx, s_pt, d_sil = find_visible_silhouette(x0, pts, n_in, mask_N)
    assert sil_idx >= 0, "No visible silhouette point found on Gamma_N."

    d_D0 = float(np.min(np.linalg.norm(pts[idx_D] - x0[None, :], axis=1)))
    d_N0 = float(np.min(np.linalg.norm(pts[idx_N] - x0[None, :], axis=1)))
    assert d_sil < d_D0
    assert d_N0 < d_sil
    R0 = d_sil
    assert x0[0] - R0 > 0.012

    v0 = np.array([-0.34, 0.94])
    v0 /= np.linalg.norm(v0)
    t_hit0, x1 = ray_hit_polygon(x0, v0, pts)
    assert t_hit0 < R0
    i_x1 = int(np.argmin(np.linalg.norm(pts - x1[None, :], axis=1)))
    assert mask_N[i_x1]

    v1 = np.array([0.745, -0.667])
    v1 /= np.linalg.norm(v1)
    assert float(np.dot(v1, n_in[i_x1])) > 0.25
    step1_len = 0.520
    t_hit1, _ = ray_hit_polygon(x1 + 1e-3 * n_in[i_x1], v1, pts)
    assert step1_len < t_hit1 - 0.08
    x2 = x1 + step1_len * v1
    assert float(np.linalg.norm(x2 - x0)) > R0 + 0.045

    eps_w = 0.058
    i_target = int(np.argmin(np.abs(deg - 350.0)))
    v2 = pts[i_target] - x2
    v2 /= np.linalg.norm(v2)
    t_hit2, _ = ray_hit_polygon(x2, v2, pts)
    x3 = x2 + (t_hit2 - 0.46 * eps_w) * v2
    d_x3_D = float(np.min(np.linalg.norm(pts[idx_D] - x3[None, :], axis=1)))
    assert 0.25 * eps_w < d_x3_D < 0.80 * eps_w

    star_poly = build_star_region(x0, R0, pts, n_rays=360)

    fig = plt.figure(figsize=(1.85, 1.55))
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0.0, 1.12)
    ax.set_ylim(0.0, 0.9384)
    ax.set_aspect("equal", adjustable="box")
    ax.axis("off")

    ax.add_patch(Polygon(pts, closed=True, facecolor=WHITE, edgecolor="none", zorder=0))

    pts_D = pts[idx_D]
    n_D = n_in[idx_D]
    pts_D_in = pts_D + eps_w * n_D
    ax.add_patch(Polygon(np.vstack([pts_D, pts_D_in[::-1]]), closed=True, facecolor=MONO_LIGHT, edgecolor="none", zorder=1))
    ax.plot(pts_D_in[:, 0], pts_D_in[:, 1], color=MONO_MID, lw=0.80, ls=(0, (2.2, 1.8)), zorder=2)

    ax.add_patch(Polygon(star_poly, closed=True, facecolor=OUR_BLUE_PALE, edgecolor="none", zorder=1.5))
    ax.add_patch(Polygon(star_poly, closed=True, facecolor=OUR_BLUE, alpha=0.055, edgecolor="none", zorder=1.6))

    runs_in, runs_out = split_circle_by_domain(x0, R0, pts, n=1440)
    for seg in runs_out:
        ax.plot(seg[:, 0], seg[:, 1], color=OUR_BLUE_LIGHT, lw=0.85, ls=(0, (2.2, 2.2)), dash_capstyle="butt", zorder=2.2)
    for seg in runs_in:
        ax.plot(seg[:, 0], seg[:, 1], color=OUR_BLUE, lw=1.30, ls=(0, (3.5, 2.2)), dash_capstyle="butt", zorder=2.5)

    idx_N_draw = np.arange(idx_N[0], idx_N[-1] + 2) % len(pts)
    idx_R_draw = np.arange(idx_R[0], idx_R[-1] + 2) % len(pts)
    ax.plot(pts[idx_N_draw, 0], pts[idx_N_draw, 1], color=INK_SUB, lw=1.50, solid_capstyle="butt", solid_joinstyle="round", zorder=5)
    ax.plot(pts[idx_R_draw, 0], pts[idx_R_draw, 1], color=INK_SUB, lw=1.50, solid_capstyle="butt", solid_joinstyle="round", zorder=5)
    ax.plot(pts[idx_D, 0], pts[idx_D, 1], color=INK, lw=1.85, solid_capstyle="butt", solid_joinstyle="round", zorder=5.2)

    for bi in (idx_N[0], idx_N[-1], idx_R[-1]):
        pb, nb = pts[bi], n_in[bi]
        ax.plot(
            [pb[0] - 0.022 * nb[0], pb[0] + 0.022 * nb[0]],
            [pb[1] - 0.022 * nb[1], pb[1] + 0.022 * nb[1]],
            color=INK,
            lw=1.05,
            solid_capstyle="round",
            zorder=6,
        )

    dir_sil = (s_pt - x0) / np.linalg.norm(s_pt - x0)
    p_ext = s_pt + 0.135 * dir_sil
    ax.plot([s_pt[0], p_ext[0]], [s_pt[1], p_ext[1]], color=INK_SUB, lw=0.85, ls=(0, (2.5, 2.0)), zorder=6.2)
    ax.annotate(
        "",
        xy=s_pt,
        xytext=x0,
        arrowprops=dict(arrowstyle="-|>", color=OUR_BLUE, lw=1.05, mutation_scale=6.4, shrinkA=3.4, shrinkB=4.3),
        zorder=6.5,
    )

    walk_kw = dict(arrowstyle="-|>", color=INK, lw=1.20, mutation_scale=7.0, shrinkA=3.2, shrinkB=3.8)
    ax.annotate("", xy=x1, xytext=x0, arrowprops=walk_kw, zorder=7.5)
    ax.annotate("", xy=x2, xytext=x1, arrowprops=walk_kw, zorder=7.5)
    ax.annotate("", xy=x3, xytext=x2, arrowprops={**walk_kw, "shrinkB": 4.4}, zorder=7.5)

    ax.scatter(*x0, s=24, marker="o", facecolor=INK, edgecolor=WHITE, lw=0.70, zorder=9)
    ax.scatter(*x1, s=30, marker="o", facecolor=WHITE, edgecolor=INK, lw=1.35, zorder=9.5)
    ax.scatter(*x2, s=24, marker="o", facecolor=INK, edgecolor=WHITE, lw=0.70, zorder=9)
    ax.scatter(*x3, s=34, marker="X", facecolor=INK, edgecolor=WHITE, lw=0.60, zorder=10)
    ax.scatter(*s_pt, s=34, marker="o", facecolor=ACCENT_OCHRE, edgecolor=INK, lw=0.90, zorder=10)

    i_eps = int(np.argmin(np.abs(deg - 27.0)))
    p_eps_out = pts[i_eps]
    p_eps_in = p_eps_out + eps_w * n_in[i_eps]
    ax.annotate(
        "",
        xy=p_eps_out,
        xytext=p_eps_in,
        arrowprops=dict(arrowstyle="<->", color=INK_SUB, lw=0.75, mutation_scale=4.2, shrinkA=0.4, shrinkB=1.0),
        zorder=8,
    )
    p_eps_lbl = p_eps_in + 0.044 * n_in[i_eps] + np.array([0.004, 0.002])
    ax.text(p_eps_lbl[0], p_eps_lbl[1], r"$\varepsilon$", fontsize=10.0, color=INK, ha="right", va="center", zorder=10, path_effects=halo_effect(1.8, WHITE))

    ax.text(x0[0] - 0.036, x0[1] - 0.004, r"$\mathbf{x}_0$", fontsize=10.2, color=INK, ha="right", va="center", zorder=11, path_effects=halo_effect(1.8, OUR_BLUE_PALE))
    ax.text(x1[0] - 0.032, x1[1] + 0.030, r"$\mathbf{x}_1$", fontsize=10.2, color=INK, ha="right", va="bottom", zorder=11, path_effects=halo_effect(1.8, WHITE))
    ax.text(x2[0] + 0.004, x2[1] - 0.040, r"$\mathbf{x}_2$", fontsize=10.2, color=INK, ha="center", va="top", zorder=11, path_effects=halo_effect(1.8, WHITE))
    ax.text(x3[0] - 0.048, x3[1] + 0.022, r"$\mathbf{x}_3$", fontsize=10.2, color=INK, ha="right", va="bottom", zorder=11, path_effects=halo_effect(1.8, WHITE))

    ax.text(s_pt[0] - 0.006, s_pt[1] + 0.056, "sil.", fontsize=9.8, color=INK, ha="center", va="bottom", zorder=11, path_effects=halo_effect(1.8, WHITE))
    mid_r = 0.50 * x0 + 0.50 * s_pt
    ax.text(mid_r[0] - 0.002, mid_r[1] + 0.028, r"$R$", fontsize=10.2, color=OUR_BLUE, ha="center", va="bottom", zorder=11, path_effects=halo_effect(1.8, OUR_BLUE_PALE))
    ax.text(x0[0] + 0.012, x0[1] - 0.128, r"$\mathrm{St}(\mathbf{x}_0)$", fontsize=9.8, color=OUR_BLUE, ha="center", va="center", zorder=11, path_effects=halo_effect(1.8, OUR_BLUE_PALE))

    ax.text(0.355, 0.848, r"$\Gamma_N$", fontsize=10.4, color=INK, ha="center", va="center", zorder=10)
    ax.text(0.530, 0.112, r"$\Gamma_R$", fontsize=10.4, color=INK, ha="center", va="center", zorder=10)
    ax.text(1.045, 0.485, r"$\Gamma_D$", fontsize=10.4, color=INK, ha="center", va="center", zorder=10)
    ax.text(0.695, 0.625, r"$\Omega$", fontsize=10.4, color=INK, ha="center", va="center", zorder=10)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = out_dir / "fig2a_wost.pdf"
    fig.savefig(pdf_path, dpi=300, bbox_inches=None)
    if save_png:
        fig.savefig(out_dir / "fig2a_wost.png", dpi=300, bbox_inches=None)
    plt.close(fig)
    return pdf_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Figure 2(a) WoSt schematic.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Output directory for PDF.")
    parser.add_argument("--png", action="store_true", help="Also export a 300 DPI PNG.")
    args = parser.parse_args()
    pdf_path = render(args.out_dir, save_png=args.png)
    print(f"Saved: {pdf_path}")


if __name__ == "__main__":
    main()
