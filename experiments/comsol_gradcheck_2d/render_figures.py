"""Publication renderer for Fig. 6a-b (2D COMSOL Moving-Robin Gradient Check).

Zero PyTorch dependency: renders directly from lightweight locked reference data
in `references/` (or from a fresh `--runs-dir` produced by `eval_gridreuse.py`).

Outputs:
  - `fig6a_adj_errors.{pdf,png}` — COMSOL P4 adjoint GT + 3 inferno error maps
  - `fig6b_robin_curve.{pdf,png}` — 4-curve moving-Robin shape gradient psi(theta) + 16-seed 5-95% bands
  - `fig6_preview.png` — Combined 6.75 in full-width print preview plate
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import shutil
import subprocess

import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import PathPatch, Polygon
from matplotlib.path import Path as MPath
import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt

from drwalk.viz_style import (
    BAD_RED as R_BAD,
    BASE_TEAL as T_BASE,
    DRW_CMAP,
    INK as K,
    OUR_BLUE as B,
    OUR_BLUE_PALE as B_PALE,
    WHITE as W,
    apply_drw_style,
    save_figure,
)

from .problem import PI, REF_DIR, SUITE_DIR, angles, geom, rel, shape
from .spline import evaluate

DEFAULT_SEED = 314167
W_LEFT = 4.02
W_RIGHT = 2.63
HT = 1.24
E_MAX = 0.10


def _trace(c: np.ndarray, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    _, _, _, x, y, tx, ty = geom(t, cavity="3lobe")
    u, dx, dy, _ = evaluate(c, x, y)
    return u, dx * tx + dy * ty


def _axis(fig, x: float, y: float, w: float, h: float, w_tot: float, h_tot: float):
    return fig.add_axes([x / w_tot, y / h_tot, w / w_tot, h / h_tot])


def _txt(fig, x: float, y: float, label: str, w_tot: float, h_tot: float, **kw):
    return fig.text(x / w_tot, y / h_tot, label, ha=kw.pop("ha", "center"), va=kw.pop("va", "center"), **kw)


def _closed(x: np.ndarray) -> np.ndarray:
    return np.r_[x, x[0]]


def _signed_cmap() -> ListedColormap:
    stops = mpl.colormaps["RdBu_r"].resampled(11)(np.linspace(0.0, 1.0, 11))
    stops[5, :3] = 1.0
    rgba = mpl.colors.LinearSegmentedColormap.from_list("signed", stops, N=1025)(np.linspace(0.0, 1.0, 1025))
    return ListedColormap(rgba)


def _domain_patch(ax, lim: float = 1.015) -> PathPatch:
    def _path(x: np.ndarray, y: np.ndarray) -> MPath:
        return MPath(np.column_stack((_closed(x), _closed(y))), closed=True)

    t = angles(4096)
    _, _, _, a, b, *_ = geom(t, cavity="3lobe")
    hole = MPath.make_compound_path(_path(np.cos(t), np.sin(t)), _path(a[::-1], b[::-1]))
    patch = PathPatch(hole, fc="none", ec=K, lw=0.62, zorder=4)
    ax.add_patch(patch)
    ax.set_aspect("equal")
    ax.set_axis_off()
    ax.set(xlim=(-lim, lim), ylim=(-lim, lim))
    return patch


def _tiny_arrow(ax, x: float, y: float, dx: float, dy: float, color: str = K, lw: float = 0.62, head: float = 0.068) -> None:
    p = np.array([x, y])
    d = np.array([dx, dy])
    r = float(np.linalg.norm(d))
    if r < 1e-6:
        return
    v = d / r
    n = np.array([-v[1], v[0]])
    h = min(head, 0.58 * r)
    end = p + d
    halo = [pe.Stroke(linewidth=lw + 0.85, foreground=W), pe.Normal()]
    ax.plot(*np.stack([p, end - v * 0.52 * h]).T, color=color, lw=lw, solid_capstyle="round", zorder=6, path_effects=halo)
    a = end - h * v
    tri = Polygon([end, a + 0.50 * h * n, a - 0.50 * h * n], closed=True, fc=color, ec=W, lw=0.30, zorder=7)
    ax.add_patch(tri)


def _annotate_disk1(ax) -> list:
    extras = [ax.text(0.0, 0.0, r"$\Gamma_R$", ha="center", va="center", fontsize=8.0, color=K, zorder=6)]
    t_dense = angles(2048)
    _, _, _, x_d, y_d, tx_d, ty_d = geom(t_dense, cavity="3lobe")
    for ang_target in (0.06, 2.04, 4.21):
        idx = int(np.argmin(np.abs(((t_dense - ang_target + PI) % (2.0 * PI)) - PI)))
        nx_obj, ny_obj = float(ty_d[idx]), float(-tx_d[idx])
        _tiny_arrow(ax, float(x_d[idx]), float(y_d[idx]), nx_obj * 0.175, ny_obj * 0.175, color=K, lw=0.78, head=0.075)

    ang = float(np.deg2rad(138.0))
    v_obs = np.array([np.cos(ang), np.sin(ang)])
    ax.plot(*np.outer([1.0, 1.11], v_obs).T, color=K, lw=0.62, zorder=5)
    extras.append(
        ax.text(
            1.15 * v_obs[0],
            1.16 * v_obs[1],
            r"$\Gamma_{\mathrm{obs}}$",
            ha="right",
            va="bottom",
            fontsize=7.6,
            color=K,
            zorder=6,
        )
    )
    for lbl, ang_t, rad in (
        (r"$0$", 0.0, 1.21),
        (r"$\pi/2$", 0.5 * PI, 1.20),
        (r"$\pi$", PI, 1.22),
        (r"$3\pi/2$", 1.5 * PI, 1.22),
    ):
        vt = np.array([np.cos(ang_t), np.sin(ang_t)])
        ax.plot(*np.outer([1.0, 1.08], vt).T, color=K, lw=0.62, zorder=5)
        extras.append(ax.text(rad * vt[0], rad * vt[1], lbl, ha="center", va="center", fontsize=7.4, color=K, zorder=6))
    return extras


def _extent_in(fig, renderer, artist):
    patch = artist.get_bbox_patch() if hasattr(artist, "get_bbox_patch") else None
    box = (patch or artist).get_window_extent(renderer)
    if patch is not None:
        box = box.padded(patch.get_linewidth() * fig.dpi / 144.0)
    return box.transformed(fig.dpi_scale_trans.inverted())


def _check_disjoint(w_tot: float, h_tot: float, named_boxes: list, disk_boxes: list = ()) -> None:
    for name, b in named_boxes:
        if not (0.0 <= b.x0 < b.x1 <= w_tot and 0.0 <= b.y0 < b.y1 <= h_tot):
            raise AssertionError(f"{name} outside canvas ({w_tot}x{h_tot}): {[round(v, 3) for v in b.extents]}")
    for i in range(len(named_boxes)):
        for j in range(i + 1, len(named_boxes)):
            ni, bi = named_boxes[i]
            nj, bj = named_boxes[j]
            if bi.overlaps(bj):
                raise AssertionError(f"Overlap between {ni} and {nj}")
    for idx, db in enumerate(disk_boxes, start=2):
        for name, nb in named_boxes:
            if db.overlaps(nb):
                raise AssertionError(f"Overlap between disk{idx} and {name}")


def _check_pdf(pdf_path: Path, expected_w: float, expected_h: float) -> str:
    if not (shutil.which("pdffonts") and shutil.which("pdfinfo")):
        return ""
    fonts = subprocess.check_output(["pdffonts", str(pdf_path)], text=True)
    if "Type 3" in fonts or "Type3" in fonts:
        raise AssertionError(f"Type 3 font in {pdf_path}:\n{fonts}")
    info = subprocess.check_output(["pdfinfo", str(pdf_path)], text=True)
    m = re.search(r"Page size:\s*([.0-9]+) x ([.0-9]+) pts", info)
    assert m is not None, info
    w_in, h_in = float(m.group(1)) / 72.0, float(m.group(2)) / 72.0
    assert abs(w_in - expected_w) < 5e-3 and abs(h_in - expected_h) < 5e-3
    return fonts


def render_fig6a_adj_errors(gt: dict, mat: list[np.ndarray], bm: dict, scores: dict, out_dir: Path) -> tuple[Path, Path]:
    """Render Fig. 6a: COMSOL P4 adjoint GT + 3 inferno absolute error maps."""
    cmap_s = _signed_cmap()
    cmap_e = mpl.colormaps[DRW_CMAP]
    loc = distance_transform_edt(~gt["mask"], return_distances=False, return_indices=True)

    F_gt = mat[0]
    errs = [np.abs(m - F_gt) for m in mat[1:]]
    titles = ["COMSOL GT", "OOD FNO", "Ours w/o prior", "DR.Walk"]
    badges = [
        "P4-FEM GT",
        f"$L_2$ {scores['lambda']:.1%}",
        f"$L_2$ {bm['lambda']['Vanilla WoSt']['rms_rel']:.1%}",
        f"$L_2$ {bm['lambda']['DR.Walk']['rms_rel']:.1%} · {bm['lambda']['mse_ratio']:.1f}× VR",
    ]
    edge_colors = [K, R_BAD, T_BASE, B]
    title_colors = [K, R_BAD, T_BASE, B]
    face_colors = [W, W, W, B_PALE]
    text_colors = [K, K, K, B]

    d = 0.625
    xs = [0.165, 1.385, 2.185, 2.965]
    y0 = 0.315
    pad = 0.140

    apply_drw_style(schematic=False)
    with mpl.rc_context({
        "pdf.fonttype": 42,
        "pdf.compression": 6,
        "axes.unicode_minus": True,
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    }):
        fig = plt.figure(figsize=(W_LEFT, HT), dpi=600)
        axs, heads, tags = [], [], []
        lim1 = 1.0 + pad / (d / 2.0)
        ax1 = _axis(fig, xs[0] - pad, y0 - pad, d + 2 * pad, d + 2 * pad, W_LEFT, HT)
        clip1 = _domain_patch(ax1, lim=lim1)
        img_s = ax1.imshow(
            F_gt[tuple(loc)],
            origin="lower",
            extent=(-1 - 1 / 128, 1 + 1 / 128, -1 - 1 / 128, 1 + 1 / 128),
            interpolation="nearest",
            cmap=cmap_s,
            vmin=-0.62,
            vmax=0.62,
            zorder=1,
        )
        img_s.set_clip_path(clip1)
        extras = _annotate_disk1(ax1)
        axs.append(ax1)

        cb1_ax = _axis(fig, 0.990, y0, 0.044, d, W_LEFT, HT)
        cb1 = fig.colorbar(img_s, cax=cb1_ax, ticks=[-0.6, 0.0, 0.6])
        cb1.outline.set_linewidth(0.60)
        cb1.outline.set_edgecolor(K)
        cb1.ax.tick_params(labelsize=7.5, length=1.8, pad=1.5, width=0.60, colors=K)
        cb1.ax.set_yticklabels(["−0.6", "0", "+0.6"])
        cb1_lbl = _txt(fig, 1.020, y0 + d + 0.095, r"$\lambda$", W_LEFT, HT, fontsize=8.6, weight="bold", color=K)

        for k, err_arr in enumerate(errs, start=1):
            ax = _axis(fig, xs[k], y0, d, d, W_LEFT, HT)
            clip = _domain_patch(ax, lim=1.015)
            img_e = ax.imshow(
                err_arr[tuple(loc)],
                origin="lower",
                extent=(-1 - 1 / 128, 1 + 1 / 128, -1 - 1 / 128, 1 + 1 / 128),
                interpolation="nearest",
                cmap=cmap_e,
                vmin=0.0,
                vmax=E_MAX,
                zorder=1,
            )
            img_e.set_clip_path(clip)
            axs.append(ax)

        cb2_ax = _axis(fig, 3.640, y0, 0.044, d, W_LEFT, HT)
        cb2 = fig.colorbar(img_e, cax=cb2_ax, ticks=[0.0, 0.05, E_MAX])
        cb2.outline.set_linewidth(0.60)
        cb2.outline.set_edgecolor(K)
        cb2.ax.tick_params(labelsize=7.5, length=1.8, pad=1.5, width=0.60, colors=K)
        cb2.ax.set_yticklabels(["0", "0.05", "0.10"])
        cb2_lbl = _txt(fig, 3.745, y0 + d + 0.112, r"$|\hat\lambda{-}\lambda|$", W_LEFT, HT, fontsize=8.0, color=K)

        tag_xs = [xs[0] + d / 2.0, xs[1] + d / 2.0, xs[2] + d / 2.0 - 0.045, xs[3] + d / 2.0 + 0.085]
        for j in range(4):
            cx = xs[j] + d / 2.0
            heads.append(_txt(fig, cx, 1.168, titles[j], W_LEFT, HT, fontsize=8.6, weight="bold", color=title_colors[j]))
            box = dict(
                boxstyle="round,pad=0.15,rounding_size=0.14",
                facecolor=face_colors[j],
                edgecolor=edge_colors[j],
                linewidth=1.20 if j == 3 else 1.00,
            )
            tags.append(
                _txt(
                    fig,
                    tag_xs[j],
                    0.088,
                    badges[j],
                    W_LEFT,
                    HT,
                    weight="bold" if j else "normal",
                    color=text_colors[j],
                    fontsize=7.60 if j else 7.80,
                    bbox=box if j else None,
                )
            )

        fig.canvas.draw()
        r = fig.canvas.get_renderer()
        named = (
            [(f"head_{i}", _extent_in(fig, r, a)) for i, a in enumerate(heads)]
            + [(f"tag_{i}", _extent_in(fig, r, a)) for i, a in enumerate(tags)]
            + [
                ("cb1", cb1_ax.get_tightbbox(r).transformed(fig.dpi_scale_trans.inverted())),
                ("cb2", cb2_ax.get_tightbbox(r).transformed(fig.dpi_scale_trans.inverted())),
                ("cb1_lbl", _extent_in(fig, r, cb1_lbl)),
                ("cb2_lbl", _extent_in(fig, r, cb2_lbl)),
            ]
            + [(f"d1_{i}", _extent_in(fig, r, a)) for i, a in enumerate(extras)]
        )
        disk_boxes = [ax.get_window_extent(r).transformed(fig.dpi_scale_trans.inverted()) for ax in axs[1:]]
        _check_disjoint(W_LEFT, HT, named, disk_boxes)

        pdf, png = save_figure(fig, out_dir / "fig6a_adj_errors", dpi=300)
        plt.close(fig)

    _check_pdf(pdf, W_LEFT, HT)
    return pdf, png


def render_fig6b_robin_curve(
    gt: dict,
    psi: np.ndarray,
    ood: np.ndarray,
    bm: dict,
    out_dir: Path,
    *,
    psi_all: np.ndarray | None = None,
) -> tuple[Path, Path]:
    """Render Fig. 6b: Moving-Robin shape gradient psi(theta) with 16-seed 5th-95th envelopes."""
    theta = angles(128)
    t = gt["t"]
    th_c = np.r_[theta, 2.0 * PI]

    apply_drw_style(schematic=False)
    with mpl.rc_context({
        "pdf.fonttype": 42,
        "pdf.compression": 6,
        "axes.unicode_minus": True,
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    }):
        fig = plt.figure(figsize=(W_RIGHT, HT), dpi=600)
        ax = _axis(fig, 0.35, 0.185, 2.20, 0.735, W_RIGHT, HT)
        ax.axhline(0.0, color=K, ls=(0, (2.0, 2.5)), lw=0.50, zorder=0)

        def _line(t_arr: np.ndarray, p: np.ndarray, **kw):
            return ax.plot(np.r_[t_arr, 2.0 * PI], _closed(p), **kw)[0]

        y_lo_data = [float(np.min(psi)), float(np.min(gt["psi"])), float(np.min(ood))]
        y_hi_data = [float(np.max(psi)), float(np.max(gt["psi"])), float(np.max(ood))]
        if psi_all is not None and len(psi_all) > 1:
            van_lo, van_hi = np.percentile(psi_all[:, 0, :], [5, 95], axis=0)
            drw_lo, drw_hi = np.percentile(psi_all[:, 1, :], [5, 95], axis=0)
            ax.fill_between(th_c, _closed(van_lo), _closed(van_hi), color=T_BASE, alpha=0.40, lw=0.0, zorder=1.5)
            ax.fill_between(th_c, _closed(drw_lo), _closed(drw_hi), color=B, alpha=0.22, lw=0.0, zorder=2.0)
            y_lo_data.extend([float(np.min(van_lo)), float(np.min(drw_lo))])
            y_hi_data.extend([float(np.max(van_hi)), float(np.max(drw_hi))])

        lw_slim = 0.85
        prior_l = _line(
            t,
            ood,
            color=R_BAD,
            ls=(0, (3.0, 1.6)),
            lw=lw_slim,
            zorder=2.5,
            path_effects=[pe.Stroke(linewidth=1.35, foreground=W), pe.Normal()],
        )
        ref_l = _line(t, gt["psi"], color=K, lw=lw_slim, zorder=3.0)
        van_l = _line(theta, psi[0], color=T_BASE, lw=lw_slim, alpha=0.95, zorder=3.8)
        ours_l = _line(theta, psi[1], color=B, lw=lw_slim, ls="-", zorder=4.2)

        ax.set_xlim(0.0, 2.0 * PI)
        ax.set_ylim(min(y_lo_data) - 0.04, max(y_hi_data) + 0.04)
        ax.set_yticks([-0.5, 0.0, 0.5, 1.0], ["−0.5", "0", "0.5", "1"])
        ax.set_xticks(np.arange(5) * PI / 2.0, [r"$0$", r"$\pi/2$", r"$\pi$", r"$3\pi/2$", r"$2\pi$"])
        ax.tick_params(length=2.4, pad=2.0, labelsize=8.0, width=0.68, colors=K)
        for side in ("left", "bottom"):
            ax.spines[side].set_linewidth(0.72)
            ax.spines[side].set_color(K)

        def _legend_row(lines: list, labels: list[str], y_in: float):
            return fig.legend(
                lines,
                labels,
                loc="center",
                bbox_to_anchor=(1.32 / W_RIGHT, y_in / HT),
                fontsize=8.2,
                ncol=len(lines),
                borderaxespad=0,
                borderpad=0,
                handlelength=1.20,
                handletextpad=0.30,
                columnspacing=0.58,
                frameon=False,
            )

        err = bm["psi"]
        l1 = _legend_row(
            [ref_l, ours_l],
            ["COMSOL GT", f"DR.Walk ({err['DR.Walk']['rms_rel']:.1%} · {err['mse_ratio']:.1f}× VR)"],
            1.168,
        )
        l2 = _legend_row(
            [van_l, prior_l],
            [
                f"Ours w/o prior ({err['Vanilla WoSt']['rms_rel']:.1%})",
                f"OOD FNO ({rel(ood, gt['psi'], geom(t, cavity='3lobe')[1]):.1%})",
            ],
            1.025,
        )

        fig.canvas.draw()
        r = fig.canvas.get_renderer()
        named = [
            ("leg1", _extent_in(fig, r, l1)),
            ("leg2", _extent_in(fig, r, l2)),
            ("prof", ax.get_tightbbox(r).transformed(fig.dpi_scale_trans.inverted())),
        ]
        _check_disjoint(W_RIGHT, HT, named)

        pdf, png = save_figure(fig, out_dir / "fig6b_robin_curve", dpi=300)
        plt.close(fig)

    _check_pdf(pdf, W_RIGHT, HT)
    return pdf, png


def render_preview_plate(p1_png: Path, p2_png: Path, out_dir: Path) -> Path:
    """Assemble full-width 6.75 in print preview combining Fig. 6a and Fig. 6b."""
    w_tot = 6.75
    h_tot = HT + 0.28
    im_a = np.asarray(Image.open(p1_png))
    im_b = np.asarray(Image.open(p2_png))
    apply_drw_style(schematic=False)
    fig = plt.figure(figsize=(w_tot, h_tot), dpi=300, facecolor=W)
    ax_a = _axis(fig, 0.00, 0.26, W_LEFT, HT, w_tot, h_tot)
    ax_a.imshow(im_a, interpolation="lanczos")
    ax_a.set_axis_off()
    ax_b = _axis(fig, W_LEFT + 0.10, 0.26, W_RIGHT, HT, w_tot, h_tot)
    ax_b.imshow(im_b, interpolation="lanczos")
    ax_b.set_axis_off()
    _txt(fig, W_LEFT / 2.0, 0.11, r"(a) Adjoint GT $\lambda$ and error $|\hat{\lambda} - \lambda|$", w_tot, h_tot, fontsize=7.2, color=K)
    _txt(fig, W_LEFT + 0.10 + W_RIGHT / 2.0, 0.11, r"(b) Moving-Robin shape gradient $\psi(\theta)$", w_tot, h_tot, fontsize=7.2, color=K)
    out = out_dir / "fig6_preview.png"
    tmp = out.with_suffix(".png.tmp")
    fig.savefig(tmp, format="png", dpi=300, facecolor=W, edgecolor=W)
    tmp.replace(out)
    plt.close(fig)
    return out


def render_all(
    out_dir: str | Path,
    *,
    runs_dir: str | Path | None = None,
    seed: int | None = None,
) -> dict[str, Path]:
    """Render Fig. 6a, Fig. 6b, and combined preview plate from locked references or fresh runs."""
    out = Path(out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)

    gt = dict(np.load(REF_DIR / "gt.npz"))
    scores = json.loads((REF_DIR / "ood.json").read_text(encoding="utf-8"))
    c = np.load(REF_DIR / "zero.npz")["c"]

    if runs_dir is not None:
        rdir = Path(runs_dir)
        bm_files = sorted(rdir.glob("benchmark_*.json"))
        if not bm_files:
            raise FileNotFoundError(f"No benchmark_*.json found in {rdir}")
        bm = json.loads(bm_files[0].read_text(encoding="utf-8"))
        rep_files = sorted(rdir.glob("repeat_*.npz"))
        chosen = rdir / f"repeat_{seed}.npz" if seed is not None else rep_files[0]
        sol = np.load(chosen)
        psi_all = np.stack([np.load(f)["psi"] for f in rep_files])
    else:
        bm = json.loads((REF_DIR / "benchmark_gridreuse.json").read_text(encoding="utf-8"))
        sol = np.load(REF_DIR / "fig6_rep_314167.npz")
        psi_all = sol["psi_all"]

    t = gt["t"]
    (u, us), (lam, ls) = (_trace(cc, t) for cc in c)
    ood = shape(t, u, lam, us, ls, cavity="3lobe")[0]

    F = gt["L"]
    mask = gt["mask"]
    sur = evaluate(c[1], gt["X"], gt["Y"])[0]
    mat = [F, sur]
    for vals in sol["field"]:
        a = np.full_like(F, np.nan)
        a[mask] = vals
        mat.append(a)

    p1_pdf, p1_png = render_fig6a_adj_errors(gt, mat, bm, scores, out)
    p2_pdf, p2_png = render_fig6b_robin_curve(gt, sol["psi"], ood, bm, out, psi_all=psi_all)
    prev = render_preview_plate(p1_png, p2_png, out)
    return dict(
        fig6a_pdf=p1_pdf,
        fig6a_png=p1_png,
        fig6b_pdf=p2_pdf,
        fig6b_png=p2_png,
        preview_png=prev,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=Path, default=SUITE_DIR / "outputs" / "figures")
    ap.add_argument("--runs-dir", type=Path, default=None, help="Optional fresh run directory from eval_gridreuse.py")
    ap.add_argument("--seed", type=int, default=None, help="Optional repeat seed override when using --runs-dir")
    args = ap.parse_args()
    paths = render_all(args.out_dir, runs_dir=args.runs_dir, seed=args.seed)
    print("Generated Fig. 6a-b:")
    for k, p in paths.items():
        print(f"  {k:12s}: {p}")


__all__ = ["render_all", "render_fig6a_adj_errors", "render_fig6b_robin_curve", "render_preview_plate"]

if __name__ == "__main__":
    main()
