#!/usr/bin/env python3
"""Publication Figure Renderer for Phase 1 (Fig. 1 Teaser, Fig. 8a-c, Fig. 10).

Renders:
  - ``fig1`` : 5-column trajectory teaser (0 s, early, mid, final, target) with 4x4-supersampled
               perspective 3D outer-box thermal prisms + Mitsuba 3 studio tiles (or clean
               matplotlib 3D shaded fallback when Mitsuba is unavailable).
  - ``fig8`` : Fig. 8b prior-quality spectrum plot.
  - ``fig8c``: Fig. 8c 3D Mode-B parameter-dimension scaling (p in {126, 486, 1926, 7686})
               with orthographic slate-cobalt icosphere thumbnails.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from itertools import combinations, product
import json
import math
from math import isqrt
from pathlib import Path
import time

import matplotlib
matplotlib.use("Agg")
from matplotlib import colormaps, rc_context
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.collections import PolyCollection
from matplotlib.colors import Normalize
from matplotlib.figure import Figure
from matplotlib.image import imread, imsave
from matplotlib.patches import Circle
from matplotlib.ticker import NullFormatter
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np

from drwalk.metal import ICMLProblem, build_scene_lbvhs, cross_fit_cv
from drwalk.viz_style import (
    ACCENT_OCHRE,
    BAD_RED,
    BASE_TEAL,
    INK,
    OUR_BLUE,
    OUR_BLUE_360,
    PHYSICS_HEX,
    WHITE,
    apply_drw_style,
    halo_effect,
    save_figure,
    style_axis,
)

from . import EXPERIMENT_DIR
from .adjoint import eval_box_faces_cv_chunked
from .models import CoarseFVMOperator
from .p_scaling import DATA_DIR as PSCALING_DATA_DIR
from .scene import (
    FACE_SUFFIXES,
    FourPhysicsScene,
    LETTER_NAMES,
    load_gt_meshes,
    load_obj,
    load_reference_observations,
    split_box_faces,
)

WIRE_NEAR_GRAY = "#94A3B8"
WIRE_FAR_GRAY = "#CBD5E1"
WIRE_RADIUS_THIN = 0.0024
FIELD_VMIN = 0.0
FIELD_VMAX = 1.05

LEGEND_ITEMS: list[tuple[str, str, str]] = [
    ("source", PHYSICS_HEX["source"], "Volumetric Source"),
    ("robin", PHYSICS_HEX["robin"], "Robin Boundary"),
    ("dirichlet", PHYSICS_HEX["dirichlet"], "Dirichlet Boundary"),
    ("neumann", PHYSICS_HEX["neumann"], "Neumann Boundary"),
]


@dataclass(frozen=True)
class CameraSpec:
    name: str
    origin: tuple[float, float, float]
    target: tuple[float, float, float]
    up: tuple[float, float, float]
    fov_x: float
    width: int
    height: int


CAM_HERO_SCULPT = CameraSpec(
    name="teaser_hero_sculpt",
    origin=(0.94, -3.56, 0.80),
    target=(0.012, 0.0, -0.007),
    up=(0.0, 0.0, 1.0),
    fov_x=23.2,
    width=1000,
    height=440,
)

CAM_HERO_BOX = CameraSpec(
    name="teaser_hero_box",
    origin=(1.48, -3.20, 1.16),
    target=(0.024, 0.0, -0.014),
    up=(0.0, 0.0, 1.0),
    fov_x=25.0,
    width=1012,
    height=460,
)

CAM_LEGEND_SPHERE = CameraSpec(
    name="teaser_legend_sphere",
    origin=(0.24, -1.00, 0.22),
    target=(0.0, 0.0, 0.0),
    up=(0.0, 0.0, 1.0),
    fov_x=22.0,
    width=256,
    height=256,
)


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


def _camera_basis(cam: CameraSpec) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    origin = np.asarray(cam.origin, dtype=np.float64)
    target = np.asarray(cam.target, dtype=np.float64)
    up_hint = np.asarray(cam.up, dtype=np.float64)
    fwd = target - origin
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, up_hint)
    right /= np.linalg.norm(right)
    true_up = np.cross(right, fwd)
    return origin, fwd, right, true_up


def _project_world_to_pixel(points_xyz: np.ndarray, cam: CameraSpec) -> np.ndarray:
    pts = np.atleast_2d(np.asarray(points_xyz, dtype=np.float64))
    origin, fwd, right, true_up = _camera_basis(cam)
    f = 1.0 / math.tan(math.radians(cam.fov_x) / 2.0)
    aspect = float(cam.width) / float(cam.height)
    d = pts - origin[None, :]
    z = d @ fwd
    ndc_x = (d @ right) * f / z
    ndc_y = (d @ true_up) * (f * aspect) / z
    col = (ndc_x + 1.0) * 0.5 * cam.width
    row = (1.0 - ndc_y) * 0.5 * cam.height
    return np.column_stack([col, row])


def _bilinear_sample_2d(grid: np.ndarray, u_n: np.ndarray, v_n: np.ndarray) -> np.ndarray:
    ru, rv = grid.shape
    fu = np.clip(u_n * ru - 0.5, 0.0, ru - 1.0 - 1e-9)
    fv = np.clip(v_n * rv - 0.5, 0.0, rv - 1.0 - 1e-9)
    i0 = np.floor(fu).astype(np.int32)
    j0 = np.floor(fv).astype(np.int32)
    i1 = np.minimum(i0 + 1, ru - 1)
    j1 = np.minimum(j0 + 1, rv - 1)
    wu, wv = fu - i0, fv - j0
    return (
        (1.0 - wu) * (1.0 - wv) * grid[i0, j0]
        + wu * (1.0 - wv) * grid[i1, j0]
        + (1.0 - wu) * wv * grid[i0, j1]
        + wu * wv * grid[i1, j1]
    )


def render_obs_box_tile(
    faces_dict: dict[str, np.ndarray],
    scene: FourPhysicsScene,
    cam: CameraSpec = CAM_HERO_BOX,
    *,
    vmin: float = FIELD_VMIN,
    vmax: float = FIELD_VMAX,
    cmap_name: str = "inferno",
    ss: int = 4,
) -> np.ndarray:
    """Render a 4x4-supersampled perspective 3D outer-box thermal prism directly in NumPy."""
    arrays = [np.asarray(faces_dict[k], dtype=np.float64) for k in FACE_SUFFIXES]
    origin, fwd, right, true_up = _camera_basis(cam)
    f = 1.0 / math.tan(math.radians(cam.fov_x) / 2.0)
    aspect = float(cam.width) / float(cam.height)
    lo = np.asarray(scene.box_lo, dtype=np.float64)
    hi = np.asarray(scene.box_hi, dtype=np.float64)
    ext = hi - lo

    vis_faces: list[tuple[int, int, float, int, int]] = []
    for axis in range(3):
        t0_ax = 1 if axis == 0 else 0
        t1_ax = 1 if axis == 2 else 2
        if origin[axis] > hi[axis]:
            vis_faces.append((2 * axis + 1, axis, hi[axis], t0_ax, t1_ax))
        elif origin[axis] < lo[axis]:
            vis_faces.append((2 * axis, axis, lo[axis], t0_ax, t1_ax))

    cmap = colormaps[cmap_name]
    w, h_px = cam.width, cam.height
    out_srgb = np.ones((h_px, w, 3), dtype=np.float64)
    sub_offs = (np.arange(ss, dtype=np.float64) + 0.5) / float(ss)
    cols_sub = (np.arange(w, dtype=np.float64)[:, None] + sub_offs[None, :]).reshape(-1)
    ndc_x_1d = (2.0 * cols_sub / float(w) - 1.0) / f

    for r0 in range(0, h_px, 48):
        r1 = min(h_px, r0 + 48)
        nr = r1 - r0
        rows_sub = (np.arange(r0, r1, dtype=np.float64)[:, None] + sub_offs[None, :]).reshape(-1)
        ndc_y_1d = (1.0 - 2.0 * rows_sub / float(h_px)) / (f * aspect)
        dx = fwd[0] + ndc_x_1d[None, :] * right[0] + ndc_y_1d[:, None] * true_up[0]
        dy = fwd[1] + ndc_x_1d[None, :] * right[1] + ndc_y_1d[:, None] * true_up[1]
        dz = fwd[2] + ndc_x_1d[None, :] * right[2] + ndc_y_1d[:, None] * true_up[2]
        d_comps = (dx, dy, dz)

        best_t = np.full(dx.shape, np.inf, dtype=np.float64)
        hit_val = np.zeros(dx.shape, dtype=np.float64)
        hit_mask = np.zeros(dx.shape, dtype=bool)
        for face_id, axis, coord, t0_ax, t1_ax in vis_faces:
            denom = d_comps[axis]
            valid_d = np.abs(denom) > 1e-12
            t = np.where(valid_d, (coord - origin[axis]) / np.where(valid_d, denom, 1.0), np.inf)
            p0 = origin[t0_ax] + t * d_comps[t0_ax]
            p1 = origin[t1_ax] + t * d_comps[t1_ax]
            in_face = (
                valid_d & (t > 0.0) & (t < best_t)
                & (p0 >= lo[t0_ax]) & (p0 <= hi[t0_ax])
                & (p1 >= lo[t1_ax]) & (p1 <= hi[t1_ax])
            )
            if np.any(in_face):
                u_n = (p0[in_face] - lo[t0_ax]) / ext[t0_ax]
                v_n = (p1[in_face] - lo[t1_ax]) / ext[t1_ax]
                hit_val[in_face] = _bilinear_sample_2d(arrays[face_id], u_n, v_n)
                best_t[in_face] = t[in_face]
                hit_mask[in_face] = True

        lin_rgb = np.ones((nr * ss, w * ss, 3), dtype=np.float64)
        if np.any(hit_mask):
            normed = np.clip((hit_val[hit_mask] - vmin) / (vmax - vmin), 0.0, 1.0)
            lin_rgb[hit_mask] = _to_linear(cmap(normed)[..., :3])
        out_srgb[r0:r1] = _to_srgb(np.clip(lin_rgb.reshape(nr, ss, w, ss, 3).mean(axis=(1, 3)), 0.0, 1.0))
    return out_srgb.astype(np.float32)


def _overlay_obs_box_edges(ax, scene: FourPhysicsScene, cam: CameraSpec = CAM_HERO_BOX) -> None:
    x0, y0, z0 = scene.box_lo
    x1, y1, z1 = scene.box_hi

    def _px(pt: tuple[float, float, float]) -> tuple[float, float]:
        uv = _project_world_to_pixel(np.array([pt], dtype=np.float64), cam)[0]
        return float(uv[0]), float(uv[1])

    silhouette = [
        ((x0, y0, z0), (x1, y0, z0)), ((x1, y0, z0), (x1, y1, z0)),
        ((x1, y1, z0), (x1, y1, z1)), ((x1, y1, z1), (x0, y1, z1)),
        ((x0, y1, z1), (x0, y0, z1)), ((x0, y0, z1), (x0, y0, z0)),
    ]
    for a, b in silhouette:
        pa, pb = _px(a), _px(b)
        ax.plot([pa[0], pb[0]], [pa[1], pb[1]], color="#334155", lw=0.45, solid_capstyle="round", zorder=5)
    for a, b in [((x1, y0, z1), (x1, y0, z0)), ((x1, y0, z1), (x0, y0, z1)), ((x1, y0, z1), (x1, y1, z1))]:
        pa, pb = _px(a), _px(b)
        ax.plot([pa[0], pb[0]], [pa[1], pb[1]], color="#0F172A", lw=0.55, alpha=0.38, zorder=5)
        ax.plot([pa[0], pb[0]], [pa[1], pb[1]], color="#F8FAFC", lw=0.32, alpha=0.80, zorder=6)


def _try_import_mitsuba():
    try:
        import mitsuba as mi
        mi.set_variant("scalar_rgb")
        return mi
    except Exception:
        return None


def _render_meshes_tile(
    scene: FourPhysicsScene,
    mesh_paths: dict[str, Path],
    cache_path: Path,
    *,
    spp: int = 49,
) -> np.ndarray:
    """Render 4-letter 3D studio tile using Mitsuba 3 if available, else matplotlib 3D shaded fallback."""
    if cache_path.exists():
        return imread(cache_path)[..., :3]
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    letter_hex = {L: PHYSICS_HEX[scene.physics_of(L)] for L in LETTER_NAMES}
    mi = _try_import_mitsuba()

    if mi is not None:
        cam = CAM_HERO_SCULPT
        _rgb = lambda v: {"type": "rgb", "value": [float(c) for c in v]}
        t = mi.ScalarAffineTransform4f()
        sensor = {
            "type": "perspective",
            "to_world": t.look_at(origin=cam.origin, target=cam.target, up=cam.up),
            "fov": cam.fov_x,
            "fov_axis": "x",
            "sampler": {"type": "stratified" if isqrt(spp) ** 2 == spp else "independent", "sample_count": spp},
            "film": {"type": "hdrfilm", "width": cam.width, "height": cam.height, "pixel_format": "rgba",
                     "rfilter": {"type": "gaussian", "stddev": 0.50}},
        }
        _, fwd, right, true_up = _camera_basis(cam)
        tgt = np.asarray(cam.target, dtype=np.float64)
        pos = lambda r, u, b: tuple(float(c) for c in (tgt + r * right + u * true_up - b * fwd))
        lights = {
            "ambient": {"type": "constant", "radiance": _rgb((0.25, 0.25, 0.27))},
            "key": {"type": "rectangle", "to_world": t.look_at(origin=pos(-2.2, 2.7, 3.0), target=cam.target, up=cam.up) @ t.scale((1.25, 1.0, 1.0)),
                    "emitter": {"type": "area", "radiance": _rgb((14.5, 13.6, 12.2))}},
            "fill": {"type": "rectangle", "to_world": t.look_at(origin=pos(3.0, 0.9, 2.5), target=cam.target, up=cam.up) @ t.scale((1.4, 1.05, 1.0)),
                     "emitter": {"type": "area", "radiance": _rgb((3.4, 3.9, 4.5))}},
            "rim": {"type": "rectangle", "to_world": t.look_at(origin=pos(-0.5, 2.4, -2.5), target=cam.target, up=cam.up) @ t.scale((1.4, 0.8, 1.0)),
                    "emitter": {"type": "area", "radiance": _rgb((11.5, 10.8, 9.8))}},
        }
        sdict: dict = {"type": "scene", "integrator": {"type": "path", "max_depth": 5, "hide_emitters": True}, "sensor": sensor, **lights}
        for L in LETTER_NAMES:
            sdict[f"letter_{L}"] = {
                "type": "obj",
                "filename": str(mesh_paths[L].resolve()),
                "face_normals": False,
                "bsdf": {"type": "twosided", "material": {
                    "type": "roughplastic", "distribution": "ggx", "alpha": 0.37,
                    "int_ior": 1.46, "ext_ior": 1.0, "nonlinear": True,
                    "diffuse_reflectance": _rgb(_hex_to_linear(letter_hex[L])),
                }},
            }
        rgba = np.asarray(mi.render(mi.load_dict(sdict), seed=42), dtype=np.float32).copy()
        alpha = np.clip(rgba[..., 3:4], 0.0, 1.0)
        straight = np.divide(rgba[..., :3], alpha, out=np.zeros_like(rgba[..., :3]), where=alpha > 1e-7)
        lin = np.maximum(straight, 0.0) * (2.0 ** 0.62)
        luma = lin @ np.array([0.2126, 0.7152, 0.0722], dtype=lin.dtype)
        mapped = np.minimum(luma, 0.82) + 0.18 * np.maximum(luma - 0.82, 0.0) / (np.maximum(luma - 0.82, 0.0) + 0.18)
        lin = np.clip(lin * (mapped / np.maximum(luma, 1e-12))[..., None], 0.0, 1.0)
        rgb = _to_srgb(np.clip(lin * alpha + (1.0 - alpha), 0.0, 1.0)).astype(np.float32)
        imsave(cache_path, rgb)
        return rgb

    # Lightweight matplotlib 3D shaded fallback (when Mitsuba is not installed)
    fig = Figure(figsize=(5.0, 2.2), dpi=200, facecolor=WHITE)
    canvas = FigureCanvasAgg(fig)
    ax = fig.add_subplot(111, projection="3d")
    ax.set_facecolor(WHITE)
    light_dir = np.array([-0.4, -0.7, 0.6], dtype=np.float64)
    light_dir /= np.linalg.norm(light_dir)
    for L in LETTER_NAMES:
        v, f = load_obj(mesh_paths[L])
        tris = v[f]
        n = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
        shade = np.clip(0.35 + 0.65 * np.maximum(n @ light_dir, 0.0), 0.25, 1.0)
        base_rgb = np.array(matplotlib.colors.to_rgb(letter_hex[L]))
        colors = np.clip(base_rgb[None, :] * shade[:, None], 0.0, 1.0)
        poly = Poly3DCollection(tris, facecolors=colors, edgecolors="none", linewidths=0.0)
        ax.add_collection3d(poly)
    x0, y0, z0 = scene.box_lo
    x1, y1, z1 = scene.box_hi
    corners = list(product((x0, x1), (y0, y1), (z0, z1)))
    for a, b in combinations(corners, 2):
        if sum(abs(u - w) > 1e-6 for u, w in zip(a, b)) == 1:
            ax.plot([a[0], b[0]], [a[1], b[1]], [a[2], b[2]], color=WIRE_NEAR_GRAY, lw=0.6)
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.set_zlim(z0, z1)
    ax.set_box_aspect((x1 - x0, y1 - y0, z1 - z0))
    ax.view_init(elev=14, azim=-75)
    ax.set_axis_off()
    fig.subplots_adjust(0, 0, 1, 1)
    canvas.draw()
    buf = np.asarray(canvas.buffer_rgba(), dtype=np.float32)[..., :3] / 255.0
    imsave(cache_path, buf)
    return buf


def _eval_box_faces_for_meshes(
    scene: FourPhysicsScene,
    meshes: dict[str, tuple[np.ndarray, np.ndarray]],
    *,
    walks: int = 256,
    seed: int = 42,
    backend: str = "metal",
) -> dict[str, np.ndarray]:
    prob = ICMLProblem.from_scene(scene)
    solid_lv, src_lv, lvs = build_scene_lbvhs(scene, meshes)
    op = CoarseFVMOperator(scene, meshes=lvs, grid_shape=(108, 18, 36), solver="cg", backend=backend)
    sp_u, _, _, _ = op.solve_primal(rtol=1e-7)
    tel = eval_box_faces_cv_chunked(
        prob, walks, solid_mesh=solid_lv, src_mesh=src_lv, spline=sp_u,
        seed=seed, stream=5, slot_src_mult=3, slot_x_range=scene.source_slot_x_range,
        chunk_size=min(256, walks), backend=backend,
    )
    u_cv = cross_fit_cv(tel, beta_max=1.25)["estimate"].astype(np.float64)
    return {sfx: np.asarray(f_arr, dtype=np.float64) for sfx, f_arr in zip(FACE_SUFFIXES, split_box_faces(u_cv, scene))}


def render_fig1(
    run_dir: Path,
    out_dir: Path,
    *,
    spp: int = 49,
    walks: int = 256,
    backend: str = "metal",
) -> tuple[Path, Path]:
    """Render Fig. 1 (5-column sculpting progression -> Target) from a DR.Walk run directory."""
    scene = FourPhysicsScene()
    cache_dir = out_dir / "_render_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    # Pick available milestones cleanly (canonical 000, 006, 030, 100 or fallback to available tags).
    preferred = ["000", "006", "030", "100"]
    tags = [t for t in preferred if all((run_dir / f"pct{t}_{L}.obj").is_file() for L in LETTER_NAMES)]
    if not tags:
        raise FileNotFoundError(f"No pct*_{{I,C,M,L}}.obj checkpoints found in {run_dir}")

    ref = load_reference_observations()
    gt_faces = {sfx: np.asarray(f_arr, dtype=np.float64) for sfx, f_arr in zip(FACE_SUFFIXES, split_box_faces(ref["u_ref"], scene))}

    columns = []
    for idx, tag in enumerate(tags):
        meta_path = run_dir / f"pct{tag}_meta.json"
        if meta_path.is_file():
            elapsed_s = int(round(float(json.loads(meta_path.read_text())["elapsed_s"])))
            label = f"{elapsed_s} s"
        else:
            label = f"{int(tag)}%"
        mpaths = {L: run_dir / f"pct{tag}_{L}.obj" for L in LETTER_NAMES}
        meshes = {L: load_obj(p) for L, p in mpaths.items()}
        sculpt_img = _render_meshes_tile(scene, mpaths, cache_dir / f"sculpt_pct{tag}_s{spp}.png", spp=spp)
        faces_d = _eval_box_faces_for_meshes(scene, meshes, walks=walks, seed=890_000 + idx, backend=backend)
        box_img = render_obs_box_tile(faces_d, scene, CAM_HERO_BOX, ss=4)
        columns.append({"label": label, "sculpt": sculpt_img, "box": box_img})

    gt_paths = {L: scene.gt_mesh_path(L) for L in LETTER_NAMES}
    columns.append({
        "label": "Target",
        "sculpt": _render_meshes_tile(scene, gt_paths, cache_dir / f"sculpt_gt_s{spp}.png", spp=spp),
        "box": render_obs_box_tile(gt_faces, scene, CAM_HERO_BOX, ss=4),
    })

    n_cols = len(columns)
    w_in = 6.55
    h_in = 1.65
    apply_drw_style()
    fig = Figure(figsize=(w_in, h_in), dpi=300, facecolor=WHITE)
    FigureCanvasAgg(fig)

    ax_txt = fig.add_axes([0.0, 0.0, 1.0, 1.0], zorder=10)
    ax_txt.set_xlim(0.0, w_in)
    ax_txt.set_ylim(0.0, h_in)
    ax_txt.axis("off")

    # Top legend strip
    x_cur = 0.72
    for _phys, hex_c, lbl in LEGEND_ITEMS:
        ax_txt.scatter([x_cur], [h_in - 0.11], s=42, color=hex_c, edgecolors=INK, linewidths=0.4, zorder=12)
        ax_txt.text(x_cur + 0.11, h_in - 0.11, lbl, ha="left", va="center", fontsize=8.0, color=INK)
        x_cur += 1.32

    x_left, gap_x, cb_w = 0.22, 0.04, 0.07
    col_w = (w_in - x_left - (n_cols - 1) * gap_x - cb_w - 0.24) / float(n_cols)
    r2_y0, r2_h = 0.18, 0.56
    r1_y0, r1_h = r2_y0 + r2_h + 0.05, 0.56

    ax_txt.text(0.09, r1_y0 + 0.5 * r1_h, "Geometry", ha="center", va="center", rotation=90, fontsize=7.8, fontweight="bold")
    ax_txt.text(0.09, r2_y0 + 0.5 * r2_h, "Observation", ha="center", va="center", rotation=90, fontsize=7.8, fontweight="bold")

    for i, col in enumerate(columns):
        cx0 = x_left + i * (col_w + gap_x)
        ax1 = fig.add_axes([cx0 / w_in, r1_y0 / h_in, col_w / w_in, r1_h / h_in])
        ax1.imshow(col["sculpt"])
        ax1.axis("off")
        ax2 = fig.add_axes([cx0 / w_in, r2_y0 / h_in, col_w / w_in, r2_h / h_in])
        ax2.imshow(col["box"])
        _overlay_obs_box_edges(ax2, scene, CAM_HERO_BOX)
        ax2.axis("off")
        ax_txt.text(cx0 + 0.5 * col_w, 0.08, col["label"], ha="center", va="center", fontsize=8.5, fontweight="bold")

    cb_x0 = x_left + n_cols * col_w + (n_cols - 1) * gap_x + 0.05
    ax_cb = fig.add_axes([cb_x0 / w_in, (r2_y0 + 0.04) / h_in, cb_w / w_in, (r2_h - 0.08) / h_in])
    sm = matplotlib.cm.ScalarMappable(norm=Normalize(vmin=FIELD_VMIN, vmax=FIELD_VMAX), cmap="inferno")
    cbar = fig.colorbar(sm, cax=ax_cb, orientation="vertical")
    cbar.set_ticks([0.0, 1.0])
    cbar.ax.set_yticklabels(["0", "1"])
    cbar.ax.tick_params(labelsize=8.0, length=2.2, width=0.6)

    return save_figure(fig, out_dir / "fig1_teaser", dpi=300)


def render_fig8_spectrum(eval_json: Path, out_dir: Path) -> tuple[Path, Path]:
    """Render Fig. 8b prior-quality spectrum from blind evaluation JSON."""
    data = json.loads(eval_json.read_text(encoding="utf-8"))["models"]
    order = ["pure_fno", "pure_resunet", "no_prior", "drwalk_fno", "drwalk_resunet", "drwalk_fvm"]
    present = [k for k in order if k in data]
    if not present:
        present = list(data.keys())

    labels = {
        "pure_fno": "Pure FNO",
        "pure_resunet": "Pure ResUNet",
        "no_prior": "Ours w/o prior",
        "drwalk_fno": "DR.Walk + FNO",
        "drwalk_resunet": "DR.Walk + ResUNet",
        "drwalk_fvm": "DR.Walk + FVM",
    }
    colors = {
        "pure_fno": BAD_RED,
        "pure_resunet": BAD_RED,
        "no_prior": BASE_TEAL,
        "drwalk_fno": OUR_BLUE,
        "drwalk_resunet": OUR_BLUE_360,
        "drwalk_fvm": OUR_BLUE,
    }

    apply_drw_style()
    fig = Figure(figsize=(5.4, 2.7), dpi=300, facecolor=WHITE)
    FigureCanvasAgg(fig)
    ax = fig.add_subplot(111)
    xs = np.arange(len(present))
    mses = [max(float(data[k]["true_mse_unbiased"]), 1e-8) for k in present]
    ious = [float(data[k]["iou"]["mean"]) for k in present]

    bars = ax.bar(xs, mses, color=[colors.get(k, OUR_BLUE) for k in present], width=0.58, zorder=3)
    ax.set_yscale("log")
    ax.set_xticks(xs)
    ax.set_xticklabels([labels.get(k, k) for k in present], fontsize=8.0, rotation=15, ha="right")
    ax.set_ylabel("Blind Thermal MSE (log)", fontsize=8.5)
    style_axis(ax, grid_axis="y")
    for b, m, iou in zip(bars, mses, ious):
        ax.text(
            b.get_x() + 0.5 * b.get_width(),
            m * 1.18,
            f"IoU {iou:.3f}",
            ha="center",
            va="bottom",
            fontsize=7.0,
            color=INK,
        )
    fig.tight_layout()
    return save_figure(fig, out_dir / "fig8b_prior_spectrum", dpi=300)


def _rotation_matrix_3d(yaw_deg: float, pitch_deg: float, roll_deg: float) -> np.ndarray:
    cy, sy = np.cos(np.deg2rad(yaw_deg)), np.sin(np.deg2rad(yaw_deg))
    cp, sp = np.cos(np.deg2rad(pitch_deg)), np.sin(np.deg2rad(pitch_deg))
    cr, sr = np.cos(np.deg2rad(roll_deg)), np.sin(np.deg2rad(roll_deg))
    ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]])
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cp, -sp], [0.0, sp, cp]])
    rz = np.array([[cr, -sr, 0.0], [sr, cr, 0.0], [0.0, 0.0, 1.0]])
    return rz @ rx @ ry


def _draw_icosphere_thumbnail_cobalt(
    fig: Figure,
    rect: list[float],
    vertices: np.ndarray,
    faces: np.ndarray,
    edge_lw: float,
    bright_boost: float = 0.0,
) -> None:
    """Orthographic 2D triangle-projected 3D mesh in slate-cobalt matching DR.Walk OUR_BLUE."""
    v = np.asarray(vertices, dtype=float)
    f = np.asarray(faces, dtype=int)
    v = v - v.mean(axis=0, keepdims=True)
    v = v / np.linalg.norm(v, axis=1).max()

    rot = _rotation_matrix_3d(yaw_deg=28.0, pitch_deg=20.0, roll_deg=-10.0)
    vr = v @ rot.T

    tris = vr[f]
    centers = tris.mean(axis=1)
    normals = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    n_norm = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = normals / np.maximum(n_norm, 1e-12)
    flip = (normals * centers).sum(axis=1) < 0.0
    normals[flip] *= -1.0

    keep = normals[:, 2] > -0.02
    tris_vis = tris[keep]
    n_vis = normals[keep]
    order = np.argsort(tris_vis[:, :, 2].mean(axis=1))
    tris_vis = tris_vis[order]
    n_vis = n_vis[order]

    light = np.array([-0.42, 0.52, 0.74], dtype=float)
    light /= np.linalg.norm(light)
    half_vec = light + np.array([0.0, 0.0, 1.0], dtype=float)
    half_vec /= np.linalg.norm(half_vec)

    diff = np.clip(n_vis @ light, 0.0, 1.0)
    spec = np.clip(n_vis @ half_vec, 0.0, 1.0) ** 9

    c_dark = np.array([0.06, 0.21, 0.37], dtype=float)
    c_mid = np.array([27 / 255, 94 / 255, 158 / 255], dtype=float)
    c_hi = np.array([0.62, 0.76, 0.89], dtype=float)
    c_white = np.array([1.0, 1.0, 1.0], dtype=float)

    t_low = np.clip(diff / 0.50, 0.0, 1.0)[:, None]
    t_high = np.clip((diff - 0.50) / 0.50, 0.0, 1.0)[:, None]
    rgb = np.where(
        diff[:, None] <= 0.50,
        (1.0 - t_low) * c_dark + t_low * c_mid,
        (1.0 - t_high) * c_mid + t_high * c_hi,
    )
    rgb = np.clip(rgb + 0.18 * spec[:, None] * (c_white - rgb), 0.0, 1.0)
    if bright_boost > 0.0:
        c_sat = np.array([0.42, 0.62, 0.82], dtype=float)
        rgb = np.clip((1.0 - bright_boost) * rgb + bright_boost * c_sat, 0.0, 1.0)

    ax_m = fig.add_axes(rect, frameon=False)
    ax_m.patch.set_alpha(0.0)
    poly = PolyCollection(
        tris_vis[:, :, :2],
        facecolors=rgb,
        edgecolors=INK,
        linewidths=edge_lw,
        joinstyle="round",
        antialiased=True,
        zorder=2,
    )
    ax_m.add_collection(poly)
    if edge_lw < 0.25:
        r_sil = float(np.percentile(np.linalg.norm(vr[:, :2], axis=1), 98.5))
        ax_m.add_patch(
            Circle((0.0, 0.0), r_sil, facecolor="none", edgecolor=INK, linewidth=0.38, zorder=3)
        )
    ax_m.set_xlim(-1.08, 1.08)
    ax_m.set_ylim(-1.08, 1.08)
    ax_m.set_aspect("equal", adjustable="box")
    ax_m.axis("off")


def render_fig8c_pscaling(
    out_dir: Path,
    *,
    results_json: Path = PSCALING_DATA_DIR / "pscaling_results.json",
    ref_dir: Path = PSCALING_DATA_DIR,
) -> tuple[Path, Path]:
    """Render Fig. 8c: 3D Mode-B parameter-dimension scaling (p in {126, 486, 1926, 7686})."""
    out_dir.mkdir(parents=True, exist_ok=True)
    data = json.loads(Path(results_json).read_text(encoding="utf-8"))
    cases = [data["cases"][str(lvl)] for lvl in (1, 2, 3, 4)]
    dims = np.asarray([c["p"] for c in cases], dtype=float)
    t_fd = np.asarray([c["finite_differences"]["full_gradient_time_s"] for c in cases], dtype=float)
    t_ma = np.asarray([c["forward_diff_reswost_mode_a"]["projected_time_s"] for c in cases], dtype=float)
    t_drw = np.asarray([c["fixed_walk_timing"]["diff_reswost_mode_b"]["median_wall_s"] for c in cases], dtype=float)

    meshes = []
    for p_int in (126, 486, 1926, 7686):
        with np.load(Path(ref_dir) / f"reference_p{p_int}.npz") as npz:
            meshes.append((p_int, npz["vertices"].copy(), npz["faces"].copy()))

    fig_w, fig_h = 1.64, 1.96
    apply_drw_style(schematic=False)
    with rc_context({"font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"]}):
        fig = Figure(figsize=(fig_w, fig_h), facecolor=WHITE, dpi=300)
        FigureCanvasAgg(fig)
        ax_sc = fig.add_axes([0.305, 0.175, 0.670, 0.775])

        # 1. Finite Differences (INK dash-dot + upward triangles, open for projected)
        ax_sc.loglog(dims, t_fd, color=INK, lw=1.30, ls="-.", zorder=3)
        ax_sc.scatter(dims[:1], t_fd[:1], s=19, marker="^", facecolor=INK, edgecolor=WHITE, lw=0.50, zorder=5)
        ax_sc.scatter(dims[1:], t_fd[1:], s=19, marker="^", facecolor=WHITE, edgecolor=INK, lw=0.95, zorder=5)

        # 2. Forward sensitivities O(p) (ACCENT_OCHRE dashed + open squares)
        ax_sc.loglog(dims, t_ma, color=ACCENT_OCHRE, lw=1.45, ls="--", zorder=4)
        ax_sc.scatter(dims, t_ma, s=17, marker="s", facecolor=WHITE, edgecolor=ACCENT_OCHRE, lw=0.95, zorder=5)

        # 3. DR.Walk adjoint O(1) prior (OUR_BLUE bold solid + filled circles)
        ax_sc.loglog(dims, t_drw, color=OUR_BLUE, lw=1.95, ls="-", zorder=6)
        ax_sc.scatter(dims, t_drw, s=21, marker="o", facecolor=OUR_BLUE, edgecolor=WHITE, lw=0.55, zorder=7)

        # Direct curve labels
        ax_sc.text(
            480, 220, "FD", fontsize=7.5, color=INK, fontweight="bold",
            rotation=28, ha="center", va="bottom", path_effects=halo_effect(1.5),
        )
        ax_sc.text(
            680, 5.2, r"Fwd. sens. $O(p)$", fontsize=6.6, color=ACCENT_OCHRE, fontweight="bold",
            rotation=22, ha="center", va="bottom", path_effects=halo_effect(1.5),
        )
        ax_sc.text(
            1180, 1.05, "DR.Walk adjoint",
            fontsize=6.6, color=OUR_BLUE, fontweight="bold",
            ha="center", va="bottom", path_effects=halo_effect(1.6), zorder=8,
        )
        ax_sc.text(
            1020, 0.220, rf"$\mathbf{{{t_drw[0]:.2f}\to {t_drw[-1]:.2f}}}$ s $\cdot$ 157 KB",
            fontsize=6.4, color=OUR_BLUE, fontweight="bold",
            ha="center", va="center", path_effects=halo_effect(1.6), zorder=8,
        )

        # Vertical speedup arrows at p = 7,686
        speedup_fd = int(round(t_fd[-1] / t_drw[-1], -1)) if t_fd[-1] / t_drw[-1] >= 1000 else int(round(t_fd[-1] / t_drw[-1]))
        speedup_ma = int(round(t_ma[-1] / t_drw[-1]))
        x_arr_fd = 11800.0
        ax_sc.plot([7686, x_arr_fd * 1.12], [t_fd[-1], t_fd[-1]], color=INK, lw=0.60)
        ax_sc.plot([7686, x_arr_fd * 1.12], [t_drw[-1], t_drw[-1]], color=OUR_BLUE, lw=0.60)
        ax_sc.annotate(
            "", xy=(x_arr_fd, t_fd[-1] * 0.88), xytext=(x_arr_fd, t_drw[-1] * 1.18),
            arrowprops=dict(
                arrowstyle="<|-|>,head_length=0.28,head_width=0.14",
                color=INK, lw=0.85, shrinkA=0, shrinkB=0,
            ),
            zorder=6,
        )
        ax_sc.text(
            x_arr_fd * 0.86, 175, f"{speedup_fd:,}\u00d7", fontsize=7.0, color=INK,
            fontweight="bold", ha="right", va="center", path_effects=halo_effect(1.6),
        )

        ax_sc.annotate(
            "", xy=(7686, t_ma[-1] * 0.66), xytext=(7686, t_drw[-1] * 1.72),
            arrowprops=dict(
                arrowstyle="<|-|>,head_length=0.28,head_width=0.14",
                color=ACCENT_OCHRE, lw=0.88, shrinkA=0, shrinkB=0,
            ),
            zorder=6,
        )
        ax_sc.text(
            5900.0, 6.4, f"{speedup_ma}\u00d7", fontsize=7.0, color=ACCENT_OCHRE,
            fontweight="bold", ha="right", va="center", path_effects=halo_effect(1.6),
        )

        # Open-marker legend cue
        ax_sc.scatter(
            [0.075], [0.945], transform=ax_sc.transAxes, s=16, marker="o",
            facecolor=WHITE, edgecolor=INK, lw=0.85, zorder=8,
        )
        ax_sc.text(
            0.145, 0.945, "projected", transform=ax_sc.transAxes,
            fontsize=7.1, color=INK, ha="left", va="center",
        )

        xlim = (68.0, 18500.0)
        ylim = (0.0075, 19500.0)
        ax_sc.set_xlim(*xlim)
        ax_sc.set_ylim(*ylim)
        ax_sc.set_xticks(dims)
        ax_sc.set_xticklabels(["126", "486", "1.9k", "7.7k"], fontsize=7.0, color=INK)
        ax_sc.xaxis.set_minor_formatter(NullFormatter())
        ax_sc.set_yticks([1e-1, 1e0, 1e1, 1e2, 1e3])
        ax_sc.yaxis.set_minor_formatter(NullFormatter())
        ax_sc.set_xlabel(r"Parameter dim. $p$", fontsize=8.0, color=INK, labelpad=2.2)
        ax_sc.set_ylabel("Time / grad. (s)", fontsize=8.0, color=INK, labelpad=1.4)
        style_axis(ax_sc, grid_axis=None, despine=True, spine_color=INK)
        ax_sc.tick_params(labelsize=7.0, length=2.0, pad=1.6, colors=INK)

        # 4 miniature slate-cobalt 3D icosphere thumbnails along bottom
        ax_box = ax_sc.get_position()
        log_x0, log_x1 = np.log10(xlim[0]), np.log10(xlim[1])
        thumb_in = 0.195
        tw_fig = thumb_in / fig_w
        th_fig = thumb_in / fig_h
        yc_fig = ax_box.y0 + 0.118 / fig_h
        edge_lws = (0.38, 0.21, 0.09, 0.032)
        bright_boosts = (0.00, 0.05, 0.16, 0.28)

        for (p_int, verts, faces), elw, bb in zip(meshes, edge_lws, bright_boosts):
            x_frac = (np.log10(float(p_int)) - log_x0) / (log_x1 - log_x0)
            xc_fig = ax_box.x0 + x_frac * ax_box.width
            rect = [xc_fig - 0.5 * tw_fig, yc_fig - 0.5 * th_fig, tw_fig, th_fig]
            _draw_icosphere_thumbnail_cobalt(fig, rect, verts, faces, edge_lw=elw, bright_boost=bb)

        return save_figure(fig, out_dir / "fig8c_3d_pscaling", dpi=300, bbox_inches=None)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--figure", type=str, default="fig1", choices=("fig1", "fig8", "fig8c", "all"))
    ap.add_argument("--runs-dir", type=Path, default=EXPERIMENT_DIR / "outputs" / "bench_360s")
    ap.add_argument("--method", type=str, default="drwalk_fno", help="Method subdir inside runs-dir for Fig. 1")
    ap.add_argument("--eval-json", type=Path, default=None)
    ap.add_argument("--pscaling-json", type=Path, default=PSCALING_DATA_DIR / "pscaling_results.json")
    ap.add_argument("--out-dir", type=Path, default=EXPERIMENT_DIR / "outputs" / "figures")
    ap.add_argument("--spp", type=int, default=49)
    ap.add_argument("--walks", type=int, default=256)
    ap.add_argument("--backend", type=str, default="metal", choices=("metal", "cpu"))
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.figure in ("fig1", "all"):
        mdir = args.runs_dir / args.method if (args.runs_dir / args.method).is_dir() else args.runs_dir
        has_fig1 = any(
            all((mdir / f"pct{tag}_{L}.obj").is_file() for L in LETTER_NAMES)
            for tag in ("000", "006", "030", "100")
        )
        if has_fig1:
            pdf, png = render_fig1(mdir, args.out_dir, spp=args.spp, walks=args.walks, backend=args.backend)
            print(f"Rendered Fig. 1 -> {pdf}, {png}", flush=True)
        elif args.figure == "fig1":
            raise FileNotFoundError(f"No pct*_{{I,C,M,L}}.obj checkpoints found in {mdir}")
        else:
            print(f"Skipping Fig. 1 (no pct*_{{I,C,M,L}}.obj checkpoints found in {mdir})", flush=True)

    if args.figure in ("fig8", "all"):
        ev = args.eval_json if args.eval_json is not None else (args.runs_dir / "eval_results.json")
        if ev.is_file():
            pdf, png = render_fig8_spectrum(ev, args.out_dir)
            print(f"Rendered Fig. 8b -> {pdf}, {png}", flush=True)
        else:
            print(f"Skipping Fig. 8b (evaluation JSON not found at {ev})", flush=True)

    if args.figure in ("fig8c", "all"):
        pdf, png = render_fig8c_pscaling(args.out_dir, results_json=args.pscaling_json)
        print(f"Rendered Fig. 8c -> {pdf}, {png}", flush=True)


if __name__ == "__main__":
    main()
