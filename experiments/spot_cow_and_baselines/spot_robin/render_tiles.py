"""Self-contained Mitsuba 3 cutaway and 3D outer-box observation tile renderer (App. D.3)."""

from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
from itertools import combinations, product
import json
from math import isqrt
import os
from pathlib import Path
from tempfile import TemporaryDirectory

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_cache")
os.environ.setdefault("DRJIT_CACHE_DIR", "/tmp/drjit_cache")

import matplotlib
matplotlib.use("Agg")
from matplotlib import colormaps
import matplotlib.colors as mcolors
from matplotlib.image import imsave
import numpy as np

from .scene import DEFAULT_INIT_SPHERE_OBJ, DEFAULT_SPOT_ROBIN_OBJ, PACKAGE_DIR, RobinCowScene

DATA_DIR = PACKAGE_DIR / "data"
TILES_DIR = DATA_DIR / "tiles"

CUTAWAY_EXPOSURE = 0.72
COW_CUTAWAY_EXPOSURE = 1.34

HCOW_VMIN, HCOW_VMAX = 15.0, 36.0
HCOW_STOPS = [
    (15.0, (0.74, 0.79, 0.85)),
    (22.5, (0.86, 0.74, 0.63)),
    (30.0, (0.79, 0.50, 0.38)),
    (36.0, (0.66, 0.35, 0.25)),
]
CMAP_HCOW = mcolors.LinearSegmentedColormap.from_list(
    "drw_hcow_clay",
    [((h - HCOW_VMIN) / (HCOW_VMAX - HCOW_VMIN), rgb) for h, rgb in HCOW_STOPS],
)

K1_VMIN, K1_VMAX = 0.35, 1.05
K1_STOPS = [
    (0.35, (0.08, 0.30, 0.56)),
    (0.40, (0.12, 0.39, 0.68)),
    (0.54, (0.31, 0.57, 0.81)),
    (0.72, (0.63, 0.79, 0.92)),
    (1.00, (0.93, 0.94, 0.96)),
    (1.05, (0.96, 0.96, 0.97)),
]
CMAP_K1 = mcolors.LinearSegmentedColormap.from_list(
    "drw_k1_cobalt",
    [((k - K1_VMIN) / (K1_VMAX - K1_VMIN), rgb) for k, rgb in K1_STOPS],
)


@dataclass(frozen=True)
class CutawayCamera:
    origin: tuple[float, float, float] = (0.94, -2.84, 0.94)
    target: tuple[float, float, float] = (-0.012, 0.0, 0.055)
    fov: float = 24.0


V3_CUTAWAY_CAM = CutawayCamera()


def hcow_srgb(h_cow: float) -> tuple[float, float, float]:
    t = float(np.clip((float(h_cow) - HCOW_VMIN) / (HCOW_VMAX - HCOW_VMIN), 0.0, 1.0))
    r, g, b, _ = CMAP_HCOW(t)
    return (float(r), float(g), float(b))


def k1_srgb(k1: float) -> tuple[float, float, float]:
    t = float(np.clip((float(k1) - K1_VMIN) / (K1_VMAX - K1_VMIN), 0.0, 1.0))
    r, g, b, _ = CMAP_K1(t)
    return (float(r), float(g), float(b))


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


def _display_linear(hdr: np.ndarray, exposure: float) -> np.ndarray:
    linear = np.maximum(hdr, 0.0) * (2.0**exposure)
    luma = linear @ np.array([0.2126, 0.7152, 0.0722], dtype=linear.dtype)
    knee = 0.80
    highlight = np.maximum(luma - knee, 0.0)
    mapped = np.minimum(luma, knee) + (1.0 - knee) * highlight / (highlight + 1.0 - knee)
    scale = mapped / np.maximum(luma, np.finfo(linear.dtype).tiny)
    return np.clip(linear * scale[..., None], 0.0, 1.0)


def _straight_rgb(rgba: np.ndarray) -> np.ndarray:
    alpha = rgba[..., 3:4]
    return np.divide(rgba[..., :3], alpha, out=np.zeros_like(rgba[..., :3]), where=alpha > 1e-7)


def _over(fg: np.ndarray, bg: np.ndarray) -> np.ndarray:
    return fg + bg * (1.0 - fg[..., 3:4])


def _rgb(value: tuple[float, float, float]) -> dict:
    return {"type": "rgb", "value": [float(c) for c in value]}


def _bilinear_sample(grid: np.ndarray, u_norm: np.ndarray, v_norm: np.ndarray) -> np.ndarray:
    ru, rv = grid.shape
    fu = np.clip(u_norm * float(ru) - 0.5, 0.0, float(ru - 1))
    fv = np.clip(v_norm * float(rv) - 0.5, 0.0, float(rv - 1))
    i0, j0 = np.floor(fu).astype(np.int32), np.floor(fv).astype(np.int32)
    i1, j1 = np.minimum(i0 + 1, ru - 1), np.minimum(j0 + 1, rv - 1)
    wu, wv = fu - i0, fv - j0
    return (
        (1.0 - wu) * (1.0 - wv) * grid[i0, j0]
        + wu * (1.0 - wv) * grid[i1, j0]
        + (1.0 - wu) * wv * grid[i0, j1]
        + wu * wv * grid[i1, j1]
    )


def render_obs_box_rgb(
    u_box: np.ndarray,
    *,
    vmin: float = 0.02,
    vmax: float = 1.20,
    cmap_name: str = "inferno",
    scene: RobinCowScene = RobinCowScene.v3(),
    camera: CutawayCamera = V3_CUTAWAY_CAM,
    size: int = 720,
    ss: int = 4,
) -> np.ndarray:
    """Exact perspective supersampled 3D outer-box observation tile on #FFFFFF."""
    u_box = np.asarray(u_box, dtype=np.float64)
    origin = np.asarray(camera.origin, dtype=np.float64)
    target = np.asarray(camera.target, dtype=np.float64)
    fwd = target - origin
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, np.array([0.0, 0.0, 1.0], dtype=np.float64))
    right /= np.linalg.norm(right)
    true_up = np.cross(right, fwd)
    f = 1.0 / np.tan(np.radians(camera.fov) / 2.0)

    lo, hi = np.asarray(scene.box_lo, dtype=np.float64), np.asarray(scene.box_hi, dtype=np.float64)
    ext = hi - lo
    vis_faces = []
    for axis in range(3):
        t0, t1 = (1 if axis == 0 else 0), (1 if axis == 2 else 2)
        if origin[axis] > hi[axis]:
            vis_faces.append((2 * axis + 1, axis, hi[axis], t0, t1))
        elif origin[axis] < lo[axis]:
            vis_faces.append((2 * axis, axis, lo[axis], t0, t1))

    cmap = colormaps[cmap_name]
    out_srgb = np.ones((size, size, 3), dtype=np.float64)
    sub_offs = (np.arange(ss, dtype=np.float64) + 0.5) / float(ss)
    cols_sub = (np.arange(size, dtype=np.float64)[:, None] + sub_offs[None, :]).reshape(-1)
    ndc_x_1d = (2.0 * cols_sub / float(size) - 1.0) / f

    for r0 in range(0, size, 48):
        r1 = min(size, r0 + 48)
        nr = r1 - r0
        rows_sub = (np.arange(r0, r1, dtype=np.float64)[:, None] + sub_offs[None, :]).reshape(-1)
        ndc_y_1d = (1.0 - 2.0 * rows_sub / float(size)) / f
        dx = fwd[0] + ndc_x_1d[None, :] * right[0] + ndc_y_1d[:, None] * true_up[0]
        dy = fwd[1] + ndc_x_1d[None, :] * right[1] + ndc_y_1d[:, None] * true_up[1]
        dz = fwd[2] + ndc_x_1d[None, :] * right[2] + ndc_y_1d[:, None] * true_up[2]
        d_comps = (dx, dy, dz)

        best_t = np.full(dx.shape, np.inf, dtype=np.float64)
        hit_val = np.zeros(dx.shape, dtype=np.float64)
        hit_mask = np.zeros(dx.shape, dtype=bool)
        for face_id, axis, coord, t0, t1 in vis_faces:
            denom = d_comps[axis]
            valid_d = np.abs(denom) > 1e-12
            t = np.where(valid_d, (coord - origin[axis]) / np.where(valid_d, denom, 1.0), np.inf)
            p0, p1 = origin[t0] + t * d_comps[t0], origin[t1] + t * d_comps[t1]
            in_face = valid_d & (t > 0.0) & (t < best_t) & (p0 >= lo[t0]) & (p0 <= hi[t0]) & (p1 >= lo[t1]) & (p1 <= hi[t1])
            if np.any(in_face):
                hit_val[in_face] = _bilinear_sample(
                    u_box[face_id], (p0[in_face] - lo[t0]) / ext[t0], (p1[in_face] - lo[t1]) / ext[t1]
                )
                best_t[in_face] = t[in_face]
                hit_mask[in_face] = True

        lin_rgb = np.ones((nr * ss, size * ss, 3), dtype=np.float64)
        if np.any(hit_mask):
            normed = np.clip((hit_val[hit_mask] - vmin) / (vmax - vmin), 0.0, 1.0)
            lin_rgb[hit_mask] = _to_linear(cmap(normed)[..., :3])
        out_srgb[r0:r1] = _to_srgb(np.clip(lin_rgb.reshape(nr, ss, size, ss, 3).mean(axis=(1, 3)), 0.0, 1.0))
    return out_srgb.astype(np.float32)


def render_cutaway_tile(
    obj_path: Path,
    params: dict[str, float],
    out_path: Path,
    *,
    size: int = 720,
    spp: int = 81,
    seed: int = 0,
) -> Path:
    """Render one studio cutaway tile (cow + glowing pedestal + two-layer glass box) via Mitsuba 3."""
    import mitsuba as mi
    mi.set_variant("scalar_rgb")

    scene = replace(
        RobinCowScene.v3(),
        cyl_cx=float(params["cyl_cx"]),
        cyl_cy=float(params["cyl_cy"]),
        cyl_r=float(params["cyl_r"]),
        q_cyl=float(params["q_cyl"]),
        k1=float(params["k1"]),
        h_cow=float(params["h_cow"]),
    )
    camera = V3_CUTAWAY_CAM
    x0, y0, z0 = scene.box_lo
    x1, y1, z1 = scene.box_hi
    zi = scene.z_int
    flat_spp = max(16, min(36, isqrt(spp) ** 2))
    t_xform = mi.ScalarAffineTransform4f()

    def _sensor(n_spp: int) -> dict:
        return {
            "type": "perspective",
            "to_world": t_xform.look_at(origin=camera.origin, target=camera.target, up=(0, 0, 1)),
            "fov": camera.fov,
            "fov_axis": "x",
            "sampler": {"type": "stratified" if isqrt(n_spp) ** 2 == n_spp else "independent", "sample_count": n_spp},
            "film": {"type": "hdrfilm", "width": size, "height": size, "pixel_format": "rgba",
                     "rfilter": {"type": "gaussian", "stddev": 0.50}},
        }

    def _area_light(pos, sz, rad) -> dict:
        return {
            "type": "rectangle",
            "to_world": t_xform.look_at(origin=list(pos), target=[0, 0, 0], up=(0, 0, 1))
            @ t_xform.scale((0.5 * sz[0], 0.5 * sz[1], 1.0)),
            "emitter": {"type": "area", "radiance": _rgb(rad)},
        }

    def _render(sd: dict, s: int) -> np.ndarray:
        rgba = np.asarray(mi.render(mi.load_dict(sd), seed=s), dtype=np.float32).copy()
        rgba[..., 3] = np.clip(rgba[..., 3], 0.0, 1.0)
        return rgba

    def _box_rect(face: str, z_lo: float, z_hi: float, col: tuple[float, float, float]) -> dict:
        cx, hx = 0.5 * (x0 + x1), 0.5 * (x1 - x0)
        cy, hy = 0.5 * (y0 + y1), 0.5 * (y1 - y0)
        cz, hz = 0.5 * (z_lo + z_hi), 0.5 * (z_hi - z_lo)
        spec = {
            "x-": (np.array([0, hy, 0]), np.array([0, 0, hz]), np.array([x0, cy, cz])),
            "x+": (np.array([0, hy, 0]), np.array([0, 0, hz]), np.array([x1, cy, cz])),
            "y-": (np.array([hx, 0, 0]), np.array([0, 0, hz]), np.array([cx, y0, cz])),
            "y+": (np.array([hx, 0, 0]), np.array([0, 0, hz]), np.array([cx, y1, cz])),
            "z-": (np.array([hx, 0, 0]), np.array([0, hy, 0]), np.array([cx, cy, z_lo])),
            "z+": (np.array([hx, 0, 0]), np.array([0, hy, 0]), np.array([cx, cy, z_hi])),
        }
        u, v, center = spec[face]
        cross_uv = np.cross(u, v)
        if np.dot(cross_uv, np.asarray(camera.origin) - center) < 0.0:
            v = -v
            cross_uv = -cross_uv
        n = cross_uv / np.linalg.norm(cross_uv)
        m = np.eye(4, dtype=np.float64)
        m[:3, 0], m[:3, 1], m[:3, 2], m[:3, 3] = u, v, n, center
        return {"type": "rectangle", "to_world": mi.ScalarAffineTransform4f(m),
                "emitter": {"type": "area", "radiance": _rgb(col)}}

    def _flat(shapes: dict, s: int) -> np.ndarray:
        if not shapes:
            return np.zeros((size, size, 4), dtype=np.float32)
        return _render({"type": "scene", "integrator": {"type": "path", "max_depth": 1, "hide_emitters": False},
                        "sensor": _sensor(flat_spp), **shapes}, s)

    def _wireframe(near: bool) -> dict:
        near_faces = tuple(
            (ax, hi if cc > hi else lo)
            for ax, (cc, lo, hi) in enumerate(zip(camera.origin, scene.box_lo, scene.box_hi))
            if cc > hi or cc < lo
        )
        def _is_near(pts) -> bool:
            return any(all(abs(pt[ax] - crd) < 1e-6 for pt in pts) for ax, crd in near_faces)
        c_box = _hex_to_linear("#334155" if near else "#64748B")
        c_int = _hex_to_linear("#0F766E" if near else "#2A9D8F")
        sh: dict = {}
        corners = list(product((x0, x1), (y0, y1), (z0, z1)))
        for idx, c in enumerate(corners):
            if _is_near((c,)) == near:
                sh[f"c_{idx}"] = {"type": "sphere", "center": list(c), "radius": 0.0039,
                                  "emitter": {"type": "area", "radiance": _rgb(c_box)}}
        for (i, a), (j, b) in combinations(enumerate(corners), 2):
            if sum(abs(u - v) > 1e-6 for u, v in zip(a, b)) == 1 and _is_near((a, b)) == near:
                sh[f"e_{i}_{j}"] = {"type": "cylinder", "p0": list(a), "p1": list(b), "radius": 0.0032,
                                    "emitter": {"type": "area", "radiance": _rgb(c_box)}}
        for name, p0, p1, nd in (
            ("iy0", (x0, y0, zi), (x1, y0, zi), 12), ("iy1", (x0, y1, zi), (x1, y1, zi), 12),
            ("ix0", (x0, y0, zi), (x0, y1, zi), 8), ("ix1", (x1, y0, zi), (x1, y1, zi), 8),
        ):
            if _is_near((p0, p1)) == near:
                a_v, b_v = np.asarray(p0), np.asarray(p1)
                for di in range(nd):
                    s0 = (a_v + ((di + 0.21) / nd) * (b_v - a_v)).tolist()
                    s1 = (a_v + ((di + 0.79) / nd) * (b_v - a_v)).tolist()
                    sh[f"{name}_{di}"] = {"type": "cylinder", "p0": s0, "p1": s1, "radius": 0.0040,
                                          "emitter": {"type": "area", "radiance": _rgb(c_int)}}
        return sh

    q_scale = float(np.clip(0.46 + 0.58 * ((scene.q_cyl - 70.0) / 45.0), 0.42, 1.25))
    k1_frac = float(np.clip((1.0 - scene.k1) / (1.0 - 0.40), 0.0, 1.12))
    k_lin = _to_linear(np.array(k1_srgb(scene.k1), dtype=np.float64))

    upper_back = _flat({"ub_xm": _box_rect("x-", zi, z1, _hex_to_linear("#E2E8F0")),
                        "ub_yp": _box_rect("y+", zi, z1, _hex_to_linear("#CBD5E1"))}, seed + 1) * 0.042
    slab_back = _flat({
        "sb_xm": _box_rect("x-", z0, zi, tuple(float(v) for v in k_lin)),
        "sb_yp": _box_rect("y+", z0, zi, tuple(float(v) for v in k_lin * 0.85)),
        "sb_zm": _box_rect("z-", z0, zi, tuple(float(v) for v in k_lin * 0.72)),
    }, seed + 2) * (0.04 + 0.56 * k1_frac)
    rear_wire = _flat(_wireframe(near=False), seed + 3)

    # Pedestal pass
    u_rad = np.linspace(0.0, 1.0, 256, dtype=np.float32)[None, :]
    prof = np.clip(1.0 - 0.72 * (u_rad**1.65), 0.0, 1.0)
    glow_img = (np.array([0.36, 0.085, 0.012], dtype=np.float32) * q_scale)[None, None, :] + (
        (np.array([0.88, 0.34, 0.048], dtype=np.float32) - np.array([0.36, 0.085, 0.012], dtype=np.float32)) * q_scale
    )[None, None, :] * prof[..., None]
    glow_bm = mi.Bitmap(np.broadcast_to(glow_img, (256, 256, 3)).copy())
    cz0, cz1 = scene.cyl_z_lo + 0.0015, scene.cyl_z_hi - 0.0015
    cx, cy, r = scene.cyl_cx, scene.cyl_cy, scene.cyl_r
    ped_rgba = _render({
        "type": "scene",
        "integrator": {"type": "path", "max_depth": 4, "hide_emitters": False},
        "sensor": _sensor(spp),
        "cyl_body": {
            "type": "cylinder", "p0": [cx, cy, cz0], "p1": [cx, cy, cz1 - 0.005], "radius": r,
            "bsdf": {"type": "twosided", "material": {"type": "roughplastic", "distribution": "ggx", "alpha": 0.22,
                                                      "int_ior": 1.50, "ext_ior": 1.0, "nonlinear": True,
                                                      "diffuse_reflectance": _rgb((0.86, 0.25, 0.055))}},
            "emitter": {"type": "area", "radiance": _rgb((0.25 * q_scale, 0.062 * q_scale, 0.011 * q_scale))},
        },
        "cyl_top": {
            "type": "disk", "to_world": t_xform.translate((cx, cy, cz1)) @ t_xform.scale((r, r, 1.0)),
            "bsdf": {"type": "twosided", "material": {"type": "roughplastic", "distribution": "ggx", "alpha": 0.28,
                                                      "int_ior": 1.48, "ext_ior": 1.0, "nonlinear": True,
                                                      "diffuse_reflectance": _rgb((0.92, 0.36, 0.065))}},
            "emitter": {"type": "area", "radiance": {"type": "bitmap", "bitmap": glow_bm, "raw": True,
                                                     "wrap_mode": "clamp", "filter_type": "bilinear"}},
        },
        "key": _area_light((-2.1, -2.5, 3.2), (1.80, 1.50), (15.5, 13.0, 10.5)),
        "fill": _area_light((3.20, -1.10, 1.15), (2.00, 1.60), (2.2, 2.4, 2.8)),
        "rim": _area_light((-0.80, 2.55, 2.85), (1.75, 1.35), (13.0, 11.2, 9.2)),
    }, seed + 4)
    ped_rgba[..., :3] = _display_linear(_straight_rgb(ped_rgba), CUTAWAY_EXPOSURE) * ped_rgba[..., 3:4]

    int_sheet = _flat({"ip": _box_rect("z+", z0, zi, tuple(float(v) for v in k_lin * 0.94))}, seed + 5) * (0.015 + 0.19 * k1_frac)
    slab_front = _flat({
        "sf_ym": _box_rect("y-", z0, zi, tuple(float(v) for v in k_lin * 0.95)),
        "sf_xp": _box_rect("x+", z0, zi, tuple(float(v) for v in k_lin * 0.76)),
    }, seed + 6) * (0.03 + 0.40 * k1_frac)

    # Cow pass
    c_lin = tuple(float(v) for v in _to_linear(np.array(hcow_srgb(scene.h_cow), dtype=np.float64)))
    cow_rgba = _render({
        "type": "scene",
        "integrator": {"type": "path", "max_depth": 6, "hide_emitters": True},
        "sensor": _sensor(spp),
        "cow": {
            "type": "obj", "filename": str(Path(obj_path).resolve(strict=True)), "face_normals": False,
            "bsdf": {"type": "twosided", "material": {"type": "roughplastic", "distribution": "ggx", "alpha": 0.36,
                                                      "int_ior": 1.45, "ext_ior": 1.0, "nonlinear": True,
                                                      "diffuse_reflectance": _rgb(c_lin)}},
        },
        "ambient": {"type": "constant", "radiance": _rgb((0.18, 0.18, 0.19))},
        "key": _area_light((-1.8, -2.8, 3.6), (2.00, 1.65), (12.8, 11.8, 10.8)),
        "fill": _area_light((2.90, -1.30, 1.35), (2.10, 1.70), (2.40, 2.75, 3.15)),
        "rim": _area_light((-0.75, 2.55, 2.85), (1.75, 1.35), (16.0, 14.5, 13.0)),
        "pedestal_bounce": {
            "type": "disk", "to_world": t_xform.translate((cx, cy, scene.cyl_z_hi - 0.001)) @ t_xform.scale((r, r, 1.0)),
            "emitter": {"type": "area", "radiance": _rgb((1.65 * q_scale, 0.58 * q_scale, 0.12 * q_scale))},
        },
    }, seed + 7)
    cow_rgba[..., :3] = _display_linear(_straight_rgb(cow_rgba), COW_CUTAWAY_EXPOSURE) * cow_rgba[..., 3:4]
    front_wire = _flat(_wireframe(near=True), seed + 8)

    comp = upper_back
    for layer in (slab_back, rear_wire, ped_rgba, int_sheet, slab_front, cow_rgba, front_wire):
        comp = _over(layer, comp)
    straight_srgb = _to_srgb(np.clip(_straight_rgb(comp), 0.0, 1.0))
    alpha = comp[..., 3:4]
    rgb = _to_srgb(np.clip(_to_linear(straight_srgb) * alpha + (1.0 - alpha), 0.0, 1.0))

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out_path.parent) as work:
        staged = Path(work) / out_path.name
        imsave(staged, np.clip(rgb, 0.0, 1.0))
        staged.replace(out_path)
    return out_path


def render_all_showcase_tiles(
    *,
    metrics_path: Path,
    mesh_dir: Path,
    out_dir: Path,
    box_fields_path: Path | None = None,
    size: int = 720,
    spp: int = 81,
) -> list[Path]:
    """Render all 6 cutaway tiles + 6 outer-box observation tiles required by Fig. 11a."""
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    phys = metrics["physics"]
    bs = metrics["blind_scores"]
    rw_map = {str(e["label"]): e for e in bs["reswost_l4"]}
    van_map = {str(e["label"]): e for e in bs["vanilla_l4"]}

    specs = [
        ("init",   DEFAULT_INIT_SPHERE_OBJ,            phys["init_params"],                          "init"),
        ("early",  mesh_dir / "reswost_l4_002.obj",    rw_map["reswost_l4_002"]["scene_params"],     "reswost_l4_002"),
        ("mid",    mesh_dir / "reswost_l4_004.obj",    rw_map["reswost_l4_004"]["scene_params"],     "reswost_l4_004"),
        ("drw360", mesh_dir / "reswost_l4_100.obj",    rw_map["reswost_l4_100"]["scene_params"],     "reswost_l4_100"),
        ("van360", mesh_dir / "vanilla_l4_100.obj",    van_map["vanilla_l4_100"]["scene_params"],    "vanilla_l4_100"),
        ("gt",     DEFAULT_SPOT_ROBIN_OBJ,             phys["gt_params"],                            "gt"),
    ]
    out_dir.mkdir(parents=True, exist_ok=True)
    rendered: list[Path] = []
    for idx, (tag, obj_p, params, _) in enumerate(specs):
        p = render_cutaway_tile(obj_p, params, out_dir / f"cutaway_{tag}.png", size=size, spp=spp, seed=idx * 20)
        rendered.append(p)
        print(f"[render_tiles] Rendered {p.name}", flush=True)

    bf_path = box_fields_path or (metrics_path.parent / "box_fields.npz")
    if bf_path.is_file():
        with np.load(bf_path, allow_pickle=False) as bf:
            for tag, _, _, bf_key in specs:
                if bf_key not in bf:
                    continue
                rgb = render_obs_box_rgb(bf[bf_key], size=size)
                p = out_dir / f"obsbox_{tag}.png"
                with TemporaryDirectory(dir=out_dir) as work:
                    staged = Path(work) / p.name
                    imsave(staged, np.clip(rgb, 0.0, 1.0))
                    staged.replace(p)
                rendered.append(p)
                print(f"[render_tiles] Rendered {p.name}", flush=True)
    return rendered


def main() -> None:
    parser = argparse.ArgumentParser(description="Render Spot Cow cutaway and observation-box tiles")
    parser.add_argument("--mesh-dir", type=Path, default=PACKAGE_DIR / "outputs" / "spot_robin_run" / "meshes")
    parser.add_argument("--metrics", type=Path, default=DATA_DIR / "metrics.json")
    parser.add_argument("--box-fields", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=TILES_DIR)
    parser.add_argument("--all", action="store_true", help="Render all 6 cutaway + 6 obs-box tiles for Fig. 11a")
    parser.add_argument("--size", type=int, default=720)
    parser.add_argument("--spp", type=int, default=81)
    args = parser.parse_args()

    if args.all:
        render_all_showcase_tiles(
            metrics_path=args.metrics,
            mesh_dir=args.mesh_dir,
            out_dir=args.out_dir,
            box_fields_path=args.box_fields,
            size=args.size,
            spp=args.spp,
        )
        return

    metrics = json.loads(args.metrics.read_text(encoding="utf-8"))
    gt_params = metrics["physics"]["gt_params"]
    render_cutaway_tile(DEFAULT_SPOT_ROBIN_OBJ, gt_params, args.out_dir / "cutaway_gt.png", size=args.size, spp=args.spp)
    print(f"[render_tiles] Rendered cutaway_gt.png into {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
