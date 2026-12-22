"""Render brushed-copper Mitsuba 3 tiles for V100 heatsinks (Fig. 9b & Fig. 13).

Uses satin brushed copper BSDF (#C67D5B, alpha=0.28, int_ior=1.55), studio lighting,
60x60x15 mm wireframe bounding box, exposure=0.55, seed=101, and pure #FFFFFF canvas.

Writes:
  - cu_fpfhs_15y.png
  - cu_drwalk_15fin.png
  - cu_pfhs_15x15.png
  - cu_drwalk_15x15pin.png
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from math import isqrt
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import time

os.environ.setdefault("MPLCONFIGDIR", "/tmp/drwalk_mpl_cache")
os.environ.setdefault("DRJIT_CACHE_DIR", "/tmp/drwalk_drjit_cache")
Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)
Path(os.environ["DRJIT_CACHE_DIR"]).mkdir(parents=True, exist_ok=True)

from matplotlib.image import imsave
import numpy as np

from drwalk.viz_style import G_BLACK, PHYS_ROBIN

from .parametric_fins import FinDesignConfig, FinParams, _cosine_basis_1d, _eval_cosine_2d
from .v100_floorplan import SPREADER_LX

SUITE_DIR = Path(__file__).resolve().parent
COPPER_HEX = PHYS_ROBIN  # "#C67D5B"


@dataclass(frozen=True)
class CameraSpec:
    name: str
    origin: tuple[float, float, float]
    target: tuple[float, float, float]
    up: tuple[float, float, float]
    fov_x: float
    width: int
    height: int


CAM_PAIR = CameraSpec(
    name="v100_matched_pair_15mm",
    origin=(2.02, -2.68, 1.88),
    target=(0.0, 0.0, 0.115),
    up=(0.0, 0.0, 1.0),
    fov_x=23.4,
    width=620,
    height=440,
)


def _rgb(value: tuple[float, float, float]) -> dict:
    return {"type": "rgb", "value": [float(c) for c in value]}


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
    knee = 0.82
    highlight = np.maximum(luma - knee, 0.0)
    mapped = np.minimum(luma, knee) + (1.0 - knee) * highlight / (highlight + 1.0 - knee)
    scale = mapped / np.maximum(luma, np.finfo(linear.dtype).tiny)
    return np.clip(linear * scale[..., None], 0.0, 1.0)


def _straight_rgb(rgba: np.ndarray) -> np.ndarray:
    alpha = rgba[..., 3:4]
    return np.divide(rgba[..., :3], alpha, out=np.zeros_like(rgba[..., :3]), where=alpha > 1e-7)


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


def _copper_bsdf() -> dict:
    return {
        "type": "twosided",
        "material": {
            "type": "roughplastic",
            "distribution": "ggx",
            "alpha": 0.28,
            "int_ior": 1.55,
            "ext_ior": 1.0,
            "nonlinear": True,
            "diffuse_reflectance": _rgb(_hex_to_linear(COPPER_HEX)),
        },
    }


def write_box_obj(
    path: Path,
    x0: float,
    x1: float,
    y0: float,
    y1: float,
    z0: float,
    z1: float,
) -> None:
    """Export crisp flat-shaded box OBJ."""
    faces = [
        (((x0, y0, z0), (x0, y1, z0), (x1, y1, z0), (x1, y0, z0)), (0.0, 0.0, -1.0)),
        (((x0, y0, z0), (x1, y0, z0), (x1, y0, z1), (x0, y0, z1)), (0.0, -1.0, 0.0)),
        (((x1, y1, z0), (x0, y1, z0), (x0, y1, z1), (x1, y1, z1)), (0.0, 1.0, 0.0)),
        (((x0, y1, z0), (x0, y0, z0), (x0, y0, z1), (x0, y1, z1)), (-1.0, 0.0, 0.0)),
        (((x1, y0, z0), (x1, y1, z0), (x1, y1, z1), (x1, y0, z1)), (1.0, 0.0, 0.0)),
        (((x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)), (0.0, 0.0, 1.0)),
    ]
    lines: list[str] = []
    vi = 1
    ni = 1
    for quad, norm in faces:
        for vx, vy, vz in quad:
            lines.append(f"v {vx:.6f} {vy:.6f} {vz:.6f}\n")
        lines.append(f"vn {norm[0]:.1f} {norm[1]:.1f} {norm[2]:.1f}\n")
        lines.append(f"f {vi}//{ni} {vi+1}//{ni} {vi+2}//{ni}\n")
        lines.append(f"f {vi}//{ni} {vi+2}//{ni} {vi+3}//{ni}\n")
        vi += 4
        ni += 1
    path.write_text("".join(lines), encoding="utf-8")


def write_sculpted_fin_cad_obj_z(
    path: Path,
    params: FinParams,
    cfg: FinDesignConfig,
    *,
    z_offset: float = 0.0,
    ny_render: int = 64,
) -> None:
    """Export watertight sculpted 15-fin OBJ with sharp crease normals."""
    L = SPREADER_LX
    ys = np.linspace(0.0, cfg.ly, ny_render, dtype=np.float64)
    by = _cosine_basis_1d(ys, cfg.ly, cfg.my_modes)
    c_y = params.c_modes @ by.T
    w_y = params.w_modes @ by.T
    x_l = c_y - 0.5 * w_y
    x_r = c_y + 0.5 * w_y

    def eval_hb(x_arr: np.ndarray, y_arr: np.ndarray) -> np.ndarray:
        v, _, _ = _eval_cosine_2d(params.hb_modes, x_arr, y_arr, cfg.lx, cfg.ly)
        return np.clip(v, cfg.h_min, cfg.h_base_max)

    def eval_ht(x_arr: np.ndarray, y_arr: np.ndarray) -> np.ndarray:
        v, _, _ = _eval_cosine_2d(params.ht_modes, x_arr, y_arr, cfg.lx, cfg.ly)
        return np.clip(v, cfg.h_min + cfg.h_fin_min, cfg.h_max)

    verts: list[tuple[float, float, float]] = []
    faces: list[tuple[int, int, int]] = []

    def add_ribbon(
        x0: np.ndarray, y0: np.ndarray, z0: np.ndarray,
        x1: np.ndarray, y1: np.ndarray, z1: np.ndarray,
        flip: bool = False,
    ) -> None:
        n = len(x0)
        base_id = len(verts) + 1
        for j in range(n):
            verts.append((float(x0[j] / L - 0.5), float(y0[j] / L - 0.5), float(z_offset + z0[j] / L)))
            verts.append((float(x1[j] / L - 0.5), float(y1[j] / L - 0.5), float(z_offset + z1[j] / L)))
        for j in range(n - 1):
            a0 = base_id + 2 * j
            b0 = a0 + 1
            a1 = a0 + 2
            b1 = a0 + 3
            if not flip:
                faces.append((a0, b0, b1))
                faces.append((a0, b1, a1))
            else:
                faces.append((a0, b1, b0))
                faces.append((a0, a1, b1))

    zeros_y = np.zeros(ny_render)
    lx_y = np.full(ny_render, cfg.lx)
    z0_y = np.zeros(ny_render)

    chan_pairs = [(zeros_y, x_l[0])]
    for k in range(cfg.n_fin - 1):
        chan_pairs.append((x_r[k], x_l[k + 1]))
    chan_pairs.append((x_r[-1], lx_y))
    for xa, xb in chan_pairs:
        add_ribbon(xa, ys, eval_hb(xa, ys), xb, ys, eval_hb(xb, ys), flip=False)

    for k in range(cfg.n_fin):
        xlk, xrk = x_l[k], x_r[k]
        zbl, zbr = eval_hb(xlk, ys), eval_hb(xrk, ys)
        ztl, ztr = eval_ht(xlk, ys), eval_ht(xrk, ys)
        add_ribbon(xlk, ys, zbl, xlk, ys, ztl, flip=False)
        add_ribbon(xlk, ys, ztl, xrk, ys, ztr, flip=False)
        add_ribbon(xrk, ys, ztr, xrk, ys, zbr, flip=False)

        b_id = len(verts) + 1
        verts.append((float(xlk[0] / L - 0.5), -0.5, float(z_offset + zbl[0] / L)))
        verts.append((float(xrk[0] / L - 0.5), -0.5, float(z_offset + zbr[0] / L)))
        verts.append((float(xrk[0] / L - 0.5), -0.5, float(z_offset + ztr[0] / L)))
        verts.append((float(xlk[0] / L - 0.5), -0.5, float(z_offset + ztl[0] / L)))
        faces.append((b_id, b_id + 1, b_id + 2))
        faces.append((b_id, b_id + 2, b_id + 3))

        b_id = len(verts) + 1
        verts.append((float(xlk[-1] / L - 0.5), 0.5, float(z_offset + zbl[-1] / L)))
        verts.append((float(xrk[-1] / L - 0.5), 0.5, float(z_offset + zbr[-1] / L)))
        verts.append((float(xrk[-1] / L - 0.5), 0.5, float(z_offset + ztr[-1] / L)))
        verts.append((float(xlk[-1] / L - 0.5), 0.5, float(z_offset + ztl[-1] / L)))
        faces.append((b_id, b_id + 2, b_id + 1))
        faces.append((b_id, b_id + 3, b_id + 2))

    add_ribbon(zeros_y, ys, z0_y, zeros_y, ys, eval_hb(zeros_y, ys), flip=False)
    add_ribbon(lx_y, ys, eval_hb(lx_y, ys), lx_y, ys, z0_y, flip=False)
    xs_w = np.linspace(0.0, cfg.lx, 33)
    y0_x, y1_x, z0_x = np.zeros(33), np.full(33, cfg.ly), np.zeros(33)
    add_ribbon(xs_w, y0_x, z0_x, xs_w, y0_x, eval_hb(xs_w, y0_x), flip=True)
    add_ribbon(xs_w, y1_x, z0_x, xs_w, y1_x, eval_hb(xs_w, y1_x), flip=False)

    b_id = len(verts) + 1
    for vx, vy in [(-0.5, -0.5), (0.5, -0.5), (0.5, 0.5), (-0.5, 0.5)]:
        verts.append((vx, vy, float(z_offset)))
    faces.append((b_id, b_id + 2, b_id + 1))
    faces.append((b_id, b_id + 3, b_id + 2))

    lines = ["# Sculpted 15-fin copper heatsink OBJ\n"]
    lines.extend(f"v {vx:.6f} {vy:.6f} {vz:.6f}\n" for vx, vy, vz in verts)
    lines.extend(f"f {a} {b} {c}\n" for a, b, c in faces)
    path.write_text("".join(lines), encoding="utf-8")


def _box_edge_cylinders(
    prefix: str,
    x0: float, x1: float,
    y0: float, y1: float,
    z0: float, z1: float,
    *,
    radius: float = 0.0011,
    hex_color: str = G_BLACK,
) -> dict[str, dict]:
    corners = [
        (x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0),
        (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1),
    ]
    edge_pairs = [
        (0, 1), (1, 2), (2, 3), (3, 0),
        (4, 5), (5, 6), (6, 7), (7, 4),
        (0, 4), (1, 5), (2, 6), (3, 7),
    ]
    bsdf = {"type": "diffuse", "reflectance": _rgb(_hex_to_linear(hex_color))}
    return {
        f"{prefix}_e{k}": {
            "type": "cylinder",
            "p0": list(corners[a]),
            "p1": list(corners[b]),
            "radius": float(radius),
            "bsdf": bsdf,
        }
        for k, (a, b) in enumerate(edge_pairs)
    }


def _mitsuba_module():
    import mitsuba as mi

    for variant in ("llvm_ad_rgb", "scalar_rgb"):
        if variant in mi.variants():
            try:
                mi.set_variant(variant)
                return mi
            except Exception:
                continue
    raise RuntimeError(f"No usable Mitsuba variant found (available: {mi.variants()})")


def _sensor_dict(mi, cam: CameraSpec, spp: int) -> dict:
    return {
        "type": "perspective",
        "to_world": mi.ScalarAffineTransform4f().look_at(
            origin=cam.origin, target=cam.target, up=cam.up,
        ),
        "fov": cam.fov_x,
        "fov_axis": "x",
        "sampler": {
            "type": "stratified" if isqrt(spp) ** 2 == spp else "independent",
            "sample_count": spp,
        },
        "film": {
            "type": "hdrfilm",
            "width": cam.width,
            "height": cam.height,
            "pixel_format": "rgba",
            "rfilter": {"type": "gaussian", "stddev": 0.50},
        },
    }


def _studio_lights(mi, cam: CameraSpec) -> dict[str, dict]:
    _, fwd, right, true_up = _camera_basis(cam)
    target = np.asarray(cam.target, dtype=np.float64)
    back = -fwd

    def _pos(r_off: float, u_off: float, b_off: float) -> tuple[float, float, float]:
        p = target + r_off * right + u_off * true_up + b_off * back
        return (float(p[0]), float(p[1]), float(p[2]))

    def _safe_up(pos: tuple[float, float, float]) -> tuple[float, float, float]:
        d = target - np.asarray(pos, dtype=np.float64)
        d /= np.linalg.norm(d)
        if abs(float(np.dot(d, true_up))) < 0.92:
            return (float(true_up[0]), float(true_up[1]), float(true_up[2]))
        return (float(right[0]), float(right[1]), float(right[2]))

    def _area(pos, size, rad):
        t = mi.ScalarAffineTransform4f()
        return {
            "type": "rectangle",
            "to_world": t.look_at(origin=pos, target=cam.target, up=_safe_up(pos))
            @ t.scale((size[0] / 2.0, size[1] / 2.0, 1.0)),
            "emitter": {"type": "area", "radiance": _rgb(rad)},
        }

    return {
        "ambient": {"type": "constant", "radiance": _rgb((0.28, 0.28, 0.30))},
        "key": _area(_pos(-2.4, 3.0, 2.8), (2.8, 2.2), (14.2, 13.4, 12.2)),
        "fill": _area(_pos(3.2, 1.2, 2.6), (3.0, 2.2), (3.8, 4.2, 4.7)),
        "rim": _area(_pos(-0.4, 2.6, -2.8), (3.0, 1.8), (11.0, 10.5, 9.6)),
        "top": _area(_pos(0.3, 3.6, 0.5), (2.6, 2.6), (3.6, 3.5, 3.4)),
    }


def _render_to_white_srgb(mi, scene_dict: dict, exposure: float, seed: int) -> np.ndarray:
    scene = mi.load_dict(scene_dict)
    rgba = np.asarray(mi.render(scene, seed=seed), dtype=np.float32).copy()
    rgba[..., 3] = np.clip(rgba[..., 3], 0.0, 1.0)
    alpha = rgba[..., 3:4]
    rgb_disp = _display_linear(_straight_rgb(rgba), exposure=exposure)
    comp_lin = rgb_disp * alpha + 1.0 * (1.0 - alpha)
    return np.clip(_to_srgb(comp_lin), 0.0, 1.0)


def render_tile(
    kind: str,
    out_path: Path,
    *,
    design_npz: Path | None = None,
    design_json: Path | None = None,
    spp: int = 64,
    exposure: float = 0.55,
) -> None:
    mi = _mitsuba_module()
    t0 = time.perf_counter()
    cam = CAM_PAIR
    L = SPREADER_LX
    h_base = 0.003 / L
    h_top = 0.015 / L
    bsdf = _copper_bsdf()

    with TemporaryDirectory(prefix=f"v100_cu_{kind}_") as tmpdir:
        tmp = Path(tmpdir)
        shapes: dict[str, dict] = {}
        shapes.update(
            _box_edge_cylinders(
                "bbox", -0.5, 0.5, -0.5, 0.5, 0.0, h_top, radius=0.0011, hex_color=G_BLACK
            )
        )

        if kind == "fpfhs_15y":
            base_obj = tmp / "base.obj"
            write_box_obj(base_obj, -0.5, 0.5, -0.5, 0.5, 0.0, h_base)
            shapes["base"] = {"type": "obj", "filename": str(base_obj), "bsdf": bsdf}
            for k in range(15):
                x0 = (0.0015 + 0.004 * k) / L - 0.5
                x1 = x0 + 0.001 / L
                fobj = tmp / f"fin_{k}.obj"
                write_box_obj(fobj, x0, x1, -0.5, 0.5, h_base - 0.001, h_top)
                shapes[f"fin_{k}"] = {"type": "obj", "filename": str(fobj), "bsdf": bsdf}

        elif kind == "pfhs_15x15":
            base_obj = tmp / "base.obj"
            write_box_obj(base_obj, -0.5, 0.5, -0.5, 0.5, 0.0, h_base)
            shapes["base"] = {"type": "obj", "filename": str(base_obj), "bsdf": bsdf}
            for ix in range(15):
                x0 = (0.001 + 0.004 * ix) / L - 0.5
                x1 = x0 + 0.002 / L
                for iy in range(15):
                    y0 = (0.001 + 0.004 * iy) / L - 0.5
                    y1 = y0 + 0.002 / L
                    pobj = tmp / f"pin_{ix}_{iy}.obj"
                    write_box_obj(pobj, x0, x1, y0, y1, h_base - 0.001, h_top)
                    shapes[f"pin_{ix}_{iy}"] = {"type": "obj", "filename": str(pobj), "bsdf": bsdf}

        elif kind == "drwalk_15fin":
            assert design_npz is not None and design_json is not None
            data = np.load(design_npz)
            meta = json.loads(Path(design_json).read_text(encoding="utf-8"))
            cfg = FinDesignConfig(**meta["config"])
            params = FinParams(
                c_modes=data["c_modes"],
                w_modes=data["w_modes"],
                hb_modes=data["hb_modes"],
                ht_modes=data["ht_modes"],
            )
            sink_obj = tmp / "drwalk_15fin.obj"
            write_sculpted_fin_cad_obj_z(sink_obj, params, cfg, z_offset=0.0, ny_render=72)
            shapes["heatsink"] = {"type": "obj", "filename": str(sink_obj), "bsdf": bsdf}

        elif kind == "drwalk_15x15pin":
            assert design_npz is not None and design_json is not None
            data = np.load(design_npz)
            cx, cy, w_ij, h_ij = data["cx"], data["cy"], data["w_ij"], data["h_ij"]
            base_obj = tmp / "base.obj"
            write_box_obj(base_obj, -0.5, 0.5, -0.5, 0.5, 0.0, h_base)
            shapes["base"] = {"type": "obj", "filename": str(base_obj), "bsdf": bsdf}
            for ix in range(len(cx)):
                for iy in range(len(cy)):
                    w = float(w_ij[ix, iy])
                    ht = float(h_ij[ix, iy])
                    x0 = (float(cx[ix]) - 0.5 * w) / L - 0.5
                    x1 = (float(cx[ix]) + 0.5 * w) / L - 0.5
                    y0 = (float(cy[iy]) - 0.5 * w) / L - 0.5
                    y1 = (float(cy[iy]) + 0.5 * w) / L - 0.5
                    pobj = tmp / f"pin_{ix}_{iy}.obj"
                    write_box_obj(pobj, x0, x1, y0, y1, h_base - 0.001, ht / L)
                    shapes[f"pin_{ix}_{iy}"] = {"type": "obj", "filename": str(pobj), "bsdf": bsdf}
        else:
            raise ValueError(f"Unknown tile kind: {kind}")

        scene_dict = {
            "type": "scene",
            "integrator": {"type": "path", "max_depth": 4, "hide_emitters": True},
            "sensor": _sensor_dict(mi, cam, spp),
            **_studio_lights(mi, cam),
            **shapes,
        }
        img = _render_to_white_srgb(mi, scene_dict, exposure=exposure, seed=101)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    imsave(out_path, img)
    dt = time.perf_counter() - t0
    print(f"Rendered {out_path.name} ({img.shape[1]}x{img.shape[0]}, spp={spp}) in {dt:.2f}s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Render brushed-copper Mitsuba 3 tiles for V100 heatsinks")
    ap.add_argument("--data-dir", type=Path, default=SUITE_DIR / "data")
    ap.add_argument("--out-dir", type=Path, default=SUITE_DIR / "outputs" / "render_tiles")
    ap.add_argument("--spp", type=int, default=64)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    render_tile("fpfhs_15y", args.out_dir / "cu_fpfhs_15y.png", spp=args.spp)
    render_tile(
        "drwalk_15fin",
        args.out_dir / "cu_drwalk_15fin.png",
        design_npz=args.data_dir / "drwalk_15fin_final.npz",
        design_json=args.data_dir / "drwalk_15fin_final.json",
        spp=args.spp,
    )
    render_tile("pfhs_15x15", args.out_dir / "cu_pfhs_15x15.png", spp=args.spp)
    render_tile(
        "drwalk_15x15pin",
        args.out_dir / "cu_drwalk_15x15pin.png",
        design_npz=args.data_dir / "drwalk_15x15pin_final.npz",
        design_json=args.data_dir / "drwalk_15x15pin_final.json",
        spp=args.spp,
    )


if __name__ == "__main__":
    main()
