"""Export exact x-z midplane (y = 0) thermal, heat-flux, and interface refraction slices."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np

from .adjoint import (
    L4_BETA_MAX,
    L4_DEFAULT_INT_DZ,
    make_l4_gt_scene,
    make_l4_init_scene,
    make_l4_problems,
    pack_l4_params,
)
from .fvm_prior import CEILING_FVM_GRID, CoarseFVMOperator
from .metal import (
    LBVH,
    cross_fit_cv,
    eval_points_cv,
    eval_stencil_cv,
    lbvh_ray_dist,
    mesh_contains,
    metal_device_info,
)
from .run_spot_robin import scene_from_params_dict
from .scene import DEFAULT_INIT_SPHERE_OBJ, DEFAULT_SPOT_ROBIN_OBJ, PACKAGE_DIR, RobinCowScene, load_obj

DATA_DIR = PACKAGE_DIR / "data"
DEFAULT_XZ_OUT = PACKAGE_DIR / "outputs" / "xz_slices.npz"


def _layer_gradients_masked(
    u: np.ndarray,
    inside: np.ndarray,
    x_coords: np.ndarray,
    z_coords: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute clean masked (du/dx, du/dz) inside one homogeneous layer without straddling interior."""
    nx, nz = u.shape
    dx = float(x_coords[1] - x_coords[0])
    dz = float(z_coords[1] - z_coords[0])
    ext = ~inside

    du_dx = np.full((nx, nz), np.nan, dtype=np.float64)
    du_dz = np.full((nx, nz), np.nan, dtype=np.float64)

    for i in range(nx):
        for j in range(nz):
            if not ext[i, j]:
                continue
            if 0 < i < nx - 1 and ext[i - 1, j] and ext[i + 1, j]:
                du_dx[i, j] = (u[i + 1, j] - u[i - 1, j]) / (2.0 * dx)
            elif i <= nx - 3 and ext[i + 1, j] and ext[i + 2, j]:
                du_dx[i, j] = (-3.0 * u[i, j] + 4.0 * u[i + 1, j] - u[i + 2, j]) / (2.0 * dx)
            elif i >= 2 and ext[i - 1, j] and ext[i - 2, j]:
                du_dx[i, j] = (3.0 * u[i, j] - 4.0 * u[i - 1, j] + u[i - 2, j]) / (2.0 * dx)
            elif i < nx - 1 and ext[i + 1, j]:
                du_dx[i, j] = (u[i + 1, j] - u[i, j]) / dx
            elif i > 0 and ext[i - 1, j]:
                du_dx[i, j] = (u[i, j] - u[i - 1, j]) / dx
            else:
                du_dx[i, j] = 0.0

            if 0 < j < nz - 1 and ext[i, j - 1] and ext[i, j + 1]:
                du_dz[i, j] = (u[i, j + 1] - u[i, j - 1]) / (2.0 * dz)
            elif j <= nz - 3 and ext[i, j + 1] and ext[i, j + 2]:
                du_dz[i, j] = (-3.0 * u[i, j] + 4.0 * u[i, j + 1] - u[i, j + 2]) / (2.0 * dz)
            elif j >= 2 and ext[i, j - 1] and ext[i, j - 2]:
                du_dz[i, j] = (3.0 * u[i, j] - 4.0 * u[i, j - 1] + u[i, j - 2]) / (2.0 * dz)
            elif j < nz - 1 and ext[i, j + 1]:
                du_dz[i, j] = (u[i, j + 1] - u[i, j]) / dz
            elif j > 0 and ext[i, j - 1]:
                du_dz[i, j] = (u[i, j] - u[i, j - 1]) / dz
            else:
                du_dz[i, j] = 0.0

    return du_dx, du_dz


def eval_xz_slice_column(
    name: str,
    scene: RobinCowScene,
    verts: np.ndarray,
    faces: np.ndarray,
    x_coords: np.ndarray,
    z0_coords: np.ndarray,
    z1_coords: np.ndarray,
    *,
    walks_2d: int = 1024,
    walks_int_stencil: int = 2048,
    seed: int = 910_000,
    backend: str = "metal",
) -> dict[str, object]:
    """Evaluate exact CV x-z midplane temperature, conductive heat flux, and interface refraction."""
    t0 = time.perf_counter()
    nx, nz0, nz1 = len(x_coords), len(z0_coords), len(z1_coords)
    mesh = LBVH.build(verts, faces)
    prob_pri, _ = make_l4_problems(scene)

    op = CoarseFVMOperator(scene, mesh, CEILING_FVM_GRID, backend=backend)
    sp_u, _, _, _ = op.solve_primal(rtol=1e-7)

    z_all = np.concatenate([z0_coords[:-1], z1_coords])
    nz_all = len(z_all)
    xx, zz = np.meshgrid(x_coords, z_all, indexing="ij")
    pts_all = np.column_stack([xx.ravel(), np.zeros(xx.size, dtype=np.float64), zz.ravel()]).astype(np.float32)

    inside_flat = mesh_contains(mesh, pts_all, backend=backend)
    inside_all = inside_flat.reshape(nx, nz_all)
    ext_idx = np.flatnonzero(~inside_flat)

    tel = eval_points_cv(
        prob_pri, pts_all[ext_idx], walks_2d, mesh=mesh, spline=sp_u,
        query_ids=ext_idx.astype(np.uint32), seed=seed, stream=6, backend=backend,
    )
    assert tel.bad_weights == 0 and tel.truncations == 0
    cf = cross_fit_cv(tel, beta_max=L4_BETA_MAX)

    u_all = np.full(nx * nz_all, np.nan, dtype=np.float64)
    u_all[ext_idx] = cf["estimate"]
    u_all = u_all.reshape(nx, nz_all)

    idx_int = nz0 - 1
    u0 = u_all[:, :nz0]
    in0 = inside_all[:, :nz0]
    u1 = u_all[:, idx_int:]
    in1 = inside_all[:, idx_int:]

    du0_dx, du0_dz = _layer_gradients_masked(u0, in0, x_coords, z0_coords)
    du1_dx, du1_dz = _layer_gradients_masked(u1, in1, x_coords, z1_coords)
    k1, k2 = float(scene.k1), float(scene.k2)
    qx0, qz0 = -k1 * du0_dx, -k1 * du0_dz
    qx1, qz1 = -k2 * du1_dx, -k2 * du1_dz

    z_int = float(scene.z_int)
    pts_int = np.column_stack([x_coords, np.zeros(nx), np.full(nx, z_int)]).astype(np.float64)
    dz_m = np.full(nx, 0.0025, dtype=np.float64)
    st_m = np.stack([
        pts_int,
        pts_int - np.column_stack([np.zeros(nx), np.zeros(nx), dz_m]),
        pts_int - np.column_stack([np.zeros(nx), np.zeros(nx), 2.0 * dz_m]),
    ], axis=1).astype(np.float32)
    wt_m = np.column_stack([3.0 / (2.0 * dz_m), -4.0 / (2.0 * dz_m), 1.0 / (2.0 * dz_m)]).astype(np.float32)

    ez = np.zeros((nx, 3), dtype=np.float64)
    ez[:, 2] = 1.0
    ray_z = lbvh_ray_dist(mesh, pts_int, ez, limit=float(scene.box_hi[2]) - z_int, backend=backend).astype(np.float64)
    dz_p = np.minimum(L4_DEFAULT_INT_DZ, 0.45 * ray_z)
    st_p = np.stack([
        pts_int,
        pts_int + np.column_stack([np.zeros(nx), np.zeros(nx), dz_p]),
        pts_int + np.column_stack([np.zeros(nx), np.zeros(nx), 2.0 * dz_p]),
    ], axis=1).astype(np.float32)
    wt_p = np.column_stack([-3.0 / (2.0 * dz_p), 4.0 / (2.0 * dz_p), -1.0 / (2.0 * dz_p)]).astype(np.float32)

    qid_int = np.arange(nx, dtype=np.uint32) + np.uint32(50_000)
    tel_m = eval_stencil_cv(
        prob_pri, st_m, wt_m, walks_int_stencil, mesh=mesh, spline=sp_u,
        query_ids=qid_int, seed=seed + 11, stream=6, backend=backend,
    )
    tel_p = eval_stencil_cv(
        prob_pri, st_p, wt_p, walks_int_stencil, mesh=mesh, spline=sp_u,
        query_ids=qid_int, seed=seed + 13, stream=6, backend=backend,
    )
    assert tel_m.bad_weights == 0 and tel_p.bad_weights == 0
    elapsed = time.perf_counter() - t0
    print(f"  [xz-slice] {name:16s} k1={k1:.4f} VR_2d={cf['vr_walk']:.0f}x ({elapsed:.1f}s)", flush=True)
    return {
        "u0": u0.astype(np.float32),
        "u1": u1.astype(np.float32),
        "u_int": u_all[:, idx_int].astype(np.float32),
        "qx0": qx0.astype(np.float32),
        "qz0": qz0.astype(np.float32),
        "qx1": qx1.astype(np.float32),
        "qz1": qz1.astype(np.float32),
        "inside": inside_all.astype(np.bool_),
        "params": pack_l4_params(scene, log_space=False),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Export Spot Robin x-z refraction slices")
    parser.add_argument("--metrics", type=Path, default=DATA_DIR / "metrics.json")
    parser.add_argument("--mesh-dir", type=Path, default=PACKAGE_DIR / "outputs" / "spot_robin_run" / "meshes")
    parser.add_argument("--out", type=Path, default=DEFAULT_XZ_OUT)
    parser.add_argument("--walks-2d", type=int, default=1024)
    parser.add_argument("--backend", choices=("metal", "cpu"), default="metal")
    args = parser.parse_args()

    if args.backend == "metal":
        print(f"[xz-slices] Metal GPU: {metal_device_info()}", flush=True)
    sc_gt = make_l4_gt_scene()
    sc_init = make_l4_init_scene()
    metrics = json.loads(args.metrics.read_text(encoding="utf-8"))

    x_coords = np.linspace(sc_gt.box_lo[0], sc_gt.box_hi[0], 96, dtype=np.float64)
    z0_coords = np.linspace(sc_gt.box_lo[2], sc_gt.z_int, 16, dtype=np.float64)
    z1_coords = np.linspace(sc_gt.z_int, sc_gt.box_hi[2], 80, dtype=np.float64)
    z_coords = np.concatenate([z0_coords[:-1], z1_coords])

    out_arrays: dict[str, np.ndarray] = {
        "x_coords": x_coords,
        "z0_coords": z0_coords,
        "z1_coords": z1_coords,
        "z_coords": z_coords,
        "z_int": np.array(sc_gt.z_int, dtype=np.float64),
    }
    bs = metrics["blind_scores"]
    rw_map = {e["label"]: e for e in bs["reswost_l4"]}
    cl_map = {e["label"]: e for e in bs["reswost_l4_ceiling"]}

    jobs = [
        ("init", sc_init, DEFAULT_INIT_SPHERE_OBJ),
        ("gt", sc_gt, DEFAULT_SPOT_ROBIN_OBJ),
    ]
    rw360_obj = args.mesh_dir / "reswost_l4_100.obj"
    if rw360_obj.exists():
        jobs.append(("reswost_360", scene_from_params_dict(rw_map["reswost_l4_100"]["scene_params"], sc_gt), rw360_obj))
    ceil_obj = args.mesh_dir / "reswost_l4_ceiling.obj"
    if ceil_obj.exists():
        ceil_entry = (
            cl_map.get("reswost_l4_ceiling")
            or cl_map.get("reswost_l4_ceiling_ceiling")
            or bs["reswost_l4_ceiling"][-1]
        )
        jobs.append(("reswost_ceiling", scene_from_params_dict(ceil_entry["scene_params"], sc_gt), ceil_obj))

    for idx, (pref, sc, obj_p) in enumerate(jobs):
        v, f = load_obj(obj_p)
        col = eval_xz_slice_column(
            pref, sc, v, f, x_coords, z0_coords, z1_coords,
            walks_2d=args.walks_2d, seed=910_000 + 100 * idx, backend=args.backend,
        )
        for k, arr in col.items():
            out_arrays[f"{pref}_{k}"] = arr

    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, **out_arrays)
    print(f"[xz-slices] Saved {len(out_arrays)} arrays -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
