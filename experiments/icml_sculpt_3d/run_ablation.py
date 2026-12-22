#!/usr/bin/env python3
"""16-Repeat 3D Dual-Channel Control-Variate Ablation on Frozen States (Tab. 3, App. D.1).

Compares 9 matched-offset control configurations on frozen states ``000`` (initial spheres)
and ``050`` (mid-trajectory) of the 3D four-physics sculpting scene:
  1. raw          : Uncontrolled scalar adjoint (no CV)
  2. fno_box      : 3D FNO control on outer box observation only
  3. fno_surface  : 3D FNO control on surface primal only
  4. fno_primal   : 3D FNO control on primal (box + surface) only
  5. fno_adjoint  : 3D FNO control on adjoint only
  6. fno_fixed    : 3D FNO joint primal + adjoint with fixed beta = 1.0
  7. fno_dual     : 3D FNO joint primal + adjoint with cross-fitted beta
  8. unet_dual    : OOD 3D ResUNet joint primal + adjoint
  9. fvm_dual     : Coarse 108x18x36 FVM joint primal + adjoint
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import time

import numpy as np
import torch

from drwalk.metal import build_scene_lbvhs, metal_device_info

from . import CHECKPOINTS_DIR, CONFIGS_DIR, EXPERIMENT_DIR
from .adjoint import (
    AdjointSeeds,
    CVPolicy,
    compute_four_physics_gradients,
    compute_unbiased_box_loss,
)
from .checkpoints.setup_checkpoints import resolve_checkpoint
from .models import CoarseFVMOperator, FNO3DPrior, ResUNet3DPrior
from .scene import (
    FourPhysicsScene,
    LETTER_NAMES,
    load_init_meshes,
    load_mid_state_meshes,
    load_reference_observations,
)

METHODS: dict[str, tuple[str, CVPolicy]] = {
    "raw": ("none", CVPolicy(box=False, primal=False, adjoint=False)),
    "fno_box": ("fno", CVPolicy(primal=False, adjoint=False)),
    "fno_surface": ("fno", CVPolicy(box=False, adjoint=False)),
    "fno_primal": ("fno", CVPolicy(adjoint=False)),
    "fno_adjoint": ("fno", CVPolicy(box=False, primal=False)),
    "fno_fixed": ("fno", CVPolicy(fixed_beta=1.0)),
    "fno_dual": ("fno", CVPolicy()),
    "unet_dual": ("unet", CVPolicy()),
    "fvm_dual": ("fvm", CVPolicy()),
}


def _trace_and_boot(x: np.ndarray, counts: np.ndarray) -> tuple[float, np.ndarray]:
    mat = x.reshape(len(x), -1).astype(np.float64)
    n = len(mat)
    centered = mat - mat.mean(axis=0, keepdims=True)
    gram = centered @ centered.T
    trace = float(np.trace(gram) / (n - 1))
    draws = ((counts @ np.diag(gram)) - np.einsum("ij,ij->i", counts @ gram, counts) / n) / (n - 1)
    return trace, draws


def _analyze_blocks(
    arr: dict[str, np.ndarray],
    times: dict[str, np.ndarray],
    vert_counts: dict[str, int],
    *,
    boot_seed: int,
    n_boot: int = 10_000,
) -> dict[str, dict[str, dict[str, object]]]:
    n = len(arr["raw"])
    rng = np.random.default_rng(boot_seed)
    idx = rng.integers(n, size=(n_boot, n))
    counts = np.vstack([np.bincount(row, minlength=n) for row in idx]).astype(np.float64)
    edges = np.cumsum([0] + [vert_counts[k] * 3 for k in LETTER_NAMES])

    blocks = [("joint", slice(None))] + [(k, slice(edges[i], edges[i + 1])) for i, k in enumerate(LETTER_NAMES)]
    out: dict[str, dict[str, dict[str, object]]] = {}
    for bname, cols in blocks:
        raw = arr["raw"][:, cols]
        base_tr, bt_base = _trace_and_boot(raw, counts)
        t0 = times["raw"]
        b_out: dict[str, dict[str, object]] = {}
        for mname, x_full in arr.items():
            x = x_full[:, cols]
            tr, bt = _trace_and_boot(x, counts)
            tm = times[mname]
            valid = (bt_base > 0.0) & (bt > 0.0)
            boot_gain = bt_base[valid] / bt[valid]
            boot_eff = boot_gain * ((counts @ t0)[valid] / (counts @ tm)[valid])
            b_out[mname] = {
                "variance_trace": float(tr),
                "variance_over_raw": float(tr / base_tr),
                "variance_gain": float(base_tr / tr),
                "variance_gain_ci95": np.quantile(boot_gain, [0.025, 0.975]).tolist(),
                "active_s_mean": float(tm.mean()),
                "active_s_median": float(np.median(tm)),
                "cost_adjusted_gain": float((base_tr * t0.mean()) / (tr * tm.mean())),
                "cost_adjusted_ci95": np.quantile(boot_eff, [0.025, 0.975]).tolist(),
            }
        out[bname] = b_out
    return out


def _measure_one(
    method_name: str,
    scene: FourPhysicsScene,
    u_ref: np.ndarray,
    meshes: dict[str, tuple[np.ndarray, np.ndarray]],
    models: dict[str, object],
    *,
    grid_shape: tuple[int, int, int],
    beta_cap: float,
    slot_src_mult: int,
    walks_surface: dict[str, int],
    stencil: dict[str, float | int],
    base_seed: int,
    surface_seed: int,
    n_faces: int,
    walks_box: int,
    backend: str,
) -> tuple[np.ndarray, dict[str, float | int]]:
    family, policy = METHODS[method_name]
    seeds = AdjointSeeds((base_seed + 1, 0), (base_seed + 2, 1), (base_seed + 3, 2))
    face_rng = np.random.default_rng(surface_seed)
    if backend == "metal" and torch.backends.mps.is_available():
        torch.mps.synchronize()
    t0 = time.perf_counter()

    solid, src, lvs = build_scene_lbvhs(scene, meshes)
    t_bvh = time.perf_counter()

    op = sp_u = sp_lam = sdfs = None
    if family == "fvm":
        op = CoarseFVMOperator(scene, meshes=lvs, grid_shape=grid_shape, solver="cg", backend=backend)
        sp_u, *_ = op.solve_primal(rtol=1e-6)
    elif policy.box or policy.primal:
        sp_u, _, pt = models[family].predict_primal_spline(scene, lvs, alpha_pri=0.0, backend=backend)
        sdfs = pt["cached_sdfs"]
    t_pri = time.perf_counter()

    kw = dict(
        solid_mesh=solid,
        src_mesh=src,
        policy=policy,
        seeds=seeds,
        beta_max=beta_cap,
        backend=backend,
        use_cv=(family != "none"),
    )
    box = compute_unbiased_box_loss(
        scene,
        u_ref,
        walks_box=walks_box,
        slot_src_mult=slot_src_mult,
        sp_u=sp_u if policy.box else None,
        **kw,
    )
    t_box = time.perf_counter()

    if family == "fvm":
        sp_lam, *_ = op.solve_adjoint(box["e_box"], rtol=1e-6)
    elif policy.adjoint:
        sp_lam, _, _ = models[family].predict_adjoint_spline(
            scene, lvs, box["e_box"], alpha_adj=0.0, cached_sdfs=sdfs, backend=backend
        )
    t_adj = time.perf_counter()

    g = compute_four_physics_gradients(
        scene,
        box["e_box"],
        meshes=meshes,
        sp_u=sp_u if policy.primal else None,
        sp_lam=sp_lam,
        batch_faces=({k: n_faces for k in LETTER_NAMES} if n_faces > 0 else None),
        rng=face_rng,
        **kw,
        **stencil,
        **walks_surface,
    )
    flat = np.concatenate([g["grads"][k].ravel() for k in LETTER_NAMES])
    if backend == "metal" and torch.backends.mps.is_available():
        torch.mps.synchronize()
    t_end = time.perf_counter()

    bad = int(box["bad_weights"] + g["bad_weights"])
    trunc = int(box["truncations"] + g["truncations"])
    inv = int(g["M"]["invalid_samples"])
    if bad or trunc or inv or not np.isfinite(flat).all():
        raise RuntimeError(f"Invalid gradient in {method_name}: bad={bad}, trunc={trunc}, inv={inv}")

    rec = {
        "bvh_s": float(t_bvh - t0),
        "primal_s": float(t_pri - t_bvh),
        "box_s": float(t_box - t_pri),
        "adjoint_s": float(t_adj - t_box),
        "gradient_s": float(t_end - t_adj),
        "wall_s": float(t_end - t0),
        "box_beta": float(box["beta_mean"]),
        "bad_weights": bad,
        "truncations": trunc,
        "invalid_samples": inv,
    }
    return flat, rec


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, default=CONFIGS_DIR / "channel_ablation.json")
    ap.add_argument("--repeats", type=int, default=None)
    ap.add_argument("--faces", type=int, default=None)
    ap.add_argument("--walks-box", type=int, default=None)
    ap.add_argument("--states", nargs="+", default=None, choices=("000", "050"))
    ap.add_argument("--arms", type=str, default="all", help="Comma-separated arms or 'all'")
    ap.add_argument("--ckpt-dir", type=Path, default=CHECKPOINTS_DIR)
    ap.add_argument("--backend", type=str, default="metal", choices=("metal", "cpu"))
    ap.add_argument("--out", type=Path, default=EXPERIMENT_DIR / "outputs" / "ablation" / "channel_ablation_summary.json")
    args = ap.parse_args()

    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    repeats = int(cfg["repeats"] if args.repeats is None else args.repeats)
    n_faces = int(cfg["faces_per_block"] if args.faces is None else args.faces)
    walks_box = int(cfg["walks_box"] if args.walks_box is None else args.walks_box)
    states = list(cfg["states"] if args.states is None else args.states)
    grid_shape = tuple(int(v) for v in cfg["grid_shape"])
    beta_cap = float(cfg["beta_max"])
    slot_src_mult = int(cfg["slot_src_mult"])
    walks_surface = {k: int(v) for k, v in cfg["walks_surface"].items()}
    stencil = {
        "ell_dir": float(cfg["stencil"]["ell_dir"]),
        "quad_order_dir": int(cfg["stencil"]["quad_order_dir"]),
        "delta_n_s": float(cfg["stencil"]["delta_n_s"]),
        "delta_tan": float(cfg["stencil"]["delta_tan"]),
    }

    if args.arms.strip().lower() == "all":
        active_arms = list(METHODS.keys())
    else:
        active_arms = [a.strip() for a in args.arms.split(",") if a.strip()]
        if "raw" not in active_arms:
            active_arms = ["raw"] + active_arms

    torch.set_num_threads(1)
    torch_dev = "mps" if (args.backend == "metal" and torch.backends.mps.is_available()) else "cpu"

    t_start = time.perf_counter()
    scene = FourPhysicsScene()
    u_ref = np.asarray(load_reference_observations()["u_ref"], dtype=np.float64).ravel()

    meshes_by_state: dict[str, dict[str, tuple[np.ndarray, np.ndarray]]] = {}
    state_meta: dict[str, dict[str, object]] = {}
    for tag in states:
        meshes = load_init_meshes(scene) if tag == "000" else load_mid_state_meshes()
        meshes_by_state[tag] = meshes
        state_meta[tag] = {
            "surface_seed": 7_042_410 + int(tag),
            "vertices": {k: int(len(v)) for k, (v, _) in meshes.items()},
            "faces": {k: int(len(f)) for k, (_, f) in meshes.items()},
        }

    models: dict[str, object] = {}
    if any(METHODS[a][0] == "fno" for a in active_arms):
        p_fno = resolve_checkpoint(args.ckpt_dir, "primal_fno.pt")
        a_fno = resolve_checkpoint(args.ckpt_dir, "adjoint_fno.pt")
        if p_fno is None or a_fno is None:
            raise FileNotFoundError(f"Missing FNO checkpoints in {args.ckpt_dir}")
        models["fno"] = FNO3DPrior(scene, p_fno, a_fno, device=torch_dev, grid_shape=grid_shape)
    if any(METHODS[a][0] == "unet" for a in active_arms):
        p_res = resolve_checkpoint(args.ckpt_dir, "primal_resunet.pt")
        a_res = resolve_checkpoint(args.ckpt_dir, "adjoint_resunet.pt")
        if p_res is None or a_res is None:
            raise FileNotFoundError(f"Missing ResUNet checkpoints in {args.ckpt_dir}")
        models["unet"] = ResUNet3DPrior(scene, p_res, a_res, device=torch_dev, grid_shape=grid_shape)

    common_kw = dict(
        grid_shape=grid_shape,
        beta_cap=beta_cap,
        slot_src_mult=slot_src_mult,
        walks_surface=walks_surface,
        stencil=stencil,
        n_faces=n_faces,
        walks_box=walks_box,
        backend=args.backend,
    )

    print("=== Warmup ===", flush=True)
    for j, mname in enumerate([a for a in ("raw", "fno_dual", "unet_dual", "fvm_dual") if a in active_arms]):
        _, rec = _measure_one(
            mname, scene, u_ref, meshes_by_state[states[0]], models,
            base_seed=80_009_120 + j * 10,
            surface_seed=int(state_meta[states[0]]["surface_seed"]),
            **common_kw,
        )
        print(f"  warmup {mname:12s}: {rec['wall_s']:.3f}s", flush=True)

    print(f"\n=== Protocol 1: Fixed Surface Quadrature ({len(active_arms)} arms x {repeats} repeats) ===", flush=True)
    fixed_results: dict[str, object] = {}
    for tag in states:
        arr_map: dict[str, list[np.ndarray]] = {m: [] for m in active_arms}
        time_map: dict[str, list[float]] = {m: [] for m in active_arms}
        for rep in range(repeats):
            seed = 7_382_400 + int(tag) * 100_000 + rep * 10
            order = np.random.default_rng(seed + 9).permutation(active_arms).tolist()
            t_rep0 = time.perf_counter()
            for mname in order:
                flat, rec = _measure_one(
                    mname, scene, u_ref, meshes_by_state[tag], models,
                    base_seed=seed,
                    surface_seed=int(state_meta[tag]["surface_seed"]),
                    **common_kw,
                )
                arr_map[mname].append(flat)
                time_map[mname].append(float(rec["wall_s"]))
            if "fno_surface" in arr_map:
                src_end = int(state_meta[tag]["vertices"]["I"]) * 3
                np.testing.assert_array_equal(arr_map["raw"][-1][:src_end], arr_map["fno_surface"][-1][:src_end])
            print(f"  [fixed state={tag}] rep {rep+1:2d}/{repeats} ({time.perf_counter()-t_rep0:.2f}s)", flush=True)

        arr_np = {m: np.stack(v) for m, v in arr_map.items()}
        times_np = {m: np.asarray(v, dtype=np.float64) for m, v in time_map.items()}
        blocks = _analyze_blocks(arr_np, times_np, state_meta[tag]["vertices"], boot_seed=6_426_901 + int(tag))
        fixed_results[tag] = {"meta": state_meta[tag], "blocks": blocks}
        print(f"  --- Fixed state={tag} joint summary ---", flush=True)
        for mname in active_arms:
            s = blocks["joint"][mname]
            lo, hi = s["variance_gain_ci95"]
            print(
                f"    {mname:13s} | {s['active_s_mean']:.3f}s | VR={s['variance_gain']:7.2f}x "
                f"[{lo:6.2f}, {hi:6.2f}] | VR*T={s['cost_adjusted_gain']:7.2f}x",
                flush=True,
            )

    resampled_results: dict[str, object] = {}
    if "fno_dual" in active_arms:
        print(f"\n=== Protocol 2: Resampled Surface Quadrature (raw vs fno_dual x {repeats} repeats) ===", flush=True)
        pair_keys = ("raw", "fno_dual")
        for tag in states:
            arr_map = {m: [] for m in pair_keys}
            time_map = {m: [] for m in pair_keys}
            for rep in range(repeats):
                seed = 59_331_800 + int(tag) * 100_000 + rep * 10
                surface_seed = seed + 5
                order = np.random.default_rng(seed + 9).permutation(list(pair_keys)).tolist()
                for mname in order:
                    flat, rec = _measure_one(
                        mname, scene, u_ref, meshes_by_state[tag], models,
                        base_seed=seed, surface_seed=surface_seed, **common_kw,
                    )
                    arr_map[mname].append(flat)
                    time_map[mname].append(float(rec["wall_s"]))
            arr_np = {m: np.stack(v) for m, v in arr_map.items()}
            times_np = {m: np.asarray(v, dtype=np.float64) for m, v in time_map.items()}
            blocks = _analyze_blocks(arr_np, times_np, state_meta[tag]["vertices"], boot_seed=9_426_901 + int(tag))
            raw_joint = blocks["joint"]["raw"]["variance_trace"]
            raw_shares = {k: float(blocks[k]["raw"]["variance_trace"] / raw_joint) for k in LETTER_NAMES}
            resampled_results[tag] = {"meta": state_meta[tag], "raw_variance_shares": raw_shares, "blocks": blocks}
            s = blocks["joint"]["fno_dual"]
            lo, hi = s["variance_gain_ci95"]
            print(
                f"  [resampled state={tag}] Joint VR={s['variance_gain']:.2f}x [{lo:.2f}, {hi:.2f}] "
                f"(VR*T={s['cost_adjusted_gain']:.2f}x)",
                flush=True,
            )

    payload = {
        "device": metal_device_info() if args.backend == "metal" else "CPU",
        "repeats": repeats,
        "faces_per_block": n_faces,
        "walks_box": walks_box,
        "walks_surface": walks_surface,
        "stencil": stencil,
        "methods": {k: {"prior": METHODS[k][0], **asdict(METHODS[k][1])} for k in active_arms},
        "elapsed_s": float(time.perf_counter() - t_start),
        "fixed_quadrature": fixed_results,
        "resampled_quadrature": resampled_results,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(args.out)
    print(f"\nSaved channel ablation summary -> {args.out} ({payload['elapsed_s']:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
