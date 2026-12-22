"""Track 1 Equal-Wall-Clock 3D Moving-Dirichlet Spot Cow Benchmark (DiffWoS vs. DR.Walk).

Compares under equal wall-clock, identical initial sphere, tight anisotropic Robin box,
and identical remeshing & geometry guards:
  1. DiffWoS (Miller et al., SIGGRAPH Asia 2024)
  2. DR.Walk w/o prior (3-stream adjoint + zero-extra-walk curvature correction)
  3. DR.Walk + FVM prior (coarse cut-cell FVM prior + surface control variate)
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import time

import numpy as np

from .mesh_pipeline import (
    SpotMeshOptimizer,
    geometry_metrics,
    load_obj,
    load_spot_gt,
    make_initial_sphere,
    save_obj,
)
from .metal import sd_device_info
from .track1_dirichlet import (
    TRACK1_BOX_HALF,
    TRACK1_SAFE_HALF,
    estimate_diffwos,
    estimate_drwalk_dirichlet,
    eval_track1_blind_pde_mse,
    load_track1_target,
)

PACKAGE_DIR = Path(__file__).resolve().parent
DATA_DIR = PACKAGE_DIR / "data"
DEFAULT_OUT_DIR = PACKAGE_DIR.parent.parent / "outputs" / "track1_diffwos"

INIT_RADIUS: float = 0.145
INIT_SUBDIV: int = 3

REMESH_EVENTS = (
    (0.08, 0.0320, 3, 0.36),
    (0.18, 0.0260, 3, 0.34),
    (0.30, 0.0220, 3, 0.30),
    (0.44, 0.0195, 2, 0.26),
    (0.58, 0.0180, 2, 0.24),
    (0.72, 0.0172, 2, 0.22),
    (0.84, 0.0166, 2, 0.16),
)

FULL_CONFIGS = {
    "t1_diffwos": {
        "method": "t1_diffwos",
        "label": "DiffWoS (Miller '24)",
        "lr_init": 0.0080, "lr_min": 0.0003, "decay_start": 0.10,
        "stage_cuts": (0.22, 0.50, 0.78),
        "nw_stages": (384, 768, 1280, 2048),
        "lam_stages": (11.0, 8.0, 6.0, 4.8),
        "disp_stages": (0.0075, 0.0055, 0.0036, 0.0018),
        "seed_base": 110_000,
    },
    "t1_drwalk_no_prior": {
        "method": "t1_drwalk_no_prior",
        "label": "DR.Walk w/o prior",
        "lr_init": 0.0085, "lr_min": 0.0003, "decay_start": 0.10,
        "stage_cuts": (0.20, 0.48, 0.76),
        "walk_stages": (
            (512, 128, 256, 2048),
            (1024, 160, 320, 2048),
            (1536, 192, 384, 2048),
            (3072, 256, 512, 2560),
        ),
        "lam_stages": (9.2, 5.8, 3.8, 2.8),
        "disp_stages": (0.0076, 0.0055, 0.0036, 0.0019),
        "seed_base": 210_000,
    },
    "t1_drwalk_prior": {
        "method": "t1_drwalk_prior",
        "label": "DR.Walk + FVM prior",
        "lr_init": 0.0088, "lr_min": 0.00025, "decay_start": 0.10,
        "stage_cuts": (0.20, 0.45, 0.72),
        "fvm_grid_shape": (44, 26, 44),
        "walk_stages": (
            (224, 64, 160, 2048),
            (352, 96, 256, 2048),
            (512, 128, 384, 2560),
            (768, 160, 448, 2560),
        ),
        "lam_stages": (9.0, 5.2, 3.2, 2.25),
        "disp_stages": (0.0080, 0.0058, 0.0040, 0.0021),
        "seed_base": 310_000,
    },
}


def _stage_index(frac: float, cuts: tuple[float, float, float]) -> int:
    if frac < cuts[0]:
        return 0
    if frac < cuts[1]:
        return 1
    if frac < cuts[2]:
        return 2
    return 3


def schedule_params(
    frac: float,
    *,
    lr_init: float,
    lr_min: float,
    decay_start: float = 0.10,
    stage_cuts: tuple[float, float, float] = (0.25, 0.55, 0.80),
    lam_stages: tuple[float, float, float, float] = (9.0, 5.2, 3.2, 2.2),
    disp_stages: tuple[float, float, float, float] = (0.0085, 0.0065, 0.0045, 0.0025),
) -> tuple[float, float, float, int]:
    f = min(1.0, max(0.0, float(frac)))
    s_idx = _stage_index(f, stage_cuts)
    lam_ls = float(lam_stages[s_idx])
    max_disp = float(disp_stages[s_idx])
    if f <= decay_start:
        lr = float(lr_init)
    else:
        s = (f - decay_start) / max(1.0 - decay_start, 1e-12)
        lr = lr_min + 0.5 * (lr_init - lr_min) * (1.0 + math.cos(math.pi * s))
    return lam_ls, float(lr), max_disp, s_idx


def run_single_sculpt(
    run_key: str,
    grad_fn,
    *,
    budget_s: float,
    max_steps: int | None = None,
    lr_init: float,
    lr_min: float,
    decay_start: float = 0.10,
    stage_cuts: tuple[float, float, float] = (0.25, 0.55, 0.80),
    safe_half: tuple[float, float, float] = TRACK1_SAFE_HALF,
    seed_base: int,
    save_path: Path,
    lam_stages: tuple[float, float, float, float],
    disp_stages: tuple[float, float, float, float],
    remesh_events: tuple[tuple[float, float, int, float], ...] = REMESH_EVENTS,
    d_min_grad: float = 0.008,
    d_min_step: float = 0.006,
    betas: tuple[float, float] = (0.9, 0.999),
    backend: str = "metal",
) -> dict[str, object]:
    """Execute one wall-clock-capped (or fixed-step smoke) sculpting run."""
    v0, f0 = make_initial_sphere(subdivisions=INIT_SUBDIV, radius=INIT_RADIUS)
    lam0, lr0, _, _ = schedule_params(
        0.0, lr_init=lr_init, lr_min=lr_min, decay_start=decay_start,
        stage_cuts=stage_cuts, lam_stages=lam_stages, disp_stages=disp_stages,
    )
    opt = SpotMeshOptimizer(
        v0, f0, lam_ls=lam0, lr=lr0, betas=betas,
        safe_half=safe_half, d_min_grad=d_min_grad, d_min_step=d_min_step,
    )
    _ = grad_fn(opt.vertices, opt.faces, 0, 0.0, seed_base - 1)

    t_start = time.perf_counter()
    remesh_idx = 0
    remesh_log = []
    history = []
    step_dts = []
    step = 0

    while max_steps is None or step < max_steps:
        elapsed = time.perf_counter() - t_start
        if elapsed >= budget_s:
            break
        if len(step_dts) >= 4 and (budget_s - elapsed) < 1.05 * float(np.median(step_dts[-8:])):
            break

        frac = min(1.0, elapsed / max(budget_s, 1e-9))
        lam_ls, lr, max_disp, s_idx = schedule_params(
            frac, lr_init=lr_init, lr_min=lr_min, decay_start=decay_start,
            stage_cuts=stage_cuts, lam_stages=lam_stages, disp_stages=disp_stages,
        )
        opt.set_lambda(lam_ls)
        t_step = time.perf_counter()
        res = grad_fn(opt.vertices, opt.faces, step, frac, seed_base + step)
        scale = opt.step(res.grad_vertices, lr=lr, area_reg=0.0, max_disp=max_disp, backend=backend)
        step += 1

        elapsed_after = time.perf_counter() - t_start
        if remesh_idx < len(remesh_events) and (elapsed_after / max(budget_s, 1e-9)) >= remesh_events[remesh_idx][0]:
            _, l_tgt, n_it, rel_w = remesh_events[remesh_idx]
            rm = opt.remesh(l_tgt, n_iters=n_it, relax_weight=rel_w, backend=backend)
            rm["step"] = step
            rm["target_edge_len"] = l_tgt
            remesh_log.append(rm)
            remesh_idx += 1

        dt = time.perf_counter() - t_step
        step_dts.append(dt)
        if step == 1 or step % 20 == 0 or (max_steps is not None and step >= max_steps):
            history.append({
                "step": step,
                "wall_s": float(time.perf_counter() - t_start),
                "loss_est": float(res.loss_est),
                "grad_ms": float(1e3 * res.elapsed_s),
                "scale": float(scale),
                "n_verts": int(len(opt.vertices)),
                "n_faces": int(len(opt.faces)),
            })

    total_wall = time.perf_counter() - t_start
    save_obj(save_path, opt.vertices, opt.faces)
    return {
        "run_key": run_key,
        "mesh_path": str(save_path),
        "steps_completed": int(step),
        "wall_clock_s": float(total_wall),
        "budget_s": float(budget_s),
        "mean_step_ms": float(1e3 * total_wall / max(1, step)),
        "remesh_events": remesh_log,
        "history": history,
    }


def make_grad_fn(method: str, cfg: dict, u_ref: np.ndarray, warm_state: dict, *, backend: str = "metal"):
    cuts = tuple(cfg["stage_cuts"])
    if method == "t1_diffwos":
        nw_stages = tuple(cfg["nw_stages"])
        def _g(v, f, _st, frac, s):
            return estimate_diffwos(v, f, u_ref, N_wos=nw_stages[_stage_index(frac, cuts)], ell=0.002, seed=s, backend=backend)
        return _g
    if method == "t1_drwalk_no_prior":
        w_stages = tuple(cfg["walk_stages"])
        def _g(v, f, _st, frac, s):
            wb, wp, wa, qs = w_stages[_stage_index(frac, cuts)]
            return estimate_drwalk_dirichlet(
                v, f, u_ref, walks_box=wb, walks_pri=wp, walks_adj=wa, Q_surface=qs,
                use_fvm_prior=False, curvature_correction=True, ell=0.002, seed=s, backend=backend,
            )
        return _g
    if method == "t1_drwalk_prior":
        w_stages = tuple(cfg["walk_stages"])
        fvm_shape = tuple(cfg["fvm_grid_shape"])
        def _g(v, f, _st, frac, s):
            wb, wp, wa, qs = w_stages[_stage_index(frac, cuts)]
            return estimate_drwalk_dirichlet(
                v, f, u_ref, walks_box=wb, walks_pri=wp, walks_adj=wa, Q_surface=qs,
                use_fvm_prior=True, fvm_grid_shape=fvm_shape, curvature_correction=True,
                surface_control=True, ell=0.002, seed=s, warm_state=warm_state, backend=backend,
            )
        return _g
    raise ValueError(f"Unknown method: {method}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Track 1 3D Moving-Dirichlet Spot Cow Benchmark")
    parser.add_argument("--mode", choices=["smoke", "full"], default="smoke")
    parser.add_argument("--budget", type=float, default=600.0)
    parser.add_argument("--only", type=str, default="")
    parser.add_argument("--blind-walks", type=int, default=8192)
    parser.add_argument("--backend", choices=["metal", "cpu"], default="metal")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    mesh_dir = out_dir / "meshes"
    mesh_dir.mkdir(parents=True, exist_ok=True)
    only = {s.strip() for s in args.only.split(",") if s.strip()}

    dev = sd_device_info() if args.backend == "metal" else "CPU"
    print(f"[track1_diffwos] Backend: {dev}", flush=True)
    gt_v, gt_f = load_spot_gt()
    init_v, init_f = make_initial_sphere(subdivisions=INIT_SUBDIV, radius=INIT_RADIUS)
    u_ref = load_track1_target(DATA_DIR / "dirichlet_target.npz", gt_v, gt_f, backend=args.backend)

    if args.mode == "smoke":
        smoke_results = {}
        smoke_cfgs = {
            "t1_diffwos": {**FULL_CONFIGS["t1_diffwos"], "nw_stages": (16, 16, 16, 16)},
            "t1_drwalk_no_prior": {**FULL_CONFIGS["t1_drwalk_no_prior"], "walk_stages": ((16, 16, 16, 128),) * 4},
            "t1_drwalk_prior": {**FULL_CONFIGS["t1_drwalk_prior"], "fvm_grid_shape": (20, 14, 20), "walk_stages": ((16, 16, 16, 128),) * 4},
        }
        for rkey, cfg in smoke_cfgs.items():
            if only and rkey not in only:
                continue
            warm: dict[str, np.ndarray] = {}
            gfn = make_grad_fn(rkey, cfg, u_ref, warm, backend=args.backend)
            mpath = mesh_dir / f"{rkey}_smoke.obj"
            rec = run_single_sculpt(
                rkey, gfn, budget_s=30.0, max_steps=1,
                lr_init=cfg["lr_init"], lr_min=cfg["lr_min"], decay_start=cfg["decay_start"],
                stage_cuts=cfg["stage_cuts"], safe_half=TRACK1_SAFE_HALF, seed_base=cfg["seed_base"],
                save_path=mpath, lam_stages=cfg["lam_stages"], disp_stages=cfg["disp_stages"],
                remesh_events=(), backend=args.backend,
            )
            vf, ff = load_obj(mpath)
            smoke_results[rkey] = {**rec, "geometry": geometry_metrics(vf, ff, gt_v, gt_f, iou_res=32, backend=args.backend)}
            print(f"  [smoke {rkey}] loss={rec['history'][-1]['loss_est']:.3e} watertight={smoke_results[rkey]['geometry']['watertight']}", flush=True)
        out_path = out_dir / "track1_smoke.json"
        out_path.write_text(json.dumps(smoke_results, indent=2) + "\n", encoding="utf-8")
        print(f"[track1_diffwos] Smoke benchmark complete -> {out_path}", flush=True)
        return

    report: dict[str, object] = {
        "device": dev,
        "budget_s": float(args.budget),
        "blind_walks_t1": int(args.blind_walks),
        "track1_setup": {
            "box_half": list(TRACK1_BOX_HALF),
            "safe_half": list(TRACK1_SAFE_HALF),
            "k": 1.0, "sigma": 4.0, "h_box": 4.0, "g_D": 1.0, "face_res": 24,
        },
        "track1_dirichlet": {},
    }
    init_b1 = eval_track1_blind_pde_mse(init_v, init_f, u_ref, walks_per_cell=args.blind_walks, seed=992_000, backend=args.backend)
    init_g1 = geometry_metrics(init_v, init_f, gt_v, gt_f, backend=args.backend)
    report["track1_dirichlet"]["initial"] = {**init_b1, **init_g1}

    out_path = out_dir / "spot_sculpt_results.json"
    for rkey in ("t1_diffwos", "t1_drwalk_no_prior", "t1_drwalk_prior"):
        if only and rkey not in only:
            continue
        cfg = FULL_CONFIGS[rkey]
        warm = {}
        gfn = make_grad_fn(rkey, cfg, u_ref, warm, backend=args.backend)
        mpath = mesh_dir / f"{rkey}_final.obj"
        rec = run_single_sculpt(
            rkey, gfn, budget_s=args.budget,
            lr_init=cfg["lr_init"], lr_min=cfg["lr_min"], decay_start=cfg["decay_start"],
            stage_cuts=cfg["stage_cuts"], safe_half=TRACK1_SAFE_HALF, seed_base=cfg["seed_base"],
            save_path=mpath, lam_stages=cfg["lam_stages"], disp_stages=cfg["disp_stages"],
            remesh_events=REMESH_EVENTS, backend=args.backend,
        )
        vf, ff = load_obj(mpath)
        rec["label"] = cfg["label"]
        rec["blind_eval"] = eval_track1_blind_pde_mse(
            vf, ff, u_ref, walks_per_cell=args.blind_walks, seed=992_100 + cfg["seed_base"], backend=args.backend,
        )
        rec["geometry"] = geometry_metrics(vf, ff, gt_v, gt_f, backend=args.backend)
        report["track1_dirichlet"][rkey] = rec
        out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"[track1_diffwos] Saved full report -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
