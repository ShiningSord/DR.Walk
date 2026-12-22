"""Track 2 Head-to-Head Optimization Benchmark (v3): DWoSt (Yu '25) vs. DR.Walk Eq. (14).

Runs TWO strictly equal-engine, equal-wall-clock benchmarks using the exact budgets audited
in `run_fd_audit.py` (`results/track2_fish_fd_audit.json`):

  1. Track 2A (Exact DWoSt Fig. 12 Home Turf, 3-DOF: tx, ty, scale):
     - Initial (+0.20, +0.20, 0.71x), target (0, 0, 1.0x), single dipolar g_D = cos(theta),
       19 interior ring probes at r = 0.80, 200 iterations at matched ~1,000 ms/step budget.
     - 5 independent seeds per method -> reports median + Q25/Q75 IQR curves & final metrics.
     - Fair per-method tuned Adam (lr, beta1, beta2, cosine floor) so EVERY method achieves
       its own best paper-aligned convergence (zero strawmanning).

  2. Track 2B (Multi-DOF Free-Form Fish Sculpting, 21-DOF K=10 polar Fourier):
     - Initial circle (r = 0.24) -> canonical Fig. 12 fish, 2 orthogonal dipolar illuminations
       (cos(theta), sin(theta)), 19 tight interior probes at r = 0.46.
     - Strictly equal 180 s wall-clock cap per run, 3 independent seeds per method.
     - Shared Sobolev-weighted Adam preconditioning with fair per-method tuned (lr, alpha_sob, beta2).

Saves verified trajectories, contours, and summary tables to `results/track2_fish_opt.json`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter
import numpy as np

from .bem_reference import solve_bem_2d
from .engine import step_drwalk_mfs_prior, step_drwalk_no_prior, step_dwost
from .fish_geometry import (
    FISH_K,
    TARGET_FISH_COEFFS,
    build_fish_3dof,
    build_fish_fourier,
    clamp_polar_coeffs,
    contour_metrics_2d,
    init_circle_coeffs,
    ring_probes,
)
from .run_fd_audit import BUDGET_2A, BUDGET_2B, N_SEG_OPT

_DIR = Path(__file__).resolve().parent
RESULTS_DIR = _DIR.parent.parent / "outputs" / "track2_dwost_fish"

# Fair per-method tuned Adam schedules (from dedicated independent tuning sweeps)
OPT_2A = {
    "dwost":           dict(lr_init=0.020, beta1=0.86, beta2=0.93, fmin=0.04),
    "drwalk_no_prior": dict(lr_init=0.030, beta1=0.90, beta2=0.98, fmin=0.015),
    "drwalk_prior":    dict(lr_init=0.045, beta1=0.90, beta2=0.98, fmin=0.010),
}

OPT_2B = {
    "dwost":           dict(lr_init=0.0085, alpha_start=2.0, alpha_end=0.28, beta1=0.88, beta2=0.93, fmin=0.04),
    "drwalk_no_prior": dict(lr_init=0.0090, alpha_start=1.6, alpha_end=0.14, beta1=0.88, beta2=0.95, fmin=0.02),
    "drwalk_prior":    dict(lr_init=0.0095, alpha_start=1.4, alpha_end=0.08, beta1=0.86, beta2=0.95, fmin=0.015),
}


def _eval_bem_loss(contour, probes: np.ndarray, u_target: np.ndarray, dir_vecs: list[tuple[float, float]]) -> float:
    tot = 0.0
    for m, dv in enumerate(dir_vecs):
        u_m = solve_bem_2d(contour, dv, n_outer=128).eval_u(probes)
        diff = u_m - u_target[m]
        tot += 0.5 * float(np.dot(diff, diff))
    return tot


def run_track2a_3dof(n_seeds: int = 5, n_iter: int = 200) -> dict:
    """Run 5-seed Track 2A (3-DOF exact DWoSt Fig. 12 benchmark)."""
    print(f"\n================ TRACK 2A: 3-DOF FIG. 12 ({n_seeds} seeds x {n_iter} iters) ================", flush=True)
    probes = ring_probes(19, 0.80)
    dir_vecs = [(1.0, 0.0)]
    c_tgt = build_fish_3dof(0.0, 0.0, 1.0, n_seg=256)
    u_tgt = solve_bem_2d(c_tgt, dir_vecs[0], n_outer=128).eval_u(probes)[None, :]
    p_init = np.array([0.20, 0.20, 0.71], dtype=np.float64)
    p_tgt = np.array([0.0, 0.0, 1.0], dtype=np.float64)

    c_init_hi = build_fish_3dof(float(p_init[0]), float(p_init[1]), float(p_init[2]), n_seg=192)
    init_loss = _eval_bem_loss(c_init_hi, probes, u_tgt, dir_vecs)
    init_err = float(np.linalg.norm(p_init - p_tgt))
    init_m = contour_metrics_2d(c_init_hi.pts, c_tgt.pts)
    print(f"Initial (+0.20, +0.20, 0.71x): true BEM loss = {init_loss:.4e}, err = {init_err:.4f}, IoU = {init_m['iou_2d']:.4f}", flush=True)

    eval_iters = sorted(set([0, 1, 2, 4, 6, 8, 10, 15, 20] + list(range(25, n_iter + 1, 5)) + [n_iter]))
    eval_set = set(eval_iters)

    methods_out = {}
    for method, title in [
        ("dwost", "DWoSt (Yu '25)"),
        ("drwalk_no_prior", "DR.Walk w/o prior (Eq. 14)"),
        ("drwalk_prior", "DR.Walk + Prior"),
    ]:
        opt_cfg = OPT_2A[method]
        lr_init = opt_cfg["lr_init"]
        b1, b2, fmin = opt_cfg["beta1"], opt_cfg["beta2"], opt_cfg["fmin"]
        seed_runs = []
        for s_idx in range(n_seeds):
            p = p_init.copy()
            m_a = np.zeros(3, dtype=np.float64)
            v_a = np.zeros(3, dtype=np.float64)
            hist_it = [0]
            hist_t = [0.0]
            hist_loss = [init_loss]
            hist_err = [init_err]
            hist_params = [p.tolist()]

            t_opt_accum = 0.0
            for it in range(1, n_iter + 1):
                t_step0 = perf_counter()
                con = build_fish_3dof(float(p[0]), float(p[1]), float(p[2]), n_seg=N_SEG_OPT)
                seed_val = 400000 + 50021 * s_idx + 997 * it
                if method == "dwost":
                    g, _ = step_dwost(con, probes, u_tgt, dir_vecs, seed=seed_val, **BUDGET_2A["dwost"])
                elif method == "drwalk_no_prior":
                    g, _ = step_drwalk_no_prior(con, probes, u_tgt, dir_vecs, seed=seed_val, **BUDGET_2A["drwalk_no_prior"])
                else:
                    g, _ = step_drwalk_mfs_prior(con, probes, u_tgt, dir_vecs, seed=seed_val, **BUDGET_2A["drwalk_prior"])

                m_a = b1 * m_a + (1.0 - b1) * g
                v_a = b2 * v_a + (1.0 - b2) * g * g
                lr = lr_init * (fmin + (1.0 - fmin) * 0.5 * (1.0 + np.cos(np.pi * (it - 1) / n_iter)))
                p = p - lr * (m_a / (1.0 - b1 ** it)) / (np.sqrt(v_a / (1.0 - b2 ** it)) + 1e-8)
                p[0] = float(np.clip(p[0], -0.35, 0.35))
                p[1] = float(np.clip(p[1], -0.35, 0.35))
                p[2] = float(np.clip(p[2], 0.35, 1.35))
                t_opt_accum += perf_counter() - t_step0

                if it in eval_set:
                    c_ev = build_fish_3dof(float(p[0]), float(p[1]), float(p[2]), n_seg=192)
                    loss_ev = _eval_bem_loss(c_ev, probes, u_tgt, dir_vecs)
                    err_ev = float(np.linalg.norm(p - p_tgt))
                    hist_it.append(it)
                    hist_t.append(t_opt_accum)
                    hist_loss.append(loss_ev)
                    hist_err.append(err_ev)
                    hist_params.append(p.tolist())

            c_fin = build_fish_3dof(float(p[0]), float(p[1]), float(p[2]), n_seg=256)
            fin_m = contour_metrics_2d(c_fin.pts, c_tgt.pts)
            fin_loss = hist_loss[-1]
            fin_err = hist_err[-1]
            print(
                f"  [2A {title:26s} seed {s_idx}] wall={t_opt_accum:5.1f}s ({t_opt_accum/n_iter*1e3:5.1f} ms/it) | "
                f"p=({p[0]:+.4f},{p[1]:+.4f},{p[2]:.4f}) | err={fin_err:.4f} | IoU={fin_m['iou_2d']:.4f} | loss={fin_loss:.3e}",
                flush=True,
            )
            seed_runs.append({
                "seed_idx": s_idx,
                "wall_s": float(t_opt_accum),
                "ms_per_step": float(t_opt_accum / n_iter * 1e3),
                "final_params": p.tolist(),
                "final_param_err": fin_err,
                "final_bem_loss": fin_loss,
                "final_metrics": fin_m,
                "final_contour_xy": c_fin.pts.tolist(),
                "hist_iter": hist_it,
                "hist_time_s": hist_t,
                "hist_loss": hist_loss,
                "hist_param_err": hist_err,
                "hist_params": hist_params,
            })

        # Aggregate 5-seed median / IQR / mean
        loss_mat = np.array([r["hist_loss"] for r in seed_runs], dtype=np.float64)
        err_mat = np.array([r["hist_param_err"] for r in seed_runs], dtype=np.float64)
        time_mat = np.array([r["hist_time_s"] for r in seed_runs], dtype=np.float64)
        fin_losses = np.array([r["final_bem_loss"] for r in seed_runs])
        fin_errs = np.array([r["final_param_err"] for r in seed_runs])
        fin_ious = np.array([r["final_metrics"]["iou_2d"] for r in seed_runs])
        fin_cds = np.array([r["final_metrics"]["chamfer_l1"] for r in seed_runs])
        walls = np.array([r["wall_s"] for r in seed_runs])
        med_seed_idx = int(np.argsort(fin_losses)[len(fin_losses) // 2])

        methods_out[method] = {
            "title": title,
            "lr_init": lr_init,
            "opt_cfg": opt_cfg,
            "budget": BUDGET_2A[method],
            "n_iter": n_iter,
            "n_seeds": n_seeds,
            "median_seed_idx": med_seed_idx,
            "wall_s_mean": float(np.mean(walls)),
            "ms_per_step_mean": float(np.mean(walls) / n_iter * 1e3),
            "final_bem_loss_median": float(np.median(fin_losses)),
            "final_bem_loss_q25": float(np.percentile(fin_losses, 25)),
            "final_bem_loss_q75": float(np.percentile(fin_losses, 75)),
            "final_param_err_median": float(np.median(fin_errs)),
            "final_param_err_q25": float(np.percentile(fin_errs, 25)),
            "final_param_err_q75": float(np.percentile(fin_errs, 75)),
            "final_iou_median": float(np.median(fin_ious)),
            "final_chamfer_median": float(np.median(fin_cds)),
            "hist_iter": eval_iters,
            "hist_time_s_mean": np.mean(time_mat, axis=0).tolist(),
            "hist_loss_median": np.median(loss_mat, axis=0).tolist(),
            "hist_loss_q25": np.percentile(loss_mat, 25, axis=0).tolist(),
            "hist_loss_q75": np.percentile(loss_mat, 75, axis=0).tolist(),
            "hist_err_median": np.median(err_mat, axis=0).tolist(),
            "hist_err_q25": np.percentile(err_mat, 25, axis=0).tolist(),
            "hist_err_q75": np.percentile(err_mat, 75, axis=0).tolist(),
            "seeds": seed_runs,
        }
        print(
            f"  >>> SUMMARY 2A {title:26s}: wall={np.mean(walls):.1f}s | "
            f"med err={np.median(fin_errs):.4f} [{np.percentile(fin_errs,25):.4f},{np.percentile(fin_errs,75):.4f}] | "
            f"med IoU={np.median(fin_ious):.4f} | med loss={np.median(fin_losses):.3e}",
            flush=True,
        )

    return {
        "n_probes": 19,
        "probe_radius": 0.80,
        "probes_xy": probes.tolist(),
        "init_params": p_init.tolist(),
        "target_params": p_tgt.tolist(),
        "init_bem_loss": init_loss,
        "init_param_err": init_err,
        "init_metrics": init_m,
        "init_contour_xy": c_init_hi.pts.tolist(),
        "target_contour_xy": c_tgt.pts.tolist(),
        "methods": methods_out,
    }


def run_track2b_21dof(n_seeds: int = 3, budget_s: float = 180.0) -> dict:
    """Run 3-seed Track 2B (21-DOF free-form circle -> fish sculpting at equal 180 s wall-clock)."""
    print(f"\n================ TRACK 2B: 21-DOF FREE-FORM FISH ({n_seeds} seeds x {budget_s:.0f}s equal wall-clock) ================", flush=True)
    probes = ring_probes(19, 0.46)
    dir_vecs = [(1.0, 0.0), (0.0, 1.0)]
    c_tgt = build_fish_3dof(0.0, 0.0, 1.0, n_seg=256)
    u_tgt = np.stack([solve_bem_2d(c_tgt, dv, n_outer=128).eval_u(probes) for dv in dir_vecs], axis=0)

    c0_coeffs = init_circle_coeffs(0.24)
    c0_hi = build_fish_fourier(c0_coeffs, n_seg=192)
    init_loss = _eval_bem_loss(c0_hi, probes, u_tgt, dir_vecs)
    init_m = contour_metrics_2d(c0_hi.pts, c_tgt.pts)
    print(f"Initial Circle (r=0.24): true BEM loss = {init_loss:.4e}, IoU = {init_m['iou_2d']:.4f}, CD = {init_m['chamfer_l1']:.4f}", flush=True)

    freq_k = np.array([0] + [k for k in range(1, FISH_K + 1) for _ in range(2)], dtype=np.float64)

    methods_out = {}
    for method, title in [
        ("dwost", "DWoSt (Yu '25)"),
        ("drwalk_no_prior", "DR.Walk w/o prior (Eq. 14)"),
        ("drwalk_prior", "DR.Walk + Prior"),
    ]:
        opt_cfg = OPT_2B[method]
        lr_init = opt_cfg["lr_init"]
        a0, a1 = opt_cfg["alpha_start"], opt_cfg["alpha_end"]
        b1, b2, fmin = opt_cfg["beta1"], opt_cfg["beta2"], opt_cfg["fmin"]
        seed_runs = []
        for s_idx in range(n_seeds):
            c = c0_coeffs.copy()
            m_a = np.zeros_like(c)
            v_a = np.zeros_like(c)

            hist_t = [0.0]
            hist_it = [0]
            hist_loss = [init_loss]
            hist_iou = [init_m["iou_2d"]]

            t_opt_accum = 0.0
            it = 0
            next_log_t = 6.0
            while t_opt_accum < budget_s:
                it += 1
                t_step0 = perf_counter()
                con = build_fish_fourier(c, n_seg=N_SEG_OPT)
                seed_val = 700000 + 50021 * s_idx + 997 * it
                if method == "dwost":
                    g, _ = step_dwost(con, probes, u_tgt, dir_vecs, seed=seed_val, **BUDGET_2B["dwost"])
                elif method == "drwalk_no_prior":
                    g, _ = step_drwalk_no_prior(con, probes, u_tgt, dir_vecs, seed=seed_val, **BUDGET_2B["drwalk_no_prior"])
                else:
                    g, _ = step_drwalk_mfs_prior(con, probes, u_tgt, dir_vecs, seed=seed_val, **BUDGET_2B["drwalk_prior"])

                m_a = b1 * m_a + (1.0 - b1) * g
                v_a = b2 * v_a + (1.0 - b2) * g * g
                frac = min(1.0, t_opt_accum / budget_s)
                alpha_cur = a0 * ((a1 / a0) ** frac)
                sob_w = 1.0 / (1.0 + alpha_cur * freq_k ** 2)
                lr = lr_init * (fmin + (1.0 - fmin) * 0.5 * (1.0 + np.cos(np.pi * frac)))
                c = c - lr * sob_w * (m_a / (1.0 - b1 ** it)) / (np.sqrt(v_a / (1.0 - b2 ** it)) + 1e-8)
                c = clamp_polar_coeffs(c, r_min=0.08, r_max=0.41)
                t_opt_accum += perf_counter() - t_step0

                if t_opt_accum >= next_log_t or t_opt_accum >= budget_s:
                    c_ev = build_fish_fourier(c, n_seg=192)
                    loss_ev = _eval_bem_loss(c_ev, probes, u_tgt, dir_vecs)
                    m_ev = contour_metrics_2d(c_ev.pts, c_tgt.pts)
                    hist_t.append(t_opt_accum)
                    hist_it.append(it)
                    hist_loss.append(loss_ev)
                    hist_iou.append(m_ev["iou_2d"])
                    next_log_t += 6.0

            c_fin = build_fish_fourier(c, n_seg=256)
            fin_loss = _eval_bem_loss(c_fin, probes, u_tgt, dir_vecs)
            fin_m = contour_metrics_2d(c_fin.pts, c_tgt.pts)
            print(
                f"  [2B {title:26s} seed {s_idx}] {it:3d} steps ({t_opt_accum:4.1f}s, {t_opt_accum/it*1e3:5.1f} ms/it) | "
                f"IoU={fin_m['iou_2d']:.4f} | CD={fin_m['chamfer_l1']:.4f} | H={fin_m['hausdorff']:.4f} | loss={fin_loss:.3e}",
                flush=True,
            )
            seed_runs.append({
                "seed_idx": s_idx,
                "steps": it,
                "wall_s": float(t_opt_accum),
                "ms_per_step": float(t_opt_accum / it * 1e3),
                "final_coeffs": c.tolist(),
                "final_bem_loss": fin_loss,
                "final_metrics": fin_m,
                "final_contour_xy": c_fin.pts.tolist(),
                "hist_time_s": hist_t,
                "hist_iter": hist_it,
                "hist_loss": hist_loss,
                "hist_iou": hist_iou,
            })

        fin_losses = np.array([r["final_bem_loss"] for r in seed_runs])
        fin_ious = np.array([r["final_metrics"]["iou_2d"] for r in seed_runs])
        fin_cds = np.array([r["final_metrics"]["chamfer_l1"] for r in seed_runs])
        fin_hs = np.array([r["final_metrics"]["hausdorff"] for r in seed_runs])
        steps_arr = np.array([r["steps"] for r in seed_runs])
        med_idx = int(np.argsort(fin_ious)[len(fin_ious) // 2])

        methods_out[method] = {
            "title": title,
            "lr_init": lr_init,
            "opt_cfg": opt_cfg,
            "budget": BUDGET_2B[method],
            "budget_s": budget_s,
            "n_seeds": n_seeds,
            "median_seed_idx": med_idx,
            "steps_mean": float(np.mean(steps_arr)),
            "final_bem_loss_median": float(np.median(fin_losses)),
            "final_bem_loss_mean": float(np.mean(fin_losses)),
            "final_iou_median": float(np.median(fin_ious)),
            "final_iou_mean": float(np.mean(fin_ious)),
            "final_chamfer_median": float(np.median(fin_cds)),
            "final_hausdorff_median": float(np.median(fin_hs)),
            "seeds": seed_runs,
        }
        print(
            f"  >>> SUMMARY 2B {title:26s}: {np.mean(steps_arr):.0f} steps | "
            f"med IoU={np.median(fin_ious):.4f} | med CD={np.median(fin_cds):.4f} | "
            f"med H={np.median(fin_hs):.4f} | med loss={np.median(fin_losses):.3e}",
            flush=True,
        )

    return {
        "n_dof": len(TARGET_FISH_COEFFS),
        "n_probes": 19,
        "probe_radius": 0.46,
        "probes_xy": probes.tolist(),
        "budget_s": budget_s,
        "init_bem_loss": init_loss,
        "init_metrics": init_m,
        "init_contour_xy": c0_hi.pts.tolist(),
        "target_contour_xy": c_tgt.pts.tolist(),
        "methods": methods_out,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds-2a", type=int, default=5)
    parser.add_argument("--iters-2a", type=int, default=200)
    parser.add_argument("--seeds-2b", type=int, default=3)
    parser.add_argument("--budget-2b", type=float, default=210.0)
    parser.add_argument("--reuse-2a", action="store_true", help="Reuse locked track2a_checkpoint.json and run Track 2B only")
    parser.add_argument("--smoke", action="store_true", help="Run quick 1-seed 2-iteration smoke check on Track 2A")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    if args.smoke:
        res_2a = run_track2a_3dof(n_seeds=1, n_iter=2)
        out_p = args.out if args.out is not None else (RESULTS_DIR / "track2_smoke.json")
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(
            json.dumps({"mode": "smoke", "track2a_3dof": res_2a}, indent=2) + "\n",
            encoding="utf-8",
        )
        print(f"[track2_dwost_fish] Smoke test complete -> {out_p}", flush=True)
        return
    out_path = args.out if args.out is not None else (RESULTS_DIR / "track2_fish_opt.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ckpt_2a = out_path.parent / "track2a_checkpoint.json"
    if args.reuse_2a and ckpt_2a.exists():
        print(f"Reusing locked Track 2A checkpoint -> {ckpt_2a}", flush=True)
        res_2a = json.loads(ckpt_2a.read_text(encoding="utf-8"))
    else:
        res_2a = run_track2a_3dof(n_seeds=args.seeds_2a, n_iter=args.iters_2a)
        ckpt_2a.write_text(json.dumps(res_2a, indent=2), encoding="utf-8")
    res_2b = run_track2b_21dof(n_seeds=args.seeds_2b, budget_s=args.budget_2b)

    payload = {
        "version": "v3_goldilocks_21dof",
        "n_seg": N_SEG_OPT,
        "track2a_3dof": res_2a,
        "track2b_21dof": res_2b,
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved full verified Track 2 optimization results -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
