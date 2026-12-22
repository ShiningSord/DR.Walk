"""3D Moving-Robin DR.Walk Optimization for Matched 15-Fin V100 Copper Heatsink (Sec. 5.4, Fig. 9b).

Starts from exact uniform classical FPFHS-15y (w=1.0 mm, H_base=3.0 mm, H_top=15.0 mm, V=21.60 cm^3)
and uses an analytic homogenized thermal-slab prior (zero neural checkpoints required), two-stage
Adam optimization, active-boundary KKT copper volume control, exact bilateral x/y symmetry, and
unbiased 2-half walk-split cross-fit control variates.

Default hyperparameters reproduce the published locked final 15-fin design (step 52: 59.29 C, 20.40 cm^3).
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import time

import numpy as np

from .common import (
    build_obs_symmetry_maps,
    compute_fin_step,
    symmetrize_fin_grad,
    symmetrize_fin_params,
)
from .fem_oracle import HeatsinkSpec
from .heatsink_adjoint import BottomObsGrid
from .metal import HeatsinkProblem, eval_cv_points, pack_macros
from .parametric_fins import (
    FinDesignConfig,
    FinParams,
    build_fin_lbvh,
    build_homogenized_fin_spline,
    compute_fin_geometry,
    fin_smoothness_penalty_and_grad,
    project_fin_params,
)

SUITE_DIR = Path(__file__).resolve().parent


def volume_grad_fd_sym(params: FinParams, cfg: FinDesignConfig, fields: list[str], eps: float = 1e-6) -> FinParams:
    """Fast numerical gradient d(V_cm3)/d(FinParams) on active volume fields (symmetric modes only)."""
    g_c = np.zeros_like(params.c_modes)
    g_w = np.zeros_like(params.w_modes)
    g_hb = np.zeros_like(params.hb_modes)
    g_ht = np.zeros_like(params.ht_modes)

    out_map = {"c_modes": g_c, "w_modes": g_w, "hb_modes": g_hb, "ht_modes": g_ht}
    for fn in fields:
        arr = getattr(params, fn)
        g = out_map[fn]
        it = np.nditer(arr, flags=["multi_index"])
        while not it.finished:
            idx = it.multi_index
            if fn in ("c_modes", "w_modes") and (idx[1] % 2 == 1):
                it.iternext()
                continue
            if fn in ("hb_modes", "ht_modes") and ((idx[0] % 2 == 1) or (idx[1] % 2 == 1)):
                it.iternext()
                continue
            pp = params.copy()
            getattr(pp, fn)[idx] += eps
            pm = params.copy()
            getattr(pm, fn)[idx] -= eps
            vp = compute_fin_geometry(pp, cfg).volume_cm3
            vm = compute_fin_geometry(pm, cfg).volume_cm3
            g[idx] = (vp - vm) / (2.0 * eps)
            it.iternext()

    return symmetrize_fin_grad(
        FinParams(c_modes=g_c, w_modes=g_w, hb_modes=g_hb, ht_modes=g_ht), cfg
    )


def tangent_volume_project_fin(
    cand: FinParams,
    cfg: FinDesignConfig,
    *,
    v_target: float,
    active_fields: list[str],
    lr_weights: dict[str, np.ndarray],
) -> FinParams:
    """Post-Adam tangent volume projection along -gv before falling back to hard bisection."""
    cur = symmetrize_fin_params(
        project_fin_params(cand, cfg, optimize_htop=True, max_volume_cm3=None), cfg
    )
    for _ in range(6):
        v_cur = compute_fin_geometry(cur, cfg).volume_cm3
        if v_cur <= v_target + 1e-4:
            break
        gv = volume_grad_fd_sym(cur, cfg, active_fields)
        den = 0.0
        for fn in active_fields:
            gv_a = getattr(gv, fn)
            den += float(np.sum(lr_weights[fn] * gv_a * gv_a))
        if den <= 1e-18:
            break
        alpha = (v_cur - v_target) / den
        nxt = cur.copy()
        for fn in active_fields:
            setattr(nxt, fn, getattr(cur, fn) - alpha * lr_weights[fn] * getattr(gv, fn))
        cur = symmetrize_fin_params(
            project_fin_params(nxt, cfg, optimize_htop=True, max_volume_cm3=None), cfg
        )

    v_hard = min(v_target + 0.01, 21.595)
    if compute_fin_geometry(cur, cfg).volume_cm3 > v_hard:
        cur = project_fin_params(cur, cfg, optimize_htop=True, max_volume_cm3=v_hard)
        cur = symmetrize_fin_params(cur, cfg)
    return cur


def eval_fin_independent(
    params: FinParams,
    cfg: FinDesignConfig,
    spec_std: HeatsinkSpec,
    obs: BottomObsGrid,
    prob_kw: dict,
    seed: int,
    *,
    walks: int = 512,
    backend: str = "metal",
) -> dict[str, float]:
    """Full-domain Metal DR.Walk evaluation on all 168 active-chiplet sensors."""
    g = compute_fin_geometry(params, cfg)
    m = build_fin_lbvh(g)
    sp = build_homogenized_fin_spline(params, cfg, spec_std)
    prob = HeatsinkProblem.from_spec(spec_std, **prob_kw)
    rb = eval_cv_points(
        prob, m, obs.points_3d_dimless, walks,
        spline=sp, macros=pack_macros(spec_std.macros(), spec_std),
        seed=seed, stream=0, backend=backend,
    )
    lse2, tmax, _ = obs.lse_and_adjoint_grid(rb.mean_cv, 2.0)
    lse1, _, _ = obs.lse_and_adjoint_grid(rb.mean_cv, 1.0)
    return {
        "tmax_c": float(45.0 + tmax),
        "lse_c": float(45.0 + lse2),
        "lse_tau1_c": float(45.0 + lse1),
        "bot_se_k": float(np.mean(rb.stderr_cv)),
        "vr_bot": float(rb.var_reduction),
        "vol_cm3": float(g.volume_cm3),
        "area_ratio": float(g.area_ratio),
        "min_gap_mm": float(g.min_gap_mm),
        "min_width_mm": float(g.min_width_mm),
        "max_width_mm": float(g.max_width_mm),
        "min_htop_mm": float(g.min_htop_mm),
        "max_htop_mm": float(g.max_htop_mm),
    }


def run_drwalk_fins(
    *,
    name: str = "drwalk_15fin_final",
    v_target: float = 20.40,
    n_steps: int = 52,
    stage1_steps: int = 28,
    lr_c_s1: float = 1.15e-3,
    lr_c_s2: float = 4.5e-4,
    lr_w_s1: float = 0.0,
    lr_w_s2: float = 4.5e-5,
    lr_ht_s1: float = 6.5e-4,
    lr_ht_s2: float = 4.0e-4,
    lam_c_curv: float = 20.0,
    lam_w_curv: float = 300.0,
    lam_ht_curv: float = 40.0,
    tau_start: float = 1.25,
    tau_end: float = 0.70,
    my_modes: int = 5,
    kt_modes: int = 7,
    walks_bot: int = 512,
    walks_top: int = 144,
    walks_eval: int = 512,
    w_max: float = 0.0026,
    seed_base: int = 302200,
    out_dir: Path | None = None,
    backend: str = "metal",
) -> dict[str, object]:
    out_dir = out_dir or (SUITE_DIR / "outputs" / "fins")
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = FinDesignConfig(
        n_fin=15,
        h_min=0.0030,
        h_base_max=0.0065,
        h_max=0.0150,
        h_fin_min=0.0030,
        w_min=0.0010,
        w_max=w_max,
        g_min=0.0010,
        g_wall=0.0010,
        my_modes=my_modes,
        kbx=5,
        kby=5,
        ktx=kt_modes,
        kty=kt_modes,
        ny_seg=12,
        nz_wall=2,
        n_chan=2,
        n_crest=1,
    )
    spec_std = HeatsinkSpec(h0=0.006, h_min=0.003, h_max=0.015, lse_tau=2.0)
    obs = BottomObsGrid.build(spec_std, res_x=24, res_y=24)
    obs_sym_maps = build_obs_symmetry_maps(obs)
    prob_kw = dict(flat_radius_bot=0.15, flat_radius_top=0.06, max_steps=32768)

    params = symmetrize_fin_params(
        FinParams.uniform_fpfhs(cfg, w_init=0.0010, h_base_init=0.0030, h_top_init=0.0150), cfg
    )

    m_y = np.arange(cfg.my_modes, dtype=np.float64)
    sobolev_c = (1.0 / (1.0 + 0.22 * (m_y ** 2)))[None, :]
    sobolev_w = (1.0 / (1.0 + 0.28 * (m_y ** 2)))[None, :]
    pt = np.arange(cfg.ktx, dtype=np.float64)[:, None]
    qt = np.arange(cfg.kty, dtype=np.float64)[None, :]
    sobolev_t = 1.0 / (1.0 + 0.20 * (pt * pt + qt * qt))
    lr_masks = {
        "c_modes": sobolev_c,
        "w_modes": sobolev_w,
        "hb_modes": np.zeros_like(params.hb_modes),
        "ht_modes": sobolev_t,
    }

    betas = {
        "c_modes": (0.88, 0.98),
        "w_modes": (0.82, 0.96),
        "hb_modes": (0.82, 0.96),
        "ht_modes": (0.82, 0.96),
    }
    m_adam = {k: np.zeros_like(getattr(params, k)) for k in lr_masks}
    v_adam = {k: np.zeros_like(getattr(params, k)) for k in lr_masks}
    t_adam = {k: 0 for k in lr_masks}
    eps_adam = 1e-8

    history: list[dict[str, float]] = []
    best_score = float("inf")
    best_step = 0
    best_params = params.copy()
    t_all0 = time.perf_counter()

    print(
        f"=== DR.Walk 15-Fin {name}: V_target={v_target:.2f}cm3, steps={n_steps} (S1={stage1_steps}), "
        f"tau={tau_start:.2f}->{tau_end:.2f}K, kt={kt_modes}, backend={backend} ===",
        flush=True,
    )

    v_ramp_steps = 8
    for step in range(1, n_steps + 1):
        in_s1 = step <= stage1_steps
        frac_all = (step - 1) / max(1, n_steps - 1)
        tau_now = tau_start + (tau_end - tau_start) * frac_all
        spec_step = HeatsinkSpec(h0=0.006, h_min=0.003, h_max=0.015, lse_tau=tau_now)

        if step <= v_ramp_steps:
            v_target_now = 21.60 - (21.60 - v_target) * (step / v_ramp_steps)
        else:
            v_target_now = v_target

        if in_s1:
            f1 = (step - 1) / max(1, stage1_steps - 1)
            mult1 = 0.55 + 0.45 * 0.5 * (1.0 + math.cos(math.pi * f1))
            lrs_now = {
                "c_modes": lr_c_s1 * mult1,
                "w_modes": lr_w_s1 * mult1,
                "hb_modes": 0.0,
                "ht_modes": lr_ht_s1 * mult1,
            }
        else:
            s2_len = max(1, n_steps - stage1_steps)
            f2 = (step - stage1_steps - 1) / max(1, s2_len - 1)
            mult2 = 0.18 + 0.82 * 0.5 * (1.0 + math.cos(math.pi * f2))
            lrs_now = {
                "c_modes": lr_c_s2 * mult2,
                "w_modes": lr_w_s2 * mult2,
                "hb_modes": 0.0,
                "ht_modes": lr_ht_s2 * mult2,
            }

        if step == stage1_steps + 1 and lr_w_s1 == 0.0:
            m_adam["w_modes"][:] = 0.0
            v_adam["w_modes"][:] = 0.0
            t_adam["w_modes"] = 0

        res = compute_fin_step(
            params, cfg, spec_step, obs, obs_sym_maps,
            tau_opt=tau_now,
            walks_bot=walks_bot,
            walks_top_adj=walks_top,
            walks_top_pri=walks_top,
            use_symmetry=True,
            quadrant_eval=True,
            use_crossfit=True,
            seeds=(seed_base + step * 10 + 1, seed_base + step * 10 + 2, seed_base + step * 10 + 3),
            problem_kwargs=prob_kw,
            backend=backend,
        )
        g_th: FinParams = res["grad_params"]  # type: ignore[assignment]
        geom_now = res["geom"]
        v_now = float(geom_now.volume_cm3)

        _, g_sm = fin_smoothness_penalty_and_grad(
            params, cfg,
            lam_c_curv=lam_c_curv,
            lam_w_curv=lam_w_curv,
            lam_hb_curv=0.0,
            lam_ht_curv=lam_ht_curv,
        )
        g_sm = symmetrize_fin_grad(g_sm, cfg)

        g_tot = FinParams(
            c_modes=g_th.c_modes + g_sm.c_modes,
            w_modes=g_th.w_modes + g_sm.w_modes,
            hb_modes=np.zeros_like(g_th.hb_modes),
            ht_modes=g_th.ht_modes + g_sm.ht_modes,
        )

        active_v_fields = [fn for fn in ("w_modes", "ht_modes") if lrs_now[fn] > 0.0]
        lam_vol = 0.0
        if v_now >= v_target_now - 0.15 and active_v_fields:
            gv = volume_grad_fd_sym(params, cfg, active_v_fields)
            num = 0.0
            den = 0.0
            for fn in active_v_fields:
                gt_a = getattr(g_tot, fn)
                gv_a = getattr(gv, fn)
                num += float(np.sum(gt_a * gv_a))
                den += float(np.sum(gv_a * gv_a))
            if den > 1e-18:
                ramp = min(1.0, max(0.0, (v_now - (v_target_now - 0.15)) / 0.15))
                lam_tan = ramp * max(0.0, -num / den)
                lam_push = max(0.0, (v_now - v_target_now) * 3.0)
                lam_vol = lam_tan + lam_push
                for fn in active_v_fields:
                    setattr(g_tot, fn, getattr(g_tot, fn) + lam_vol * getattr(gv, fn))

        cand = params.copy()
        for fn, lr_val in lrs_now.items():
            if lr_val <= 0.0:
                continue
            g_arr = getattr(g_tot, fn)
            gnorm = float(np.linalg.norm(g_arr))
            if gnorm > 2.5e4:
                g_arr = g_arr * (2.5e4 / gnorm)
            b1, b2 = betas[fn]
            t_adam[fn] += 1
            m_adam[fn] = b1 * m_adam[fn] + (1.0 - b1) * g_arr
            v_adam[fn] = b2 * v_adam[fn] + (1.0 - b2) * (g_arr * g_arr)
            m_hat = m_adam[fn] / (1.0 - b1 ** t_adam[fn])
            v_hat = v_adam[fn] / (1.0 - b2 ** t_adam[fn])
            delta = lr_val * lr_masks[fn] * m_hat / (np.sqrt(v_hat) + eps_adam)
            setattr(cand, fn, getattr(cand, fn) - delta)

        lr_w_eff = {fn: max(lrs_now[fn], 1e-5) * lr_masks[fn] for fn in ("w_modes", "ht_modes")}
        params = tangent_volume_project_fin(
            cand, cfg,
            v_target=v_target_now,
            active_fields=active_v_fields if active_v_fields else ["ht_modes"],
            lr_weights=lr_w_eff,
        )
        g_post = compute_fin_geometry(params, cfg)
        elapsed_total = time.perf_counter() - t_all0

        score_now = 0.5 * float(res["tmax_k"]) + 0.5 * float(res["lse_opt_k"])
        if step >= stage1_steps and v_now <= v_target + 0.03 and score_now < best_score:
            best_score = score_now
            best_step = step - 1
            best_params = geom_now.params.copy()

        c_mid_mm = (params.c_modes[:, 0] - params.c_modes[:, 2] + (params.c_modes[:, 4] if cfg.my_modes >= 5 else 0.0)) * 1e3
        n_gpu = int(np.sum((c_mid_mm >= 17.0) & (c_mid_mm <= 43.0)))

        rec = {
            "step": step,
            "stage": 1 if in_s1 else 2,
            "tau_k": float(tau_now),
            "tmax_c": float(45.0 + res["tmax_k"]),
            "lse2_c": float(45.0 + res["lse_std_k"]),
            "lse_opt_c": float(45.0 + res["lse_opt_k"]),
            "bot_se_k": float(res["bot_se_k"]),
            "vol_cm3": float(g_post.volume_cm3),
            "area_ratio": float(g_post.area_ratio),
            "min_gap_mm": float(g_post.min_gap_mm),
            "min_w_mm": float(g_post.min_width_mm),
            "max_w_mm": float(g_post.max_width_mm),
            "min_ht_mm": float(g_post.min_htop_mm),
            "max_ht_mm": float(g_post.max_htop_mm),
            "n_gpu_fins": n_gpu,
            "lam_vol": float(lam_vol),
            "vr_bot": float(res["vr_bot"]),
            "vr_pri": float(res["vr_pri"]),
            "vr_adj": float(res["vr_adj"]),
            "beta_pri": float(res["beta_pri"]),
            "beta_adj": float(res["beta_adj"]),
            "step_s": float(res["elapsed_s"]),
            "wall_s": float(elapsed_total),
        }
        history.append(rec)

        print(
            f"[S{rec['stage']} {step:02d}/{n_steps}] Tmax={rec['tmax_c']:5.2f}C LSE2={rec['lse2_c']:5.2f}C "
            f"V={rec['vol_cm3']:5.2f}cm3 A={rec['area_ratio']:4.2f}x gap>={rec['min_gap_mm']:4.2f} "
            f"w=[{rec['min_w_mm']:.2f},{rec['max_w_mm']:.2f}] Ht=[{rec['min_ht_mm']:.1f},{rec['max_ht_mm']:.1f}] "
            f"nGPU={n_gpu:2d} VR={rec['vr_pri']:.2f}/{rec['vr_adj']:.2f} t={rec['step_s']:.1f}s",
            flush=True,
        )

    ev_final = eval_fin_independent(
        params, cfg, spec_std, obs, prob_kw, seed=seed_base + 9901, walks=walks_eval, backend=backend
    )
    ev_best = eval_fin_independent(
        best_params, cfg, spec_std, obs, prob_kw, seed=seed_base + 9902, walks=walks_eval, backend=backend
    )
    wall_total = time.perf_counter() - t_all0

    print(
        f"\n=== FINAL {name} ({walks_eval}-walk full-domain): "
        f"Tmax={ev_final['tmax_c']:.3f}C, LSE2={ev_final['lse_c']:.3f}C, "
        f"V={ev_final['vol_cm3']:.3f}cm3, A={ev_final['area_ratio']:.3f}x, "
        f"gap={ev_final['min_gap_mm']:.3f}mm, wall={wall_total:.1f}s ===",
        flush=True,
    )

    g_fin = compute_fin_geometry(params, cfg)
    out_npz = out_dir / f"{name}.npz"
    np.savez(
        out_npz,
        c_modes=params.c_modes,
        w_modes=params.w_modes,
        hb_modes=params.hb_modes,
        ht_modes=params.ht_modes,
        best_c_modes=best_params.c_modes,
        best_w_modes=best_params.w_modes,
        best_hb_modes=best_params.hb_modes,
        best_ht_modes=best_params.ht_modes,
        verts_grid=g_fin.verts_grid,
        faces_int=g_fin.faces_int,
    )
    out_json = out_dir / f"{name}.json"
    summary = {
        "name": name,
        "config": cfg.__dict__,
        "hyperparams": {
            "v_target": v_target,
            "n_steps": n_steps,
            "stage1_steps": stage1_steps,
            "lr_c_s1": lr_c_s1,
            "lr_c_s2": lr_c_s2,
            "lr_w_s1": lr_w_s1,
            "lr_w_s2": lr_w_s2,
            "lr_ht_s1": lr_ht_s1,
            "lr_ht_s2": lr_ht_s2,
            "lam_c_curv": lam_c_curv,
            "lam_w_curv": lam_w_curv,
            "lam_ht_curv": lam_ht_curv,
            "tau_start": tau_start,
            "tau_end": tau_end,
            "walks_bot": walks_bot,
            "walks_top": walks_top,
            "seed_base": seed_base,
        },
        "optimize_htop": True,
        "max_volume_cm3": v_target,
        "metal_final_tmax_c": ev_final["tmax_c"],
        "metal_final_lse_c": ev_final["lse_c"],
        "metal_final_eval": ev_final,
        "metal_best_step": best_step,
        "metal_best_eval": ev_best,
        "vol_cm3": ev_final["vol_cm3"],
        "area_ratio": ev_final["area_ratio"],
        "min_gap_mm": ev_final["min_gap_mm"],
        "min_width_mm": ev_final["min_width_mm"],
        "max_width_mm": ev_final["max_width_mm"],
        "min_hbase_mm": float(g_fin.min_hbase_mm),
        "max_hbase_mm": float(g_fin.max_hbase_mm),
        "min_htop_mm": ev_final["min_htop_mm"],
        "max_htop_mm": ev_final["max_htop_mm"],
        "wall_s": float(wall_total),
        "history": history,
    }
    out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {out_npz} and {out_json}", flush=True)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="DR.Walk 3D Moving-Robin 15-fin copper heatsink optimization")
    ap.add_argument("--name", type=str, default="drwalk_15fin_final")
    ap.add_argument("--v-target", type=float, default=20.40)
    ap.add_argument("--n-steps", type=int, default=52)
    ap.add_argument("--stage1-steps", type=int, default=28)
    ap.add_argument("--lr-c-s1", type=float, default=1.15e-3)
    ap.add_argument("--lr-c-s2", type=float, default=4.5e-4)
    ap.add_argument("--lr-w-s1", type=float, default=0.0)
    ap.add_argument("--lr-w-s2", type=float, default=4.5e-5)
    ap.add_argument("--lr-ht-s1", type=float, default=6.5e-4)
    ap.add_argument("--lr-ht-s2", type=float, default=4.0e-4)
    ap.add_argument("--lam-c-curv", type=float, default=20.0)
    ap.add_argument("--lam-w-curv", type=float, default=300.0)
    ap.add_argument("--lam-ht-curv", type=float, default=40.0)
    ap.add_argument("--tau-start", type=float, default=1.25)
    ap.add_argument("--tau-end", type=float, default=0.70)
    ap.add_argument("--my-modes", type=int, default=5)
    ap.add_argument("--kt-modes", type=int, default=7)
    ap.add_argument("--walks-bot", type=int, default=512)
    ap.add_argument("--walks-top", type=int, default=144)
    ap.add_argument("--walks-eval", type=int, default=512)
    ap.add_argument("--w-max", type=float, default=0.0026)
    ap.add_argument("--seed", type=int, default=302200)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--backend", choices=("metal", "cpu"), default="metal")
    args = ap.parse_args()
    run_drwalk_fins(
        name=args.name,
        v_target=args.v_target,
        n_steps=args.n_steps,
        stage1_steps=args.stage1_steps,
        lr_c_s1=args.lr_c_s1,
        lr_c_s2=args.lr_c_s2,
        lr_w_s1=args.lr_w_s1,
        lr_w_s2=args.lr_w_s2,
        lr_ht_s1=args.lr_ht_s1,
        lr_ht_s2=args.lr_ht_s2,
        lam_c_curv=args.lam_c_curv,
        lam_w_curv=args.lam_w_curv,
        lam_ht_curv=args.lam_ht_curv,
        tau_start=args.tau_start,
        tau_end=args.tau_end,
        my_modes=args.my_modes,
        kt_modes=args.kt_modes,
        walks_bot=args.walks_bot,
        walks_top=args.walks_top,
        walks_eval=args.walks_eval,
        w_max=args.w_max,
        seed_base=args.seed,
        out_dir=args.out_dir,
        backend=args.backend,
    )


if __name__ == "__main__":
    main()
