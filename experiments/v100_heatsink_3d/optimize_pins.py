"""3D Moving-Robin DR.Walk Optimization for Matched 15x15 V100 Copper Pin-Fin Array (App. E.2, Fig. 13).

Starts from exact uniform classical PFHS-15x15 (w=2.0 mm, H_base=3.0 mm, H_pin=15.0 mm, V=21.60 cm^3)
and uses an analytic homogenized thermal-slab prior (zero neural checkpoints required), two-stage
Adam optimization, active-set KKT gap/volume multipliers, exact bilateral x/y symmetry, and
unbiased 2-half walk-split cross-fit control variates.

Default hyperparameters reproduce the published locked final 15x15-pin design (step 40: 60.25 C, 21.05 cm^3).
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
    compute_pin_step,
    symmetrize_pin_grad,
    symmetrize_pin_params,
)
from .fem_oracle import HeatsinkSpec
from .heatsink_adjoint import BottomObsGrid
from .metal import HeatsinkProblem, eval_cv_points, pack_macros
from .parametric_pins import (
    PinDesignConfig,
    PinParams,
    build_homogenized_pin_spline,
    build_pin_lbvh,
    compute_pin_geometry,
    eval_pin_arrays,
    pin_volume_cm3,
    project_pin_params,
)

SUITE_DIR = Path(__file__).resolve().parent


def pin_gap_kkt_grad_w(
    params: PinParams,
    g_cx: np.ndarray,
    g_cy: np.ndarray,
    cfg: PinDesignConfig,
    tol_m: float = 1.5e-4,
) -> np.ndarray:
    """Exact active-set KKT gap-constraint pullback dL_gap/dw_modes [K/m]."""
    xx, yy, w_ij, _ = eval_pin_arrays(params, cfg)
    col_w = np.max(w_ij, axis=1)
    row_w = np.max(w_ij, axis=0)

    def _chain_multipliers(c: np.ndarray, cw: np.ndarray, g_c: np.ndarray) -> np.ndarray:
        n = len(c)
        mid = n // 2
        gaps = (c[1:] - c[:-1]) - 0.5 * (cw[:-1] + cw[1:])
        active = gaps <= (cfg.g_min + tol_m)
        nu = np.zeros(n - 1, dtype=np.float64)
        acc = 0.0
        for k in range(mid):
            if active[k]:
                acc = max(0.0, acc - float(g_c[k]))
                nu[k] = acc
            else:
                acc = 0.0
        acc = 0.0
        for k in range(n - 2, mid - 1, -1):
            if active[k]:
                acc = max(0.0, acc + float(g_c[k + 1]))
                nu[k] = acc
            else:
                acc = 0.0
        return nu

    nu_x = _chain_multipliers(params.cx, col_w, g_cx)
    nu_y = _chain_multipliers(params.cy, row_w, g_cy)

    gw_ij = np.zeros_like(w_ij)
    temp_w = 5.0e-5
    for i in range(cfg.nx_pin):
        f_col = 0.5 * ((nu_x[i - 1] if i > 0 else 0.0) + (nu_x[i] if i < cfg.nx_pin - 1 else 0.0))
        if f_col > 0.0:
            ex = np.exp((w_ij[i, :] - col_w[i]) / temp_w)
            gw_ij[i, :] += f_col * (ex / np.sum(ex))
    for j in range(cfg.ny_pin):
        f_row = 0.5 * ((nu_y[j - 1] if j > 0 else 0.0) + (nu_y[j] if j < cfg.ny_pin - 1 else 0.0))
        if f_row > 0.0:
            ex = np.exp((w_ij[:, j] - row_w[j]) / temp_w)
            gw_ij[:, j] += f_row * (ex / np.sum(ex))

    px = np.arange(cfg.kwx, dtype=np.float64)
    qy = np.arange(cfg.kwy, dtype=np.float64)
    cx_b = np.cos(math.pi * (xx[:, :, None] / cfg.lx) * px)
    cy_b = np.cos(math.pi * (yy[:, :, None] / cfg.ly) * qy)
    return np.einsum("ij,ijp,ijq->pq", gw_ij, cx_b, cy_b)


def pin_volume_grad_fd_sym(params: PinParams, cfg: PinDesignConfig, fields: list[str], eps: float = 1e-6) -> PinParams:
    """Fast numerical gradient d(V_cm3)/d(PinParams) on active volume fields (even symmetric modes)."""
    g_cx = np.zeros_like(params.cx)
    g_cy = np.zeros_like(params.cy)
    g_w = np.zeros_like(params.w_modes)
    g_h = np.zeros_like(params.h_modes)
    out_map = {"cx": g_cx, "cy": g_cy, "w_modes": g_w, "h_modes": g_h}

    for fn in fields:
        arr = getattr(params, fn)
        g = out_map[fn]
        it = np.nditer(arr, flags=["multi_index"])
        while not it.finished:
            idx = it.multi_index
            if fn in ("w_modes", "h_modes") and ((idx[0] % 2 == 1) or (idx[1] % 2 == 1)):
                it.iternext()
                continue
            pp = params.copy()
            getattr(pp, fn)[idx] += eps
            pm = params.copy()
            getattr(pm, fn)[idx] -= eps
            g[idx] = (pin_volume_cm3(pp, cfg) - pin_volume_cm3(pm, cfg)) / (2.0 * eps)
            it.iternext()

    return symmetrize_pin_grad(
        PinParams(cx=g_cx, cy=g_cy, w_modes=g_w, h_modes=g_h), cfg
    )


def tangent_volume_project_pin(
    cand: PinParams,
    cfg: PinDesignConfig,
    *,
    v_target: float,
    active_fields: list[str],
    lr_weights: dict[str, np.ndarray],
) -> PinParams:
    """Post-Adam tangent volume projection along -gv before falling back to hard bisection."""
    cur = symmetrize_pin_params(
        project_pin_params(cand, cfg, max_volume_cm3=None), cfg
    )
    for _ in range(6):
        v_cur = pin_volume_cm3(cur, cfg)
        if v_cur <= v_target + 1e-4:
            break
        gv = pin_volume_grad_fd_sym(cur, cfg, active_fields)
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
        cur = symmetrize_pin_params(
            project_pin_params(nxt, cfg, max_volume_cm3=None), cfg
        )

    v_hard = min(v_target + 0.01, 21.595)
    if pin_volume_cm3(cur, cfg) > v_hard:
        cur = project_pin_params(cur, cfg, max_volume_cm3=v_hard)
        cur = symmetrize_pin_params(cur, cfg)
    return cur


def eval_pin_independent(
    params: PinParams,
    cfg: PinDesignConfig,
    spec_std: HeatsinkSpec,
    obs: BottomObsGrid,
    prob_kw: dict,
    seed: int,
    *,
    walks: int = 512,
    backend: str = "metal",
) -> dict[str, float]:
    """Full-domain Metal DR.Walk evaluation on all 168 active-chiplet sensors."""
    g = compute_pin_geometry(params, cfg)
    m = build_pin_lbvh(g)
    sp = build_homogenized_pin_spline(g, spec_std)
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
        "min_gap_x_mm": float(g.min_gap_x_mm),
        "min_gap_y_mm": float(g.min_gap_y_mm),
        "min_w_mm": float(g.min_w_mm),
        "max_w_mm": float(g.max_w_mm),
        "min_h_mm": float(g.min_h_mm),
        "max_h_mm": float(g.max_h_mm),
    }


def run_drwalk_pins(
    *,
    name: str = "drwalk_15x15pin_final",
    v_target: float = 21.05,
    n_steps: int = 40,
    stage1_steps: int = 10,
    lr_c_s1: float = 1.2e-3,
    lr_c_s2: float = 6.0e-4,
    lr_w_s1: float = 0.0,
    lr_w_s2: float = 5.0e-5,
    lr_h_s1: float = 6.0e-4,
    lr_h_s2: float = 4.5e-4,
    lam_w_curv: float = 300.0,
    lam_h_curv: float = 40.0,
    tau_start: float = 1.25,
    tau_end: float = 0.70,
    k_modes: int = 7,
    walks_bot: int = 512,
    walks_top: int = 80,
    walks_eval: int = 512,
    w_max: float = 0.0030,
    g_wall: float = 0.0010,
    coupled_gap_kkt: bool = True,
    seed_base: int = 402200,
    out_dir: Path | None = None,
    backend: str = "metal",
) -> dict[str, object]:
    out_dir = out_dir or (SUITE_DIR / "outputs" / "pins")
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = PinDesignConfig(
        nx_pin=15,
        ny_pin=15,
        h_base=0.0030,
        h_pin_min=0.0050,
        h_max=0.0150,
        w_min=0.0012,
        w_max=w_max,
        g_min=0.0010,
        g_wall=g_wall,
        kwx=k_modes,
        kwy=k_modes,
        khx=k_modes,
        khy=k_modes,
        nz_wall=2,
    )
    spec_std = HeatsinkSpec(h0=0.006, h_min=0.003, h_max=0.015, lse_tau=2.0)
    obs = BottomObsGrid.build(spec_std, res_x=24, res_y=24)
    obs_sym_maps = build_obs_symmetry_maps(obs)
    prob_kw = dict(flat_radius_bot=0.15, flat_radius_top=0.06, max_steps=32768)

    params = symmetrize_pin_params(
        PinParams.uniform_pfhs(cfg, w_init=0.0020, h_init=0.0150), cfg
    )

    px = np.arange(cfg.kwx, dtype=np.float64)[:, None]
    qy = np.arange(cfg.kwy, dtype=np.float64)[None, :]
    sobolev_2d = 1.0 / (1.0 + 0.22 * (px * px + qy * qy))
    w_pen = (px * px + qy * qy) ** 2
    lr_masks = {
        "cx": np.ones(cfg.nx_pin),
        "cy": np.ones(cfg.ny_pin),
        "w_modes": sobolev_2d,
        "h_modes": sobolev_2d,
    }
    betas = {
        "cx": (0.88, 0.98),
        "cy": (0.88, 0.98),
        "w_modes": (0.82, 0.96),
        "h_modes": (0.82, 0.96),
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
        f"=== DR.Walk 15x15-Pin {name}: V_target={v_target:.2f}cm3, steps={n_steps} (S1={stage1_steps}), "
        f"tau={tau_start:.2f}->{tau_end:.2f}K, k={k_modes}, gap_kkt={coupled_gap_kkt}, backend={backend} ===",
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
                "cx": lr_c_s1 * mult1,
                "cy": lr_c_s1 * mult1,
                "w_modes": lr_w_s1 * mult1,
                "h_modes": lr_h_s1 * mult1,
            }
        else:
            s2_len = max(1, n_steps - stage1_steps)
            f2 = (step - stage1_steps - 1) / max(1, s2_len - 1)
            mult2 = 0.18 + 0.82 * 0.5 * (1.0 + math.cos(math.pi * f2))
            lrs_now = {
                "cx": lr_c_s2 * mult2,
                "cy": lr_c_s2 * mult2,
                "w_modes": lr_w_s2 * mult2,
                "h_modes": lr_h_s2 * mult2,
            }

        if step == stage1_steps + 1 and lr_w_s1 == 0.0:
            m_adam["w_modes"][:] = 0.0
            v_adam["w_modes"][:] = 0.0
            t_adam["w_modes"] = 0

        res = compute_pin_step(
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
        g_th: PinParams = res["grad_params"]  # type: ignore[assignment]
        geom_now = res["geom"]
        v_now = float(geom_now.volume_cm3)

        g_tot = PinParams(
            cx=g_th.cx.copy(),
            cy=g_th.cy.copy(),
            w_modes=g_th.w_modes + (lam_w_curv * w_pen) * params.w_modes,
            h_modes=g_th.h_modes + (lam_h_curv * w_pen) * params.h_modes,
        )
        if coupled_gap_kkt and lrs_now["w_modes"] > 0.0:
            b1_c = betas["cx"][0]
            tc = t_adam["cx"] + 1
            gcx_sm = (b1_c * m_adam["cx"] + (1.0 - b1_c) * g_tot.cx) / (1.0 - b1_c ** tc)
            gcy_sm = (b1_c * m_adam["cy"] + (1.0 - b1_c) * g_tot.cy) / (1.0 - b1_c ** tc)
            g_tot.w_modes = g_tot.w_modes + pin_gap_kkt_grad_w(params, gcx_sm, gcy_sm, cfg)
        g_tot = symmetrize_pin_grad(g_tot, cfg)

        active_v_fields = [fn for fn in ("w_modes", "h_modes") if lrs_now[fn] > 0.0]
        lam_vol = 0.0
        if v_now >= v_target_now - 0.15 and active_v_fields:
            gv = pin_volume_grad_fd_sym(params, cfg, active_v_fields)
            num = 0.0
            den = 0.0
            for fn in active_v_fields:
                sc = 1.0 if coupled_gap_kkt else (lrs_now[fn] * lr_masks[fn])
                gt_a = getattr(g_tot, fn)
                gv_a = getattr(gv, fn)
                num += float(np.sum(sc * gt_a * gv_a))
                den += float(np.sum(sc * gv_a * gv_a))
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
            if gnorm > 3.0e4:
                g_arr = g_arr * (3.0e4 / gnorm)
            b1, b2 = betas[fn]
            t_adam[fn] += 1
            m_adam[fn] = b1 * m_adam[fn] + (1.0 - b1) * g_arr
            v_adam[fn] = b2 * v_adam[fn] + (1.0 - b2) * (g_arr * g_arr)
            m_hat = m_adam[fn] / (1.0 - b1 ** t_adam[fn])
            v_hat = v_adam[fn] / (1.0 - b2 ** t_adam[fn])
            delta = lr_val * lr_masks[fn] * m_hat / (np.sqrt(v_hat) + eps_adam)
            setattr(cand, fn, getattr(cand, fn) - delta)

        lr_w_eff = {fn: max(lrs_now[fn], 1e-5) * lr_masks[fn] for fn in ("w_modes", "h_modes")}
        params = tangent_volume_project_pin(
            cand, cfg,
            v_target=v_target_now,
            active_fields=active_v_fields if active_v_fields else ["h_modes"],
            lr_weights=lr_w_eff,
        )
        g_post = compute_pin_geometry(params, cfg)
        elapsed_total = time.perf_counter() - t_all0

        score_now = 0.5 * float(res["tmax_k"]) + 0.5 * float(res["lse_opt_k"])
        if step >= stage1_steps and v_now <= v_target + 0.03 and score_now < best_score:
            best_score = score_now
            best_step = step - 1
            best_params = geom_now.params.copy()

        nx_gpu = int(np.sum((params.cx * 1e3 >= 17.0) & (params.cx * 1e3 <= 43.0)))
        ny_gpu = int(np.sum((params.cy * 1e3 >= 14.0) & (params.cy * 1e3 <= 46.0)))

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
            "min_gx_mm": float(g_post.min_gap_x_mm),
            "min_gy_mm": float(g_post.min_gap_y_mm),
            "min_w_mm": float(g_post.min_w_mm),
            "max_w_mm": float(g_post.max_w_mm),
            "min_h_mm": float(g_post.min_h_mm),
            "max_h_mm": float(g_post.max_h_mm),
            "n_gpu_pins": nx_gpu * ny_gpu,
            "nx_gpu": nx_gpu,
            "ny_gpu": ny_gpu,
            "lam_vol": float(lam_vol),
            "vr_bot": float(res["vr_bot"]),
            "vr_pri": float(res["vr_pri"]),
            "vr_adj": float(res["vr_adj"]),
            "step_s": float(res["elapsed_s"]),
            "wall_s": float(elapsed_total),
        }
        history.append(rec)

        print(
            f"[S{rec['stage']} {step:02d}/{n_steps}] Tmax={rec['tmax_c']:5.2f}C LSE2={rec['lse2_c']:5.2f}C "
            f"V={rec['vol_cm3']:5.2f}cm3 A={rec['area_ratio']:4.2f}x "
            f"g>=({rec['min_gx_mm']:.2f},{rec['min_gy_mm']:.2f}) "
            f"w=[{rec['min_w_mm']:.2f},{rec['max_w_mm']:.2f}] h=[{rec['min_h_mm']:.1f},{rec['max_h_mm']:.1f}] "
            f"GPU={nx_gpu}x{ny_gpu} VR={rec['vr_pri']:.2f}/{rec['vr_adj']:.2f} t={rec['step_s']:.1f}s",
            flush=True,
        )

    ev_final = eval_pin_independent(
        params, cfg, spec_std, obs, prob_kw, seed=seed_base + 9901, walks=walks_eval, backend=backend
    )
    ev_best = eval_pin_independent(
        best_params, cfg, spec_std, obs, prob_kw, seed=seed_base + 9902, walks=walks_eval, backend=backend
    )
    wall_total = time.perf_counter() - t_all0

    print(
        f"\n=== FINAL {name} ({walks_eval}-walk full-domain): "
        f"Tmax={ev_final['tmax_c']:.3f}C, LSE2={ev_final['lse_c']:.3f}C, "
        f"V={ev_final['vol_cm3']:.3f}cm3, A={ev_final['area_ratio']:.3f}x, "
        f"g>=({ev_final['min_gap_x_mm']:.2f},{ev_final['min_gap_y_mm']:.2f})mm, wall={wall_total:.1f}s ===",
        flush=True,
    )

    g_fin = compute_pin_geometry(params, cfg)
    g_best = compute_pin_geometry(best_params, cfg)
    out_npz = out_dir / f"{name}.npz"
    np.savez(
        out_npz,
        cx=params.cx,
        cy=params.cy,
        w_modes=params.w_modes,
        h_modes=params.h_modes,
        w_ij=g_fin.w_ij,
        h_ij=g_fin.h_ij,
        best_cx=best_params.cx,
        best_cy=best_params.cy,
        best_w_modes=best_params.w_modes,
        best_h_modes=best_params.h_modes,
        best_w_ij=g_best.w_ij,
        best_h_ij=g_best.h_ij,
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
            "lr_h_s1": lr_h_s1,
            "lr_h_s2": lr_h_s2,
            "lam_w_curv": lam_w_curv,
            "lam_h_curv": lam_h_curv,
            "tau_start": tau_start,
            "tau_end": tau_end,
            "k_modes": k_modes,
            "walks_bot": walks_bot,
            "walks_top": walks_top,
            "w_max": w_max,
            "g_wall": g_wall,
            "coupled_gap_kkt": coupled_gap_kkt,
            "seed_base": seed_base,
        },
        "max_volume_cm3": v_target,
        "metal_final_tmax_c": ev_final["tmax_c"],
        "metal_final_lse_c": ev_final["lse_c"],
        "metal_final_eval": ev_final,
        "metal_best_step": best_step,
        "metal_best_eval": ev_best,
        "vol_cm3": ev_final["vol_cm3"],
        "area_ratio": ev_final["area_ratio"],
        "min_gap_x_mm": ev_final["min_gap_x_mm"],
        "min_gap_y_mm": ev_final["min_gap_y_mm"],
        "min_w_mm": ev_final["min_w_mm"],
        "max_w_mm": ev_final["max_w_mm"],
        "min_h_mm": ev_final["min_h_mm"],
        "max_h_mm": ev_final["max_h_mm"],
        "wall_s": float(wall_total),
        "history": history,
    }
    out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {out_npz} and {out_json}", flush=True)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="DR.Walk 3D Moving-Robin 15x15-pin copper heatsink optimization")
    ap.add_argument("--name", type=str, default="drwalk_15x15pin_final")
    ap.add_argument("--v-target", type=float, default=21.05)
    ap.add_argument("--n-steps", type=int, default=40)
    ap.add_argument("--stage1-steps", type=int, default=10)
    ap.add_argument("--lr-c-s1", type=float, default=1.2e-3)
    ap.add_argument("--lr-c-s2", type=float, default=6.0e-4)
    ap.add_argument("--lr-w-s1", type=float, default=0.0)
    ap.add_argument("--lr-w-s2", type=float, default=5.0e-5)
    ap.add_argument("--lr-h-s1", type=float, default=6.0e-4)
    ap.add_argument("--lr-h-s2", type=float, default=4.5e-4)
    ap.add_argument("--lam-w-curv", type=float, default=300.0)
    ap.add_argument("--lam-h-curv", type=float, default=40.0)
    ap.add_argument("--tau-start", type=float, default=1.25)
    ap.add_argument("--tau-end", type=float, default=0.70)
    ap.add_argument("--k-modes", type=int, default=7)
    ap.add_argument("--walks-bot", type=int, default=512)
    ap.add_argument("--walks-top", type=int, default=80)
    ap.add_argument("--walks-eval", type=int, default=512)
    ap.add_argument("--w-max", type=float, default=0.0030)
    ap.add_argument("--g-wall", type=float, default=0.0010)
    ap.add_argument("--no-coupled-gap-kkt", action="store_true")
    ap.add_argument("--seed", type=int, default=402200)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--backend", choices=("metal", "cpu"), default="metal")
    args = ap.parse_args()
    run_drwalk_pins(
        name=args.name,
        v_target=args.v_target,
        n_steps=args.n_steps,
        stage1_steps=args.stage1_steps,
        lr_c_s1=args.lr_c_s1,
        lr_c_s2=args.lr_c_s2,
        lr_w_s1=args.lr_w_s1,
        lr_w_s2=args.lr_w_s2,
        lr_h_s1=args.lr_h_s1,
        lr_h_s2=args.lr_h_s2,
        lam_w_curv=args.lam_w_curv,
        lam_h_curv=args.lam_h_curv,
        tau_start=args.tau_start,
        tau_end=args.tau_end,
        k_modes=args.k_modes,
        walks_bot=args.walks_bot,
        walks_top=args.walks_top,
        walks_eval=args.walks_eval,
        w_max=args.w_max,
        g_wall=args.g_wall,
        coupled_gap_kkt=not args.no_coupled_gap_kkt,
        seed_base=args.seed,
        out_dir=args.out_dir,
        backend=args.backend,
    )


if __name__ == "__main__":
    main()
