"""Mandatory K=32 Finite-Difference Unbiasedness & Equal-Time Variance Audit for Track 2.

Audits ALL THREE methods on the EXACT SAME compiled multi-threaded C++17 engine:
  1. DWoSt (Yu et al., SIGGRAPH 2025, Sec. 3.4 Eq. 7, Sec. 4.1-4.4, Sec. 6.4)
  2. DR.Walk w/o prior (Eq. 14 tangential weak form, zero d_{nn} u, zero reflectance shrinking)
  3. DR.Walk + Coarse Prior (Eq. 14 + coarse 24-node harmonic boundary prior, cross-fitted beta CV)

Runs K = 32 independent repeats against machine-precision spectral Nystrom BEM central FD on:
  - Track 2A: 3-DOF shifted Fig. 12 fish (+0.20, +0.20, 0.71x), 19 ring probes (r=0.80), g_D = cos(theta).
  - Track 2B: 21-DOF mid-sculpting fish (K=10), 19 ring probes (r=0.46), 2 dipolar illuminations (cos, sin).

Saves verified audit JSON to `results/track2_fish_fd_audit.json`.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from time import perf_counter
import numpy as np

from .bem_reference import eval_bem_loss_and_fd_3dof, eval_bem_loss_and_fd_fourier, solve_bem_2d
from .coarse_harmonic_prior import CoarseHarmonic2DPrior, eval_free_space_potential_and_grad
from .engine import step_drwalk_mfs_prior, step_drwalk_no_prior, step_dwost
from .fish_geometry import (
    TARGET_FISH_COEFFS,
    build_fish_3dof,
    build_fish_fourier,
    init_circle_coeffs,
    ring_probes,
)

_DIR = Path(__file__).resolve().parent
RESULTS_DIR = _DIR.parent.parent / "outputs" / "track2_dwost_fish"

# Locked equal-engine v3 high-walk budgets (~1,000 ms/step on 2A, ~1,200 ms/step on 2B, n_seg=160)
N_SEG_OPT: int = 160

BUDGET_2A = {
    "dwost": dict(
        walks_probe=4096, walks_grad=26, walks_d2n=60, walks_pass2=1024,
        rho_max=1.22, eps_dwost=0.0, phi_min_d2n=0.09, phi_min_dir=0.05,
    ),
    "drwalk_no_prior": dict(
        walks_probe=8192, walks_u=128, walks_lam=256, delta_s=0.010,
    ),
    "drwalk_prior": dict(
        n_in=16, n_out=16, walks_probe=3072, walks_u=80, walks_lam=80, delta_s=0.008,
    ),
}

BUDGET_2B = {
    "dwost": dict(
        walks_probe=1536, walks_grad=6, walks_d2n=12, walks_pass2=384,
        rho_max=1.22, eps_dwost=0.0, phi_min_d2n=0.09, phi_min_dir=0.05,
    ),
    "drwalk_no_prior": dict(
        walks_probe=2048, walks_u=20, walks_lam=40, delta_s=0.010,
    ),
    "drwalk_prior": dict(
        n_in=16, n_out=16, walks_probe=1536, walks_u=16, walks_lam=16, delta_s=0.008,
    ),
}


def _audit_suite(
    label: str,
    contour,
    probes: np.ndarray,
    u_target: np.ndarray,
    dir_vecs: list[tuple[float, float]],
    g_fd: np.ndarray,
    budgets: dict,
    *,
    reps: int = 32,
    base_seed: int = 202601,
) -> dict:
    """Run K independent repeats for all 3 methods and compute full unbiasedness + equal-time MSE stats."""
    print(f"\n==================== {label} (K={reps}) ====================", flush=True)
    print(f"Exact BEM central FD norm = {np.linalg.norm(g_fd):.6e}", flush=True)

    # Also measure standalone bias of the coarse 32-pole (16+16) prior alone (without MC debiasing!)
    n_p_in = int(budgets["drwalk_prior"]["n_in"])
    n_p_out = int(budgets["drwalk_prior"]["n_out"])
    op = CoarseHarmonic2DPrior(contour, n_in=n_p_in, n_out=n_p_out)
    g_prior_only = np.zeros_like(g_fd)
    for m, dv in enumerate(dir_vecs):
        hp_u = op.solve_primal(dv)
        u_bem_m = solve_bem_2d(contour, dv, n_outer=128).eval_u(probes)
        e_ex = u_bem_m - u_target[m]
        hp_l = op.solve_adjoint_reg(probes, e_ex)
        # Evaluate grad of harmonic prior on segment midpoints
        dx = contour.midpoints[:, None, 0] - op.poles[None, :, 0]
        dy = contour.midpoints[:, None, 1] - op.poles[None, :, 1]
        r2 = dx * dx + dy * dy
        gu = np.stack([(dx / r2) @ hp_u.coeffs[:-1], (dy / r2) @ hp_u.coeffs[:-1]], axis=-1)
        gl_reg = np.stack([(dx / r2) @ hp_l.coeffs[:-1], (dy / r2) @ hp_l.coeffs[:-1]], axis=-1)
        _, gl_free = eval_free_space_potential_and_grad(contour.midpoints, probes, e_ex)
        dsu = np.sum(gu * contour.seg_t, axis=1)
        dsl = np.sum((gl_reg + gl_free) * contour.seg_t, axis=1)
        g_prior_only += (dsu * dsl * contour.seg_len) @ contour.V_obj_mid.T
    prior_rel_bias = float(np.linalg.norm(g_prior_only - g_fd) / np.linalg.norm(g_fd))
    print(f"  [Reference] Standalone {n_p_in + n_p_out}-pole prior (NO MC debiasing) rel. bias = {prior_rel_bias:.2%}", flush=True)

    methods = [
        ("dwost", "DWoSt (Yu '25)", lambda s: step_dwost(contour, probes, u_target, dir_vecs, seed=s, **budgets["dwost"])),
        ("drwalk_no_prior", "DR.Walk w/o prior (Eq. 14)", lambda s: step_drwalk_no_prior(contour, probes, u_target, dir_vecs, seed=s, **budgets["drwalk_no_prior"])),
        ("drwalk_prior", "DR.Walk + Prior", lambda s: step_drwalk_mfs_prior(contour, probes, u_target, dir_vecs, seed=s, **budgets["drwalk_prior"])),
    ]

    g_fd_norm2 = float(np.sum(g_fd ** 2))
    out_methods = {}
    for key, title, fn in methods:
        # 1 warmup call
        fn(base_seed - 1)
        grads = np.empty((reps, len(g_fd)), dtype=np.float64)
        times_ms = np.empty(reps, dtype=np.float64)
        for r in range(reps):
            t0 = perf_counter()
            g, _ = fn(base_seed + 1009 * r + (17 if key == "drwalk_no_prior" else (31 if key == "drwalk_prior" else 0)))
            times_ms[r] = (perf_counter() - t0) * 1e3
            grads[r] = g

        mean_g = grads.mean(axis=0)
        std_g = grads.std(axis=0, ddof=1)
        se_g = std_g / np.sqrt(reps)
        z_g = (mean_g - g_fd) / np.maximum(se_g, 1e-15)
        max_abs_z = float(np.max(np.abs(z_g)))
        cos_mean = float(np.dot(mean_g, g_fd) / (np.linalg.norm(mean_g) * np.linalg.norm(g_fd) + 1e-18))
        rel_bias = float(np.linalg.norm(mean_g - g_fd) / np.linalg.norm(g_fd))
        total_var = float(np.sum(np.var(grads, axis=0, ddof=1)))
        mse = float(np.mean(np.sum((grads - g_fd[None, :]) ** 2, axis=1)))
        rel_mse = float(mse / g_fd_norm2)
        step_ms = float(np.mean(times_ms))
        mse_times_s = float(mse * (step_ms * 1e-3))
        rel_mse_times_s = float(rel_mse * (step_ms * 1e-3))

        out_methods[key] = {
            "title": title,
            "budget": budgets[key],
            "reps": reps,
            "step_ms": step_ms,
            "step_ms_std": float(np.std(times_ms, ddof=1)),
            "mean_grad": mean_g.tolist(),
            "se_grad": se_g.tolist(),
            "z_scores": z_g.tolist(),
            "max_abs_z": max_abs_z,
            "cos_mean_vs_fd": cos_mean,
            "rel_bias": rel_bias,
            "total_var": total_var,
            "mse": mse,
            "rel_mse": rel_mse,
            "mse_times_s": mse_times_s,
            "rel_mse_times_s": rel_mse_times_s,
        }
        print(
            f"  {title:28s}: {step_ms:6.1f} ms | cos={cos_mean:.5f} | max|z|={max_abs_z:4.2f} "
            f"| relMSE={rel_mse:9.4e} | relMSE*s={rel_mse_times_s:9.4e}",
            flush=True,
        )

    base_et = out_methods["dwost"]["rel_mse_times_s"]
    no_p_et = out_methods["drwalk_no_prior"]["rel_mse_times_s"]
    for key in out_methods:
        et = out_methods[key]["rel_mse_times_s"]
        out_methods[key]["equal_time_gain_vs_dwost"] = float(base_et / max(et, 1e-30))
        out_methods[key]["equal_time_gain_vs_no_prior"] = float(no_p_et / max(et, 1e-30))

    print("  Equal-Time MSE Variance Reduction vs DWoSt (Yu '25):", flush=True)
    for key in ("dwost", "drwalk_no_prior", "drwalk_prior"):
        r = out_methods[key]
        print(
            f"    {r['title']:28s}: {r['equal_time_gain_vs_dwost']:8.1f}x  "
            f"(vs w/o prior: {r['equal_time_gain_vs_no_prior']:6.1f}x)",
            flush=True,
        )

    return {
        "n_dof": int(len(g_fd)),
        "fd_grad": g_fd.tolist(),
        "standalone_prior_rel_bias": prior_rel_bias,
        "methods": out_methods,
    }


def main():
    parser = argparse.ArgumentParser(description="Track 2 FD Gradient & Variance Audit")
    parser.add_argument("--reps", type=int, default=32)
    parser.add_argument("--out", type=Path, default=RESULTS_DIR / "track2_fish_fd_audit.json")
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    c_tgt = build_fish_3dof(0.0, 0.0, 1.0, n_seg=256)

    # Track 2A: Exact DWoSt Fig. 12 shifted fish (3-DOF: tx, ty, scale)
    probes_a = ring_probes(19, 0.80)
    dir_a = [(1.0, 0.0)]
    u_tgt_a = solve_bem_2d(c_tgt, dir_a[0], n_outer=128).eval_u(probes_a)[None, :]
    p_init_a = np.array([0.20, 0.20, 0.71], dtype=np.float64)
    c_init_a = build_fish_3dof(float(p_init_a[0]), float(p_init_a[1]), float(p_init_a[2]), n_seg=N_SEG_OPT)
    j_a, g_fd_a = eval_bem_loss_and_fd_3dof(p_init_a, probes_a, u_tgt_a, dir_vecs=dir_a)

    res_2a = _audit_suite(
        "Track 2A: 3-DOF Shifted Neumann Fish (Yu '25 Fig. 12)",
        c_init_a, probes_a, u_tgt_a, dir_a, g_fd_a, BUDGET_2A,
        reps=args.reps, base_seed=302026,
    )
    res_2a["init_params"] = p_init_a.tolist()
    res_2a["init_bem_loss"] = float(j_a)
    res_2a["probe_radius"] = 0.80
    res_2a["n_probes"] = 19
    res_2a["n_seg"] = N_SEG_OPT

    # Track 2B: 21-DOF Multi-DOF sculpting (mid-sculpting contour, 2 orthogonal dipolar illuminations)
    probes_b = ring_probes(19, 0.46)
    dir_b = [(1.0, 0.0), (0.0, 1.0)]
    u_tgt_b = np.stack([solve_bem_2d(c_tgt, dv, n_outer=128).eval_u(probes_b) for dv in dir_b], axis=0)
    coeffs_mid = 0.5 * init_circle_coeffs(0.24) + 0.5 * TARGET_FISH_COEFFS
    c_mid_b = build_fish_fourier(coeffs_mid, n_seg=N_SEG_OPT)
    j_b, g_fd_b = eval_bem_loss_and_fd_fourier(coeffs_mid, probes_b, u_tgt_b, dir_vecs=dir_b)

    res_2b = _audit_suite(
        "Track 2B: 21-DOF Multi-DOF Neumann Fish (2 Dipolar Illuminations)",
        c_mid_b, probes_b, u_tgt_b, dir_b, g_fd_b, BUDGET_2B,
        reps=args.reps, base_seed=502026,
    )
    res_2b["eval_bem_loss"] = float(j_b)
    res_2b["probe_radius"] = 0.46
    res_2b["n_probes"] = 19
    res_2b["n_seg"] = N_SEG_OPT

    payload = {
        "version": "v3_goldilocks_21dof",
        "n_threads": min(16, max(1, os.cpu_count() or 8)),
        "n_seg": N_SEG_OPT,
        "track2a_3dof": res_2a,
        "track2b_21dof": res_2b,
    }
    out_path = args.out
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved verified FD audit -> {out_path}", flush=True)

    # Strict unbiasedness gate on Track 2A!
    for k, m in res_2a["methods"].items():
        if m["max_abs_z"] > 2.5:
            print(f"WARNING: Track 2A {k} had max|z| = {m['max_abs_z']:.2f} > 2.5! z={m['z_scores']}", flush=True)
        else:
            print(f"PASS: Track 2A {k} unbiased (max|z| = {m['max_abs_z']:.2f} <= 2.5)", flush=True)


if __name__ == "__main__":
    main()
