"""Track 1 Finite-Difference Gradient Verification & Equal-Time Variance Audit."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import time

import numpy as np

from .dirichlet_fvm_prior import DirichletFVMOperator
from .mesh_pipeline import load_spot_gt, make_initial_sphere
from .metal import DirichletLBVH, cross_fit_dirichlet_cv, sd_box_primal_cv, sd_device_info
from .track1_dirichlet import (
    dirichlet_problem,
    estimate_diffwos,
    estimate_drwalk_dirichlet,
    load_track1_target,
)

PACKAGE_DIR = Path(__file__).resolve().parent
DATA_DIR = PACKAGE_DIR / "data"
DEFAULT_OUT = PACKAGE_DIR.parent.parent / "outputs" / "track1_diffwos" / "fd_variance_audit.json"


def make_probe_mesh_and_modes():
    """Smooth off-center ellipsoidal probe mesh safely inside tight box [-0.312, 0.183, 0.308]."""
    v0, f0 = make_initial_sphere(subdivisions=3, radius=0.145)
    v = v0 * np.array([1.12, 0.90, 1.04], dtype=np.float64) + np.array([0.025, -0.012, 0.015], dtype=np.float64)
    rel = v - v.mean(axis=0)
    modes = {
        "radial_scale": rel.copy(),
        "x_translate": np.broadcast_to(np.array([0.15, 0.0, 0.0], dtype=np.float64), v.shape).copy(),
        "x_stretch": rel * np.array([1.0, -0.5, -0.5], dtype=np.float64),
    }
    return v, f0, modes


def compute_fd_track1(v, f, u_ref_faces, modes, *, delta=0.002, walks_cv=1024, n_reps=6, backend="metal"):
    prob = dirichlet_problem()
    ref_flat = np.asarray(u_ref_faces, dtype=np.float64).ravel()
    w = prob.cell_weights
    out = {}
    for m_idx, (name, vm) in enumerate(modes.items()):
        v_minus, v_plus = v - delta * vm, v + delta * vm
        m_minus, m_plus = DirichletLBVH.build(v_minus, f), DirichletLBVH.build(v_plus, f)
        sp_m, _, _ = DirichletFVMOperator(prob, v_minus, f, grid_shape=(36, 22, 36), backend=backend).solve_primal(rtol=1e-7)
        sp_p, _, _ = DirichletFVMOperator(prob, v_plus, f, grid_shape=(36, 22, 36), backend=backend).solve_primal(rtol=1e-7)
        vals = []
        for r in range(n_reps):
            seed = 710_000 + m_idx * 100 + r
            fa_m, fb_m = sd_box_primal_cv(prob, m_minus, walks_cv, sp_m, seed=seed, stream=1, backend=backend)
            cf_m = cross_fit_dirichlet_cv(fa_m, fb_m)
            dm = cf_m["estimate"] - ref_flat
            lm = float(0.5 * np.sum(w * (dm * dm - cf_m["var_mean"])))

            fa_p, fb_p = sd_box_primal_cv(prob, m_plus, walks_cv, sp_p, seed=seed, stream=1, backend=backend)
            cf_p = cross_fit_dirichlet_cv(fa_p, fb_p)
            dp = cf_p["estimate"] - ref_flat
            lp = float(0.5 * np.sum(w * (dp * dp - cf_p["var_mean"])))
            vals.append((lp - lm) / (2.0 * delta))
        arr = np.asarray(vals, dtype=np.float64)
        out[name] = {"mean": float(arr.mean()), "se": float(arr.std(ddof=1) / math.sqrt(len(arr))), "reps": arr.tolist()}
    return out


def summarize_replicates(name, grads, times, modes, fd_ref, extras):
    k_reps = len(grads)
    g_arr = np.stack(grads, axis=0)
    g_mean = g_arr.mean(axis=0)
    vertex_var = float(np.sum(np.var(g_arr, axis=0, ddof=1)))
    step_s = float(np.mean(times))

    mode_names = list(modes.keys())
    proj = np.zeros((k_reps, len(mode_names)), dtype=np.float64)
    fd_vec = np.zeros(len(mode_names), dtype=np.float64)
    fd_se = np.zeros(len(mode_names), dtype=np.float64)
    for j, m in enumerate(mode_names):
        proj[:, j] = np.einsum("kij,ij->k", g_arr, modes[m])
        fd_vec[j], fd_se[j] = float(fd_ref[m]["mean"]), float(fd_ref[m]["se"])

    proj_mean = proj.mean(axis=0)
    proj_var = proj.var(axis=0, ddof=1)
    proj_se = np.sqrt(proj_var / k_reps)
    mode_mse = float(np.mean(np.sum((proj - fd_vec[None, :]) ** 2, axis=1)))
    mode_rel_mse = mode_mse / max(float(np.sum(fd_vec**2)), 1e-30)
    mode_cos = float(np.dot(proj_mean, fd_vec) / max(np.linalg.norm(proj_mean) * np.linalg.norm(fd_vec), 1e-30))
    mode_table = {}
    for j, m in enumerate(mode_names):
        comb_se = math.hypot(float(proj_se[j]), float(fd_se[j]))
        z = (float(proj_mean[j]) - float(fd_vec[j])) / max(comb_se, 1e-30)
        mode_table[m] = {"est_mean": float(proj_mean[j]), "est_se": float(proj_se[j]), "fd_mean": float(fd_vec[j]), "z_score": float(z)}
    print(f"  {name:24s} | {1e3*step_s:6.1f} ms/step | cos={mode_cos:.5f} | rel_MSE={mode_rel_mse:.3e}", flush=True)
    return {
        "replicates": k_reps,
        "step_ms_mean": float(1e3 * step_s),
        "mode_cosine": mode_cos,
        "mode_rel_mse": mode_rel_mse,
        "vertex_grad_var": vertex_var,
        "vertex_grad_var_x_s": float(vertex_var * step_s),
        "mean_grad_norm2": float(np.sum(g_mean * g_mean)),
        "modes": mode_table,
        "sample_extra": extras[-1] if extras else {},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Track 1 FD Gradient & Variance Audit")
    parser.add_argument("--reps", type=int, default=16)
    parser.add_argument("--backend", choices=["metal", "cpu"], default="metal")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    t0 = time.perf_counter()
    dev = sd_device_info() if args.backend == "metal" else "CPU"
    gt_v, gt_f = load_spot_gt()
    v_probe, f_probe, modes = make_probe_mesh_and_modes()
    u_ref = load_track1_target(DATA_DIR / "dirichlet_target.npz", gt_v, gt_f, backend=args.backend)
    fd_t1 = compute_fd_track1(v_probe, f_probe, u_ref, modes, backend=args.backend)

    configs = {
        "diffwos": lambda s: estimate_diffwos(v_probe, f_probe, u_ref, N_wos=1024, ell=0.002, seed=s, backend=args.backend),
        "drwalk_no_prior": lambda s: estimate_drwalk_dirichlet(
            v_probe, f_probe, u_ref, walks_box=1024, walks_pri=512, walks_adj=1024, Q_surface=2048,
            use_fvm_prior=False, curvature_correction=True, ell=0.002, seed=s, backend=args.backend,
        ),
        "drwalk_fvm_prior": lambda s: estimate_drwalk_dirichlet(
            v_probe, f_probe, u_ref, walks_box=384, walks_pri=256, walks_adj=384, Q_surface=2048,
            use_fvm_prior=True, fvm_grid_shape=(36, 22, 36), curvature_correction=True,
            surface_control=True, ell=0.002, seed=s, backend=args.backend,
        ),
    }
    t1_results = {}
    for idx, (mname, fn) in enumerate(configs.items()):
        grads, times, extras = [], [], []
        for k in range(args.reps):
            r = fn(810_000 + idx * 1000 + k)
            grads.append(r.grad_vertices)
            times.append(r.elapsed_s)
            extras.append(r.extra)
        t1_results[mname] = summarize_replicates(f"T1/{mname}", grads, times, modes, fd_t1, extras)

    payload = {
        "device": dev,
        "replicates": int(args.reps),
        "track1_dirichlet": {"fd_reference": fd_t1, "methods": t1_results},
        "total_audit_s": float(time.perf_counter() - t0),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"[track1_diffwos] Saved FD audit -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
