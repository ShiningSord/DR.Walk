#!/usr/bin/env python3
"""3D Mode-B Parameter-Dimension Scaling Benchmark (Fig. 8c, p in {126, 486, 1926, 7686}).

Benchmarks gradient wall-clock scaling and equal-wall accuracy across mesh resolutions
p = 3|V| in {126, 486, 1926, 7686} for:
  - Central Finite Differences (2p solves)
  - Forward-mode sensitivities O(p) (dense cubic-spline stencil projection)
  - Vanilla DiffWoS (nested walk-splat)
  - Vanilla Mode B (scalar adjoint, beta = 0)
  - DR.Walk Mode B (scalar adjoint + O(1) neural cubic B-spline control variates, 157 KB)

Usage:
  # Fast p=126 parity & timing smoke check (works with or without neural checkpoints)
  python3 -m experiments.icml_sculpt_3d.p_scaling.run_pscaling --mode smoke

  # Full p in {126, 486, 1926, 7686} sweep (matches Fig. 8c)
  python3 -m experiments.icml_sculpt_3d.p_scaling.run_pscaling --mode full --ckpt-dir ...
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import json
import os
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import torch

from .. import CHECKPOINTS_DIR, EXPERIMENT_DIR
from . import DATA_DIR
from .estimator import Budgets, FixedSurfaceModeB, NeuralLifts, cost_and_moments, fixed_surface, triangle_geometry
from .metal.backend import LBVH, box_primal_walks, ensure_metal_built, metal_device_info, philox_test
from .metal.mode_b import DiffWoSEstimator, _unbiased_loss, surface_quadrature
from .mode_a import profile_mode_a
from .models import resolve_pscaling_checkpoint
from .physics import G, M, canonical_sphere, config, problem, sha256, write_json

MESHES = (1, 2, 3, 4)
METHODS = ("vanilla_diffwos", "vanilla_mode_b", "diff_reswost_mode_b")
Q_SURFACE = 1280
WALK_COUNT = 256
ELL = 0.0015
K = 16


def _seeds(stage: int, level: int, count: int) -> np.ndarray:
    return np.random.SeedSequence(64977482, spawn_key=(stage, level)).generate_state(count, dtype=np.uint64)


def _save_array(path: Path, **arrays) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.stem + ".tmp.npz")
    np.savez_compressed(temporary, **arrays)
    os.replace(temporary, path)


def _load_target_faces() -> tuple[np.ndarray, dict[str, object]]:
    path = DATA_DIR / "spot_target.npz"
    if not path.is_file():
        raise FileNotFoundError(f"Missing locked target observations at {path}")
    with np.load(path) as saved:
        return saved["faces"].astype(np.float32), json.loads(str(saved["settings"]))


def _projections(vertices: np.ndarray) -> np.ndarray:
    cent = vertices.mean(axis=0)
    v = vertices - cent
    directions = [
        v,
        v * [1, 0, 0],
        v * [0, 1, 0],
        np.broadcast_to([0.22, 0.0, 0.0], v.shape),
        np.broadcast_to([0.0, 0.22, 0.0], v.shape),
        np.broadcast_to([0.0, 0.0, 0.22], v.shape),
    ]
    return np.stack(directions)


def finite_differences(material, vertices, faces, reference, level, *,
                       delta: float = 0.0005, walks: int = WALK_COUNT,
                       max_coords: int | None = None, backend: str = "metal") -> dict[str, object]:
    dimensions = vertices.size
    random = np.random.default_rng(_seeds(11, level, 1)[0])
    if max_coords is not None:
        coordinates = np.sort(random.choice(dimensions, min(max_coords, dimensions), replace=False))
    elif level == 1:
        coordinates = np.arange(dimensions)
    else:
        coordinates = np.sort(random.choice(dimensions, 32, replace=False))
    seeds = _seeds(12, level, len(coordinates))
    costs, entries = [], []
    batch_start = perf_counter()
    for coordinate, seed in zip(coordinates, seeds):
        losses = []
        for sign in (-1, 1):
            start = perf_counter()
            mesh_vertices = vertices.copy()
            mesh_vertices.flat[coordinate] += sign * delta
            mesh = LBVH.build(mesh_vertices, faces)
            stat = box_primal_walks(material, mesh, walks, seed=int(seed), backend=backend)
            losses.append(_unbiased_loss(stat.mean_y, stat.var_y, stat.n, reference.ravel()))
            costs.append(perf_counter() - start)
        entries.append((losses[1] - losses[0]) / (2 * delta))
    measured = perf_counter() - batch_start
    return {
        "measurement": "measured_full_2p" if len(coordinates) == dimensions else f"scaled_from_{len(coordinates)}_measured_coordinate_pairs",
        "required_signed_solves": 2 * dimensions,
        "signed_solves_measured": len(costs),
        "coordinates_measured": coordinates.tolist(),
        "walks_per_cell": walks,
        "delta": delta,
        "wall_s_measured": measured,
        "signed_solve_wall_s": costs,
        "s_per_signed_solve": measured / len(costs),
        "full_gradient_time_s": measured * (2 * dimensions) / len(costs),
        "common_random_numbers_per_coordinate": True,
        "sampled_gradient_entries": entries,
    }


def _costs(material, vertices, faces, reference, lifts, *, backend: str = "metal"):
    mesh = LBVH.build(vertices, faces)
    source = (box_primal_walks(material, mesh, 2048, seed=339455821, backend=backend).mean_y.reshape(6, M, M) - reference) / 6
    tri, normals, areas = triangle_geometry(vertices, faces)
    q = fixed_surface(tri, normals, areas, mesh, material.ell, Q_SURFACE, 48971, backend=backend)
    sdf = lifts.sdf(vertices, faces)
    primal, _, _ = lifts.primal_lift(sdf)
    adjoint, _, _ = lifts.adjoint_lift(sdf, source)
    detail, _ = cost_and_moments(material, mesh, q, source, primal, adjoint, walks=256, repeats=3, backend=backend)
    return [max(1.0, detail[name]["lifted_seconds_per_walk_over_base"]) for name in ("box", "primal", "adjoint")], detail


def _measurement(method, material, vertices, faces, reference, budget, seed, *, lifts, ratios,
                 quadrature=None, surface_control: bool = True, count: int = Q_SURFACE, backend: str = "metal"):
    tick = perf_counter()
    if method == "vanilla_diffwos":
        estimator = DiffWoSEstimator(
            vertices, faces, reference, k=material.k, sigma=material.sigma, h=material.h,
            ell=material.ell, epsilon=material.epsilon, N_wos=budget.box, backend=backend,
        )
    else:
        estimator = FixedSurfaceModeB(
            vertices, faces, reference, budgets=budget, count=count,
            lifts=lifts if method == "diff_reswost_mode_b" else None, cost_ratios=ratios,
            ell=material.ell, epsilon=material.epsilon, quadrature=quadrature,
            surface_control=surface_control, backend=backend,
        )
    prepared = perf_counter() - tick
    result = estimator.estimate(seed=int(seed))
    elapsed = perf_counter() - tick
    details: dict[str, object] = {"geometry_s": prepared, "estimator_s": result.timing_s}
    if method != "vanilla_diffwos":
        details["internal_ms"] = estimator.timings
        details["beta_active"] = [float(np.mean(beta > 0)) for beta in (result.beta_box, result.beta_u, result.beta_lam)]
        details["surface_queries"] = len(estimator.quadrature.points)
    return result.grad_vertices, elapsed, details


def ground_truth(material, vertices, faces, reference, level, lifts, ratios, out_dir: Path, *, backend: str = "metal"):
    mesh = LBVH.build(vertices, faces)
    rule = 3 if level <= 2 else 2
    quadrature = surface_quadrature(vertices, faces, mesh, material.ell, order=rule, backend=backend)
    eval_walks = 16_384 if level <= 2 else 8192
    settings = Budgets(
        box=16_384, primal=eval_walks, adjoint=eval_walks,
        pilot_box=256, pilot_primal=256, pilot_adjoint=256,
    )
    plain = (
        Budgets(box=12288, primal=16_384, adjoint=16_384)
        if level <= 2
        else Budgets(box=8192, primal=4096, adjoint=4096)
    )
    estimates, vanilla, timing = [], [], {}
    for name, budgets, out, seed_group in ((METHODS[2], settings, estimates, 20), (METHODS[1], plain, vanilla, 21)):
        timing[name] = []
        for seed in _seeds(seed_group, level, 3):
            gradient, elapsed, details = _measurement(
                name, material, vertices, faces, reference, budgets, seed,
                lifts=lifts, ratios=ratios, quadrature=quadrature, surface_control=False, backend=backend,
            )
            out.append(gradient)
            timing[name].append({"wall_s": elapsed, **details})
            print(f"V={len(vertices)} high-N {name} replicate {len(out)}/3 in {elapsed:.2f}s", flush=True)
    ours, other = np.stack(estimates), np.stack(vanilla)
    gradient = ours.mean(axis=0)
    directions = _projections(vertices)
    x = np.einsum("rvd,kvd->rk", ours, directions)
    y = np.einsum("rvd,kvd->rk", other, directions)
    difference = (x - y).mean(axis=0)
    error = np.sqrt((x.var(axis=0, ddof=1) + y.var(axis=0, ddof=1)) / len(x))
    z = np.divide(difference, error, out=np.zeros_like(error), where=error > 0)
    relative = np.linalg.norm(difference) / np.linalg.norm(x.mean(axis=0))
    rmse = np.sqrt(np.sum(ours.var(axis=0, ddof=1)) / len(ours)) / np.linalg.norm(gradient)
    destination = out_dir / f"reference_p{vertices.size}.npz"
    _save_array(
        destination, vertices=vertices, faces=faces, gradient=gradient, lifted_replicates=ours,
        vanilla_replicates=other, projection_directions=directions,
    )
    return {
        "file": destination.name,
        "quadrature_order": rule,
        "quadrature_count": len(quadrature.points),
        "lifted_budget_per_replicate": asdict(settings),
        "vanilla_budget_per_replicate": asdict(plain),
        "reference_replicates": 3,
        "relative_reference_mc_se": float(rmse),
        "projection_names": ["isotropic_scale", "x_stretch", "y_stretch", "x_translation", "y_translation", "z_translation"],
        "lifted_mean_projection": x.mean(axis=0).tolist(),
        "vanilla_mean_projection": y.mean(axis=0).tolist(),
        "projection_difference_se": error.tolist(),
        "projection_z": z.tolist(),
        "projection_relative_difference": float(relative),
        "projection_agreement": bool(relative < 0.06 and np.abs(z).max() < 4.5),
        "timing": timing,
        "primal_checkpoint_step": lifts.primal_meta["step"],
        "adjoint_checkpoint_step": lifts.adjoint_meta["step"],
    }


def _fixed_timing(material, vertices, faces, reference, level, lifts, ratios, *, backend: str = "metal"):
    same_work = {
        METHODS[0]: Budgets(box=WALK_COUNT),
        METHODS[1]: Budgets(box=WALK_COUNT),
        METHODS[2]: Budgets(box=WALK_COUNT, pilot_box=64, pilot_primal=96, pilot_adjoint=96),
    }
    results = {}
    for i, (name, budget) in enumerate(same_work.items()):
        keys = _seeds(31 + i, level, 4)
        _measurement(name, material, vertices, faces, reference, budget, keys[0], lifts=lifts, ratios=ratios, backend=backend)
        details = [
            _measurement(name, material, vertices, faces, reference, budget, seed, lifts=lifts, ratios=ratios, backend=backend)[1:]
            for seed in keys[1:]
        ]
        times = [item[0] for item in details]
        results[name] = {
            "measurement": "measured",
            "wall_s": times,
            "median_wall_s": median(times),
            "budgets": {"outer_walks_per_cell": budget.box} if i == 0 else asdict(budget),
            "starts": 6 * M**2 if i == 0 else Q_SURFACE,
            "details": [item[1] for item in details],
        }
    return results


def _equal_budget(method: str, scale: float) -> Budgets:
    def n(value: int, minimum: int) -> int:
        return max(minimum, int(value * scale / 8) * 8)
    if method == METHODS[0]:
        return Budgets(box=n(1024, 8))
    if method == METHODS[1]:
        return Budgets(box=n(160, 16), primal=n(1472, 16), adjoint=n(2304, 16))
    return Budgets(
        box=n(160, 48), primal=n(1040, 16), adjoint=n(1664, 16),
        pilot_box=32, pilot_primal=64, pilot_adjoint=96,
    )


def _equal_wall(material, vertices, faces, reference, level, g_ref, lifts, ratios, wall_budget,
                out_dir: Path, *, backend: str = "metal"):
    calibration = {}
    runs = {}
    for i, name in enumerate(METHODS):
        scale, pilots = 1.0, []

        def measure(budget, key):
            return _measurement(name, material, vertices, faces, reference, budget, key, lifts=lifts, ratios=ratios, backend=backend)

        tune_keys = _seeds(41 + i, level, 12)
        for tune in range(5):
            test_budget = _equal_budget(name, scale)
            times = [measure(test_budget, key)[1] for key in tune_keys[2 * tune:2 * tune + 2]]
            pilots.append({"scale": scale, "wall_s": times})
            if 0.84 * wall_budget <= median(times) <= 0.94 * wall_budget and max(times) < wall_budget:
                break
            scale *= 0.90 * wall_budget / max(median(times), 0.02)
        overrun_rounds = []
        for attempt in range(4):
            budget = _equal_budget(name, scale)
            keys = _seeds(51 + i + 10 * attempt, level, K)
            gradients, times, traces = [], [], []
            for seed in keys:
                gradient, elapsed, details = measure(budget, seed)
                gradients.append(gradient)
                times.append(elapsed)
                traces.append(details)
                if elapsed > wall_budget:
                    break
            if len(times) == K and max(times) <= wall_budget:
                break
            overrun_rounds.append({"scale": scale, "completed_calls": len(times), "maximum": max(times)})
            scale *= 0.90 * wall_budget / max(times)
        if len(times) != K or max(times) > wall_budget:
            raise RuntimeError(f"{name} at p={vertices.size} exceeded the {wall_budget:.3f}s deadline after tuning")
        gradient = np.stack(gradients)
        norm = np.linalg.norm(g_ref)
        g_norm = np.linalg.norm(gradient.reshape(K, -1), axis=1)
        baseline = np.einsum("kij,ij->k", gradient, g_ref) / (g_norm * norm)
        error = np.sum((gradient - g_ref)**2, axis=(1, 2)) / norm**2
        runs[name] = {
            "gradient": gradient,
            "wall_s": times,
            "rel_mse": error.tolist(),
            "cosine": baseline.tolist(),
            "mse_mean": float(error.mean()),
            "mse_se": float(error.std(ddof=1) / np.sqrt(K)),
            "cosine_mean": float(baseline.mean()),
            "cosine_se": float(baseline.std(ddof=1) / np.sqrt(K)),
            "mean_active_wall_s": float(np.mean(times)),
            "maximum_active_wall_s": max(times),
            "budget": {"outer_walks_per_cell": budget.box} if i == 0 else asdict(budget),
            "seeds": [int(key) for key in keys],
            "details": traces,
        }
        calibration[name] = {"timing_trials": pilots, "overrun_rounds": overrun_rounds}
        print(
            f"p={vertices.size} {name} rel. MSE {error.mean():.5g}, cosine {baseline.mean():.5f}, "
            f"active wall {np.mean(times):.3f}s / {wall_budget:.3f}s",
            flush=True,
        )
    comparison = {}
    ours = runs[METHODS[2]]
    for name in METHODS[:2]:
        ratio = runs[name]["mse_mean"] / ours["mse_mean"]
        rng = np.random.default_rng(_seeds(96, level, 1)[0])
        observed = np.asarray(runs[name]["rel_mse"])
        baseline = np.asarray(ours["rel_mse"])
        draws = observed[rng.integers(0, K, (4096, K))].mean(axis=1) / baseline[rng.integers(0, K, (4096, K))].mean(axis=1)
        comparison[name] = {
            "effective_mse_speedup": ratio,
            "95pct_bootstrap_ci": np.quantile(draws, [0.025, 0.975]).tolist(),
            "mse_times_active_wall_speedup": ratio * runs[name]["mean_active_wall_s"] / ours["mean_active_wall_s"],
        }
    destination = out_dir / f"equal_wall_p{vertices.size}.npz"
    _save_array(destination, **{name: runs[name].pop("gradient") for name in METHODS})
    return {
        "deadline_s": wall_budget,
        "calls_per_method": K,
        "calibration": calibration,
        "measurements": runs,
        "gradients_file": destination.name,
        "speedup_against": comparison,
        "our_mse_lower_than_both": all(value["effective_mse_speedup"] > 1 for value in comparison.values()),
    }


def _summary(results: dict) -> dict[str, object]:
    cases = [results["cases"][str(level)] for level in MESHES]
    p = np.array([case["p"] for case in cases], dtype=float)
    rows = []
    timing_keys = {
        "finite_differences": [case["finite_differences"]["full_gradient_time_s"] for case in cases],
    }
    if all("projected_time_s" in case.get("forward_diff_reswost_mode_a", {}) for case in cases):
        timing_keys["forward_diff_reswost_mode_a"] = [
            case["forward_diff_reswost_mode_a"]["projected_time_s"] for case in cases
        ]
    for name in METHODS:
        timing_keys[name] = [case["fixed_walk_timing"][name]["median_wall_s"] for case in cases]
    for case in cases:
        e = case["equal_wall"]
        rows.append({
            "p": case["p"],
            **{name: e["measurements"][name]["mse_mean"] for name in METHODS},
            "our_mse_lower_than_both": e["our_mse_lower_than_both"],
        })
    return {
        "wall_time_loglog_slopes": {
            name: float(np.polyfit(np.log(p), np.log(times), 1)[0])
            for name, times in timing_keys.items()
        },
        "max_over_min_fixed_time": {name: max(times) / min(times) for name, times in timing_keys.items()},
        "equal_wall_mse_by_p": rows,
        "all_projection_checks_pass": all(case["reference"]["projection_agreement"] for case in cases),
        "all_equal_wall_mse_wins": all(row["our_mse_lower_than_both"] for row in rows),
    }


def run_smoke(*, ckpt_dir: Path = CHECKPOINTS_DIR, out_path: Path, backend: str = "metal") -> dict[str, object]:
    """Fast p=126 parity and timing verification against locked reference_p126.npz."""
    t0 = perf_counter()
    ensure_metal_built()
    device_name = metal_device_info() if backend == "metal" else "CPU"
    print(f"[p-scaling smoke] device={device_name}, backend={backend}", flush=True)

    # 1. Philox bit-exact parity check
    counters = np.zeros((32, 4), dtype=np.uint32)
    counters[:, 0] = np.arange(32, dtype=np.uint32)
    cpu_p = philox_test(counters, keys=(12345, 67890), backend="cpu")
    if backend == "metal":
        gpu_p = philox_test(counters, keys=(12345, 67890), backend="metal")
        if not np.array_equal(cpu_p, gpu_p):
            raise RuntimeError("Philox CPU/GPU mismatch in p_scaling Metal engine")

    material = replace(problem(), ell=ELL)
    reference, _ = _load_target_faces()
    with np.load(DATA_DIR / "reference_p126.npz") as ref_npz:
        vertices = ref_npz["vertices"].astype(np.float64)
        faces = ref_npz["faces"].astype(np.int64)
        g_ref = ref_npz["gradient"].astype(np.float64)
        dirs = ref_npz["projection_directions"].astype(np.float64)
    p = vertices.size
    ref_norm = float(np.linalg.norm(g_ref))
    ref_proj = np.einsum("vd,kvd->k", g_ref, dirs)

    # 2. Vanilla DiffWoS & Vanilla Mode B at p=126 (zero checkpoints needed)
    smoke_counts = 320
    b_diffwos = Budgets(box=128)
    b_modeb = Budgets(box=128, primal=256, adjoint=256)
    results: dict[str, object] = {}

    for name, bud in (("vanilla_diffwos", b_diffwos), ("vanilla_mode_b", b_modeb)):
        g, wall_s, det = _measurement(
            name, material, vertices, faces, reference, bud, seed=20261,
            lifts=None, ratios=(1.7, 1.9, 1.8), count=smoke_counts, backend=backend,
        )
        cos = float(np.sum(g * g_ref) / (np.linalg.norm(g) * ref_norm))
        rel_mse = float(np.sum((g - g_ref)**2) / (ref_norm**2))
        proj = np.einsum("vd,kvd->k", g, dirs)
        proj_cos = float(np.dot(proj, ref_proj) / (np.linalg.norm(proj) * np.linalg.norm(ref_proj)))
        results[name] = {
            "wall_s": float(wall_s),
            "cosine_vs_ref": cos,
            "proj_cosine_vs_ref": proj_cos,
            "rel_mse_vs_ref": rel_mse,
            "details": det,
        }
        print(
            f"  [{name:19s}] p={p} wall={wall_s:.3f}s | cos={cos:.4f} | proj_cos={proj_cos:.4f} | rel_mse={rel_mse:.4f}",
            flush=True,
        )

    # 3. Optional Neural Mode B check if pscaling checkpoints are present
    has_ckpts = (
        resolve_pscaling_checkpoint("primal", ckpt_dir) is not None
        and resolve_pscaling_checkpoint("adjoint", ckpt_dir) is not None
    )
    if has_ckpts:
        torch_dev = "mps" if (backend == "metal" and torch.backends.mps.is_available()) else "cpu"
        lifts = NeuralLifts(ckpt_dir, device=torch_dev)
        b_neural = Budgets(box=128, primal=256, adjoint=256, pilot_box=32, pilot_primal=64, pilot_adjoint=64)
        g, wall_s, det = _measurement(
            "diff_reswost_mode_b", material, vertices, faces, reference, b_neural, seed=20262,
            lifts=lifts, ratios=(1.7, 1.9, 1.8), count=smoke_counts, backend=backend,
        )
        cos = float(np.sum(g * g_ref) / (np.linalg.norm(g) * ref_norm))
        rel_mse = float(np.sum((g - g_ref)**2) / (ref_norm**2))
        proj = np.einsum("vd,kvd->k", g, dirs)
        proj_cos = float(np.dot(proj, ref_proj) / (np.linalg.norm(proj) * np.linalg.norm(ref_proj)))
        results["diff_reswost_mode_b"] = {
            "wall_s": float(wall_s),
            "cosine_vs_ref": cos,
            "proj_cosine_vs_ref": proj_cos,
            "rel_mse_vs_ref": rel_mse,
            "details": det,
        }
        print(
            f"  [{'diff_reswost_mode_b':19s}] p={p} wall={wall_s:.3f}s | cos={cos:.4f} | proj_cos={proj_cos:.4f} | rel_mse={rel_mse:.4f}",
            flush=True,
        )
    else:
        print(
            "  [diff_reswost_mode_b] skipped (pscaling_{primal,adjoint}_op.pt not found in ckpt-dir; "
            "run setup_checkpoints.py --local-source ... to enable neural lift smoke)",
            flush=True,
        )

    # 4. 4-coordinate central FD spot check at p=126
    fd_rec = finite_differences(material, vertices, faces, reference, level=1, walks=64, max_coords=4, backend=backend)
    results["fd_spot_check"] = {
        "coords_measured": len(fd_rec["coordinates_measured"]),
        "projected_full_2p_s": float(fd_rec["full_gradient_time_s"]),
    }
    print(f"  [central_fd_spot    ] p={p} 4 coords measured -> projected full 2p = {fd_rec['full_gradient_time_s']:.2f}s", flush=True)

    # 5. Mode-A Metal shader smoke check (MPS-only; cleanly skipped under --backend cpu)
    can_mode_a = backend == "metal" and torch.backends.mps.is_available() and hasattr(torch.mps, "compile_shader")
    if can_mode_a:
        ma_rec = profile_mode_a(
            material, vertices, faces, LBVH.build(vertices, faces),
            walks=16, probes=256, repeats=2,
        )
        results["mode_a_smoke"] = {
            "p": int(ma_rec["p"]),
            "walks_per_cell": int(ma_rec["walks_per_cell"]),
            "projected_time_s": float(ma_rec["projected_time_s"]),
            "instrumented_shared_walks_s": float(ma_rec["instrumented_shared_walks_s"]),
            "exact_site_channel_evaluations": int(ma_rec["exact_site_channel_evaluations"]),
        }
        print(
            f"  [mode_a_mps_smoke   ] p={p} walks=16 projected={ma_rec['projected_time_s']:.3f}s | "
            f"shared_walks={ma_rec['instrumented_shared_walks_s']:.3f}s | "
            f"site_ch_evals={ma_rec['exact_site_channel_evaluations']:,}",
            flush=True,
        )
    else:
        results["mode_a_smoke"] = {
            "skipped": True,
            "reason": f"Mode-A Metal shader profiling requires --backend metal + PyTorch MPS compile_shader (got backend={backend})",
        }
        print(f"  [mode_a_mps_smoke   ] skipped (MPS-only; backend={backend})", flush=True)

    payload = {
        "mode": "smoke",
        "device": device_name,
        "backend": backend,
        "p": int(p),
        "neural_checkpoints_present": bool(has_ckpts),
        "elapsed_s": float(perf_counter() - t0),
        "methods": results,
    }
    write_json(out_path, payload)
    print(f"[p-scaling smoke] Saved: {out_path} ({payload['elapsed_s']:.2f}s)", flush=True)
    return payload


def run_full(args: argparse.Namespace) -> None:
    torch.set_num_threads(4)
    ensure_metal_built()
    material = replace(problem(), ell=ELL)
    reference, target = _load_target_faces()
    backend = args.backend
    device_name = metal_device_info() if backend == "metal" else "CPU"
    settings = {
        "physics": config(),
        "device": device_name,
        "torch": str(torch.__version__),
        "grid": G,
        "ell": ELL,
        "target": target,
        "fixed_walks_per_cell": WALK_COUNT,
        "surface_queries": Q_SURFACE,
        "equal_wall_s": args.wall_budget,
        "K": K,
    }
    destination = args.out
    out_dir = destination.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        results = json.loads(destination.read_text(encoding="utf-8"))
        if results["settings"] != settings:
            raise ValueError("p-scaling settings differ from the saved run")
    else:
        results = {
            "settings": settings,
            "cases": {},
            "conventions": {
                "timing": "Synchronized end-to-end wall clock including geometry construction, walks, and any MPS inference and spline prefilter",
                "mode_a": "Projected stencil portion anchored to measured all-channel kernels and counted events along real shared walks",
                "unbiasedness": "Independent pilots and walk streams preserve the fixed normal-offset estimands. The offset, mesh discretization, and walk numerical stopping tolerances approximate the continuous shape derivative",
                "surface": "Exactly 1,280 randomized area-stratified surface starts per measured Mode B call. The neural method integrates its triangle-constant control analytically and walks the residual",
                "complexity": "The walk count and number of transported adjoints are independent of p. BVH construction and writing p gradient coordinates still depend on mesh size",
                "equal_wall": "Active wall time only. For each method, fixed counts are selected on disjoint timing seeds, and all 16 accepted calls finish within the same deadline",
            },
        }
    want_reference = args.stage in ("reference", "benchmark", "all")
    torch_dev = "mps" if (backend == "metal" and torch.backends.mps.is_available()) else "cpu"
    lifts = NeuralLifts(args.ckpt_dir, device=torch_dev) if want_reference else None
    ratios = [1.7, 1.9, 1.8]
    if want_reference:
        if "spline_cost" not in results or args.stage in ("benchmark", "all"):
            cv, cf = canonical_sphere(3)
            ratios, detail = _costs(material, cv, cf, reference, lifts, backend=backend)
            results["spline_cost"] = {"ratios": ratios, "measurements": detail}
        ratios = results["spline_cost"]["ratios"]
    for level in MESHES if args.level is None else (args.level,):
        vertices, faces = canonical_sphere(level)
        p = vertices.size
        key = str(level)
        case = results["cases"].setdefault(
            key, {"subdivisions": level, "p": p, "vertices": len(vertices), "triangles": len(faces)}
        )
        print(f"p-scaling subdiv={level}, V={len(vertices)}, F={len(faces)}, p={p}", flush=True)
        if args.stage in ("independent", "all"):
            if "finite_differences" not in case:
                case["finite_differences"] = finite_differences(material, vertices, faces, reference, level, backend=backend)
                write_json(destination, results)
            if "forward_diff_reswost_mode_a" not in case:
                can_mode_a = (
                    backend == "metal"
                    and torch.backends.mps.is_available()
                    and hasattr(torch.mps, "compile_shader")
                )
                if not can_mode_a:
                    print(
                        f"  [mode_a] Skipping MPS-only Mode-A profiling at p={p} "
                        f"(backend={backend}, mps_compile_shader={torch.backends.mps.is_available() and hasattr(torch.mps, 'compile_shader')})",
                        flush=True,
                    )
                    case["forward_diff_reswost_mode_a"] = {
                        "skipped": True,
                        "reason": "Mode-A dense cubic-spline profiling requires --backend metal with PyTorch MPS compile_shader",
                        "p": p,
                    }
                else:
                    case["forward_diff_reswost_mode_a"] = profile_mode_a(
                        material, vertices, faces, LBVH.build(vertices, faces), walks=WALK_COUNT,
                    )
                write_json(destination, results)
        if want_reference and "reference" not in case:
            case["reference"] = ground_truth(material, vertices, faces, reference, level, lifts, ratios, out_dir, backend=backend)
            write_json(destination, results)
        if args.stage in ("benchmark", "all"):
            if "fixed_walk_timing" not in case:
                case["fixed_walk_timing"] = _fixed_timing(material, vertices, faces, reference, level, lifts, ratios, backend=backend)
                case["fixed_timing_spline_cost_ratios"] = ratios
                write_json(destination, results)
            if "equal_wall" not in case:
                ref_path = out_dir / case["reference"]["file"]
                if not ref_path.is_file():
                    ref_path = DATA_DIR / case["reference"]["file"]
                with np.load(ref_path) as data:
                    ref_v = data["vertices"].astype(np.float64)
                    ref_f = data["faces"].astype(np.int64)
                    if (
                        ref_v.shape != vertices.shape
                        or ref_f.shape != faces.shape
                        or not np.allclose(ref_v, vertices, atol=1e-7, rtol=0.0)
                        or not np.array_equal(ref_f, faces)
                    ):
                        raise ValueError(
                            f"Vertex/face ordering mismatch between active mesh and {ref_path.name}; "
                            "refusing to compare gradients across misaligned vertex indices."
                        )
                    gradient = data["gradient"]
                case["equal_wall"] = _equal_wall(
                    material, vertices, faces, reference, level, gradient, lifts, ratios, args.wall_budget,
                    out_dir, backend=backend,
                )
                case["equal_wall_spline_cost_ratios"] = ratios
                assert lifts is not None and lifts.primal_path is not None and lifts.adjoint_path is not None
                case["benchmark_checkpoints"] = {
                    "primal_step": lifts.primal_meta["step"],
                    "adjoint_step": lifts.adjoint_meta["step"],
                    "primal_sha256": sha256(lifts.primal_path),
                    "adjoint_sha256": sha256(lifts.adjoint_path),
                }
                write_json(destination, results)
    required = {"finite_differences", "forward_diff_reswost_mode_a", "reference", "fixed_walk_timing", "equal_wall"}
    if all(required <= results["cases"].get(str(level), {}).keys() for level in MESHES):
        results["summary"] = _summary(results)
        write_json(destination, results)
        print(json.dumps(results["summary"], indent=2), flush=True)


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    cli.add_argument("--stage", choices=("independent", "reference", "benchmark", "all"), default="all")
    cli.add_argument("--wall-budget", type=float, default=1.0)
    cli.add_argument("--ckpt-dir", type=Path, default=CHECKPOINTS_DIR)
    cli.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output JSON path (defaults to outputs/pscaling/pscaling_{smoke|results}.json)",
    )
    cli.add_argument("--level", type=int, choices=MESHES, default=None)
    cli.add_argument("--backend", choices=("metal", "cpu"), default="metal")
    args = cli.parse_args()

    if args.mode == "smoke":
        out_path = args.out or (EXPERIMENT_DIR / "outputs" / "pscaling" / "pscaling_smoke.json")
        run_smoke(ckpt_dir=args.ckpt_dir, out_path=out_path, backend=args.backend)
    else:
        args.out = args.out or (EXPERIMENT_DIR / "outputs" / "pscaling" / "pscaling_results.json")
        run_full(args)


if __name__ == "__main__":
    main()
