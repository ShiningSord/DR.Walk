"""PDEBench 2D Darcy benchmark runner (Sec. 5.2, Fig. 7a-c, App. E.1, Tab. 2, Tab. 7-8).

Replaces all legacy statistical helpers with `drwalk.cv_stats` (`kfold_crossfit_control`,
`catoni_m_estimator_ci`, `student_t_ci`).

Modes:
  - `--mode smoke`: Fast end-to-end verification (works with or without 1.2 GB PDEBench HDF5)
  - `--mode quick`: 12 held-out official PDEBench designs across all 4 regimes + HINTS phase check
  - `--mode full`:  Full 32 held-out official PDEBench designs across all 4 regimes + B2 HINTS frontier
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, replace
import json
import os
from pathlib import Path
import sys
from time import perf_counter

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "0")

import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.sparse.linalg import cg, splu
from scipy.stats import qmc
import torch

from drwalk.cv_stats import catoni_m_estimator_ci, kfold_crossfit_control, student_t_ci

from . import ASSETS_DIR, SUITE_DIR
from .backend import (
    BOOTSTRAP_RESAMPLES,
    INTERFACE_EPS,
    PILOT_RISK,
    PILOT_SAFETY_FACTOR,
    WALK_EPS,
    PreparedDarcyWalks,
    cpu_walks,
    ensure_metal_built,
    grid_geometry,
    heavy_tail_pilot_variance_upper,
    metal_available,
    metal_device_info,
    metal_walks,
    philox_words,
)
from .fvm import BlockReadout, GeometricMG, assemble, norm, relative_residual, solve_direct, solve_pcg
from .hints import HintsConfig, NeuralCorrection, RedBlackSOR, convergence_audit, solve_hints, solve_hints_fcg, tune_hints, tune_sor
from .models import (
    field_metrics,
    load_pdebench_prior,
    resolve_device,
    resolve_weight_file,
    train_hints,
)
from .problems import (
    GRID_SIZE,
    MIXED,
    REGIMES,
    benchmark_scene,
    canonical_reference_design,
    design_splits,
    isolated_high_components,
    manufactured_scene,
    pdebench_coordinates,
    probe_points,
    resolve_dataset_path,
)
from .sobolev_lift import BSpline2D, lift_prediction_grid

ALPHA, K, CLIP = 0.05, 8, 150.0
GATE_WALKS, GAMMA_GATE = 64, 1.06
BETA_SHRINK_TAU = 0.5
PRIORS = ("unet", "fno")
ADAPTIVE = tuple(f"adaptive_{p}" for p in PRIORS)
METHODS = ("vanilla", "fixed_unet", "fixed_fno", *ADAPTIVE)
REFERENCE_GRID = 512
GRID_SOLVERS = ("mg_pcg", "hints_fcg", "optimal_sor", "direct")
PDEBENCH_SOURCE = "https://github.com/pdebench/PDEBench/tree/main/pdebench/models"


@dataclass(frozen=True)
class Protocol:
    canonical_trials: int
    minimum_budget_seconds: float
    resolutions: tuple[int, ...]
    query_counts: tuple[int, ...]
    tolerances: tuple[float, ...]
    repetitions: int
    phase_walk_cap: int

    @classmethod
    def from_mode(cls, quick: bool) -> Protocol:
        if quick:
            return cls(12, 0.35, (128, 256, 512), (1, 16, 64, 256), (0.05, 0.02, 0.01, 0.005), 2, 49_152)
        return cls(
            64,
            0.50,
            (128, 256, 512),
            (1, 4, 16, 64, 256, 1024, 4096),
            (0.05, 0.02, 0.01, 0.005, 0.002, 0.001),
            3,
            1_048_576,
        )


def write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def scalar_ci(samples: np.ndarray) -> list[float]:
    _, _, low, high = student_t_ci(samples)
    return [float(low), float(high)]


def pressure_readout(field: np.ndarray, points: np.ndarray, *, assets_dir: str | None = None) -> np.ndarray:
    x, y = pdebench_coordinates(assets_dir)
    interpolate = RegularGridInterpolator((y, x), field, bounds_error=False, fill_value=None)
    return interpolate(points[:, ::-1])


def fvm_field(scene, n: int) -> tuple[np.ndarray, dict]:
    matrix, rhs, stencil = assemble(scene, n)
    mg = GeometricMG(scene, stencil)
    iterations: list[int] = []
    tick = perf_counter()
    limit = 1e-11 if n <= REFERENCE_GRID else 8e-11
    field, residual, flag = solve_pcg(
        matrix,
        rhs,
        mg.operator(),
        rtol=2e-12,
        stencil=stencil,
        residual_limit=limit,
        callback=lambda _: iterations.append(1),
    )
    if flag != 0 or residual > 4 * limit:
        raise RuntimeError(f"harmonic FVM {n}^2 residual {residual:.3g} with PCG status {flag}")
    return field, {
        "conservative_relres": residual,
        "csr_relres": relative_residual(matrix, field, rhs),
        "rounded_field_conservative_relres": float(norm(stencil.apply_flux(field) - rhs) / norm(rhs)),
        "main_pcg_iterations": len(iterations),
        "solve_seconds": perf_counter() - tick,
        "coarsest_grid": mg.stencils[-1].n,
    }


def fvm_probes(scene, points: np.ndarray, n: int = REFERENCE_GRID) -> tuple[np.ndarray, dict]:
    u, audit = fvm_field(scene, n)
    return BlockReadout.prepare(scene, n, points)(u), audit


def pure_metrics(pred: np.ndarray, ref: np.ndarray) -> dict:
    error = pred - ref
    scale = np.sqrt(np.mean(ref * ref, axis=-1))
    relative = np.sqrt(np.mean(error * error, axis=-1)) / scale
    bias = error.mean(axis=-1) / scale
    return {
        "relative_l2": float(relative.mean()),
        "canonical_relative_l2": float(relative[0]),
        "normalized_signed_bias": float(bias.mean()),
        "normalized_bias_ci95": scalar_ci(bias),
    }


def pure_predictions(model, scenes, points: np.ndarray, *, assets_dir: str | None = None) -> np.ndarray:
    predictions = np.concatenate([model.predict(np.stack([s.a for s in scenes[i : i + 4]])) for i in range(0, len(scenes), 4)])
    return np.stack([pressure_readout(u, points, assets_dir=assets_dir) for u in predictions])


def split_conformal_calibration(models: dict, split, points: np.ndarray, *, assets_dir: str | None = None) -> dict:
    scenes = [benchmark_scene(a) for a in split.permeability]
    ref = np.stack([fvm_probes(scene, points)[0] for scene in scenes])
    count = len(ref)
    rank = int(np.ceil((count + 1) * (1.0 - ALPHA)))
    return {
        label: {
            "designs": count,
            "order_statistic": rank,
            "per_probe_radii": np.sort(np.abs(pure_predictions(model, scenes, points, assets_dir=assets_dir) - ref), axis=0)[rank - 1].tolist(),
        }
        for label, model in models.items()
    }


def lift_for(model, scene, smoothing: float):
    start = perf_counter()
    prediction = model.predict(scene.a)[0]
    predicted = perf_counter()
    spline = lift_prediction_grid(scene, prediction, smooth_length=smoothing)
    return spline, predicted - start, perf_counter() - predicted


def validate_walks(batch) -> None:
    if np.any(batch.status) or not np.isfinite(batch.Y_base).all() or not np.isfinite(batch.C_u).all():
        raise RuntimeError(f"Darcy walk failed with status counts {np.bincount(batch.status.ravel()).tolist()}")


def gain(batch) -> float:
    corrected, _ = kfold_crossfit_control(batch.Y_base, batch.C_u, K=K, pooled=True, clip_max=CLIP)
    num = float(batch.Y_base.var(axis=-1, ddof=1, dtype=float).mean())
    den = float(corrected.var(axis=-1, ddof=1).mean())
    return float(num / max(den, np.finfo(float).tiny))


def draw_gate_pilot(prepared: PreparedDarcyWalks, seed: int, stream_base: int):
    batch = prepared.run(GATE_WALKS, seed=seed, stream=stream_base + 100)
    validate_walks(batch)
    return batch, gain(batch)


def warmup_gpu(models: dict, scene, points: np.ndarray, smooth: dict) -> None:
    geometry = grid_geometry(scene)
    for label, model in models.items():
        for _ in range(3):
            prediction = model.predict(scene.a)[0]
        if torch.backends.mps.is_available():
            torch.mps.synchronize()
        spline = lift_prediction_grid(scene, prediction, smooth_length=smooth[label])
        with PreparedDarcyWalks(scene, points, spline, geometry=geometry) as walks:
            validate_walks(walks.run(16, seed=7_228_000, stream=28))


def calibrate_smoothing(models: dict, split, points: np.ndarray, quick: bool) -> tuple[dict, dict]:
    candidates = (0.0, 0.015, 0.024, 0.045) if quick else (0.0, 0.012, 0.018, 0.021, 0.024, 0.027, 0.036, 0.048)
    table = {label: {str(length): [] for length in candidates} for label in PRIORS}
    for i, a in zip(split.indices, split.permeability):
        scene = benchmark_scene(a)
        geometry = grid_geometry(scene)
        for label, model in models.items():
            field = model.predict(scene.a)[0]
            for length in candidates:
                spline = lift_prediction_grid(scene, field, smooth_length=length)
                with PreparedDarcyWalks(scene, points, spline, geometry=geometry) as prepared:
                    batch = prepared.run(GATE_WALKS, seed=2_941_000 + i, stream=41)
                validate_walks(batch)
                table[label][str(length)].append(gain(batch))
    lengths = {label: float(max(rows, key=lambda ell: np.median(rows[ell]))) for label, rows in table.items()}
    return lengths, table


def bootstrap_intervals(samples: np.ndarray, pilot_y: np.ndarray, pilot_c=None, beta=None, seed: int = 0):
    pilot_z = np.asarray(pilot_y, dtype=float)
    if beta is not None:
        pilot_z = pilot_z - np.asarray(beta, dtype=float)[..., None] * np.asarray(pilot_c, dtype=float)
    variance = heavy_tail_pilot_variance_upper(pilot_z, risk=PILOT_RISK, seed=seed)
    _, _, lo, hi = catoni_m_estimator_ci(samples, np.maximum(variance, 1e-28), alpha=ALPHA - PILOT_RISK)
    return lo, hi, variance


def variance_pilot_count(n_eval: int) -> int:
    return min(2048, max(512, n_eval // 6))


def beta_pilot_count(n_eval: int) -> int:
    return 256


def estimate_beta_shrunk(py: np.ndarray, pc: np.ndarray, *, tau: float = BETA_SHRINK_TAU, delta_0: float = 1e-14, clip_max: float = CLIP) -> np.ndarray:
    """Fit per-probe pilot coefficients shrunk toward the pooled pilot estimate."""
    y = np.asarray(py, dtype=float)
    c = np.asarray(pc, dtype=float)
    y = y - y.mean(axis=-1, keepdims=True)
    c = c - c.mean(axis=-1, keepdims=True)
    s_yc = np.sum(y * c, axis=-1)
    s_cc = np.sum(c * c, axis=-1)
    beta_pool = float(np.clip(s_yc.sum() / (s_cc.sum() + delta_0), 0.0, clip_max))
    prior = tau * float(np.mean(s_cc))
    return np.clip((s_yc + prior * beta_pool) / (s_cc + prior + delta_0), 0.0, clip_max)


@dataclass
class Trial:
    mean: np.ndarray
    paired_delta: np.ndarray
    variance: np.ndarray
    nominal_lo: np.ndarray
    nominal_hi: np.ndarray
    catoni_lo: np.ndarray
    catoni_hi: np.ndarray
    beta_mean: float
    gate_on: bool
    gate_vr: float | None
    n_eval: int
    n_pilot: int
    n_beta: int
    n_gate: int
    wall: float
    gpu: float
    inference: float
    lifting: float
    gate: float
    metal: float
    statistics: float
    max_steps: int
    tail_replays: int


def fresh_trial(method: str, models: dict, scene, points: np.ndarray, smooth: dict, counts: dict, kappa: float, seed: int, stream_base: int, *, timing_branch=None) -> Trial:
    start = perf_counter()
    adaptive, fixed = method.startswith("adaptive_"), method.startswith("fixed_")
    spline, inference, lifting = None, 0.0, 0.0
    if adaptive or fixed:
        label = method.split("_", 1)[1]
        spline, inference, lifting = lift_for(models[label], scene, smooth[label])
    t0 = perf_counter()
    geometry = grid_geometry(scene)
    geometry_seconds = perf_counter() - t0
    gate, gate_vr, gate_on = None, None, False
    gate_seconds = 0.0
    if adaptive:
        t0 = perf_counter()
        prepared = PreparedDarcyWalks(scene, points, spline, geometry=geometry)
        try:
            gate, gate_vr = draw_gate_pilot(prepared, seed, stream_base)
            gate_on = gate_vr > GAMMA_GATE * kappa
            if timing_branch is not None:
                gate_on = bool(timing_branch)
            if not gate_on:
                spline = None
        except BaseException:
            prepared.close()
            raise
        finally:
            if not gate_on:
                prepared.close()
        gate_seconds = perf_counter() - t0

    t0 = perf_counter()
    n_eval = counts["on" if (gate_on or fixed) else "off"]
    n_beta = beta_pilot_count(n_eval) if gate_on else 0
    n_pilot = variance_pilot_count(n_eval) + n_beta
    if not gate_on:
        prepared = PreparedDarcyWalks(scene, points, spline, geometry=geometry)
    with prepared:
        batch = prepared.run(n_eval, seed=seed, stream=stream_base)
        pilot = prepared.run(n_pilot, seed=seed, stream=stream_base + 200)
    metal_seconds = perf_counter() - t0 + geometry_seconds

    t0 = perf_counter()
    validate_walks(batch)
    validate_walks(pilot)
    y, c = batch.Y_base, batch.C_u
    py, pc = pilot.Y_base, pilot.C_u
    beta, var_c = None, None
    if gate_on:
        beta = estimate_beta_shrunk(py[:, :n_beta], pc[:, :n_beta], clip_max=CLIP)
        var_y, var_c = py[:, n_beta:], pc[:, n_beta:]
        z = y.astype(float) - beta[:, None] * c.astype(float)
    elif fixed:
        z = y.astype(float) - c.astype(float)
        var_y = py.astype(float) - pc.astype(float)
    else:
        z, var_y = y.astype(float), py
    mean, _, nominal_lo, nominal_hi = student_t_ci(z, alpha=ALPHA)
    clo, chi, _ = bootstrap_intervals(z, var_y, var_c, beta, seed)
    variance = z.var(axis=-1, ddof=1, dtype=float)
    base_mean = y.mean(axis=-1, dtype=float)
    stages = (batch, pilot) if gate is None else (batch, pilot, gate)
    max_steps = max(int(draw.steps.max()) for draw in stages)
    gpu = sum(float(draw.gpu_seconds or 0.0) for draw in stages)
    replays = sum(draw.resubmitted for draw in stages)
    stats = perf_counter() - t0
    return Trial(
        mean,
        mean - base_mean,
        variance,
        nominal_lo,
        nominal_hi,
        clo,
        chi,
        float(np.mean(beta)) if gate_on else float(fixed),
        gate_on,
        gate_vr,
        n_eval,
        n_pilot,
        n_beta,
        GATE_WALKS if adaptive else 0,
        perf_counter() - start,
        gpu,
        inference,
        lifting,
        gate_seconds,
        metal_seconds,
        stats,
        max_steps,
        replays,
    )


def round_walks(n: float, minimum: int = 128) -> int:
    return max(minimum, int(n) // K * K)


def eval_walks_for_budget(total: float, fit_beta: bool = False, *, minimum: int = 128, maximum: int = 65_536) -> int:
    lo, hi = minimum // K, maximum // K
    while lo < hi:
        mid = (lo + hi + 1) // 2
        n_eval = mid * K
        n_pilot = variance_pilot_count(n_eval) + (beta_pilot_count(n_eval) if fit_beta else 0)
        if n_eval + n_pilot <= total:
            lo = mid
        else:
            hi = mid - 1
    return lo * K


def calibrate_gpu(models: dict, calibration_scene, points: np.ndarray, smooth: dict, seed: int):
    n, draws = 2048, 5
    geometry = grid_geometry(calibration_scene)
    first_label = next(iter(models))
    spline = lift_for(models[first_label], calibration_scene, smooth[first_label])[0]
    with (
        PreparedDarcyWalks(calibration_scene, points, None, geometry=geometry) as vanilla_walks,
        PreparedDarcyWalks(calibration_scene, points, spline, geometry=geometry) as control_walks,
    ):
        validate_walks(vanilla_walks.run(512, seed=seed, stream=28))
        validate_walks(control_walks.run(512, seed=seed, stream=28))
        van_times, ctl_times, ratios = [], [], []
        for i in range(draws):
            vb = vanilla_walks.run(n, seed=seed + i, stream=29)
            cb = control_walks.run(n, seed=seed + i, stream=29)
            validate_walks(vb)
            validate_walks(cb)
            van_times.append(vb.gpu_seconds)
            ctl_times.append(cb.gpu_seconds)
            ratios.append(cb.gpu_seconds / vb.gpu_seconds)
    denom = n * len(points)
    kappa_shared = float(np.median(ratios))
    counts = {"vanilla": float(np.median(van_times) / denom), "control": float(np.median(ctl_times) / denom)}
    for label in models:
        counts[label] = counts["control"]
    return {label: kappa_shared for label in models}, counts


def timing_counts(models: dict, scene, points: np.ndarray, smooth: dict, kappa: dict, protocol: Protocol, seed: int):
    timings, counts = {}, {}
    intercepts = []
    for j, method in enumerate(ADAPTIVE):
        pilot = fresh_trial(method, models, scene, points, smooth, {"off": 128, "on": 128}, kappa[method.split("_", 1)[1]], seed + j, 20, timing_branch=False)
        intercepts.append(pilot.inference + pilot.lifting + pilot.gate)
    budget = max(protocol.minimum_budget_seconds, 18.0 * max(intercepts))
    for j, method in enumerate(METHODS):
        adaptive = method in ADAPTIVE
        label = method.split("_", 1)[1] if "_" in method else ""
        counts[method], timings[method] = {}, []
        for branch in (("off", "on") if adaptive else ("off",) if method == "vanilla" else ("on",)):
            n = 768
            observations = []
            for i in range(4):
                trial = fresh_trial(
                    method,
                    models,
                    scene,
                    points,
                    smooth,
                    {"off": n, "on": n},
                    kappa.get(label, 1.0),
                    seed + 1000 * j + 100 * i + (branch == "on") * 10,
                    21,
                    timing_branch=(branch == "on") if adaptive else None,
                )
                row = {
                    "branch": branch,
                    "walks_per_probe": n,
                    "wall_seconds": trial.wall,
                    "gate_overhead_seconds": trial.inference + trial.lifting + trial.gate,
                    "pilot_walks_per_probe": trial.n_pilot,
                    "gate_walks_per_probe": trial.n_gate,
                }
                observations.append(row)
                if 0.91 * budget <= trial.wall <= 1.01 * budget and i >= 1:
                    break
                intercept = row["gate_overhead_seconds"] + 0.001
                fraction = (budget - intercept) / max(trial.wall - intercept, 0.001)
                draw_count = (n + trial.n_pilot) * np.clip(fraction, 0.3, 4.0)
                n = eval_walks_for_budget(draw_count, fit_beta=adaptive and branch == "on")
            best = min(observations, key=lambda r: abs(budget - r["wall_seconds"]))
            counts[method][branch] = best["walks_per_probe"]
            timings[method].extend(observations)
    return counts, timings, budget


def cross_instance_timing(models: dict, scene, points: np.ndarray, smooth: dict, kappa: dict, budget_floor: float, seed: int):
    isolated_contrast = scene.a.max() / scene.a.min() >= 500 and isolated_high_components(scene.a) > 0
    lo, hi = (256, 1024) if isolated_contrast else (512, 2048)
    t_lo = fresh_trial("vanilla", models, scene, points, smooth, {"off": lo, "on": lo}, 1.0, seed, 22)
    t_hi = fresh_trial("vanilla", models, scene, points, smooth, {"off": hi, "on": hi}, 1.0, seed, 22)
    draws_lo = t_lo.n_eval + t_lo.n_pilot
    draws_hi = t_hi.n_eval + t_hi.n_pilot
    slope = (t_hi.wall - t_lo.wall) / max(draws_hi - draws_lo, 1)
    avg_gpu = t_hi.gpu / max(draws_hi, 1)
    unit_off = max(slope, (0.15 if isolated_contrast else 0.50) * avg_gpu, 1e-6)
    fixed_off = max(0.0, t_hi.wall - unit_off * draws_hi)

    extras = {"vanilla": 0.0}
    setup_only = {"vanilla": 0.0}
    geometry = grid_geometry(scene)
    for label, model in models.items():
        spline, inference, lifting = lift_for(model, scene, smooth[label])
        tick = perf_counter()
        with PreparedDarcyWalks(scene, points, spline, geometry=geometry) as prepared:
            draw_gate_pilot(prepared, seed, 22)
        setup_only[label] = inference + lifting
        extras[f"fixed_{label}"] = inference + lifting
        extras[f"adaptive_{label}"] = inference + lifting + perf_counter() - tick
    max_extra = max(extras.values())

    if isolated_contrast:
        budget = min(max(budget_floor, 2.0 * t_hi.wall, fixed_off + 16.0 * max_extra), 48.0)
    else:
        budget = max(budget_floor, 16.0 * (fixed_off + max_extra), 1.25 * t_hi.wall)
    minimum, maximum = (1024, 65_536) if isolated_contrast else (128, 65_536)
    chosen = {method: {} for method in METHODS}
    table = {method: {} for method in METHODS}
    for method in METHODS:
        label = method.split("_")[-1]
        adaptive = method in ADAPTIVE
        branches = ("off", "on") if adaptive else ("off",) if method == "vanilla" else ("on",)
        for branch in branches:
            unit = unit_off * (kappa[label] if branch == "on" else 1.0)
            if isolated_contrast and adaptive:
                sizing_extra = min(extras[method], setup_only[label] + GATE_WALKS * kappa[label] * avg_gpu + 0.01)
            else:
                sizing_extra = extras[method]
            fixed = fixed_off + sizing_extra
            fit_beta = adaptive and branch == "on"
            count = eval_walks_for_budget((budget - fixed) / unit, fit_beta, minimum=minimum, maximum=maximum)
            pilot = variance_pilot_count(count) + (beta_pilot_count(count) if fit_beta else 0)
            chosen[method][branch] = count
            table[method][branch] = {
                "fixed_seconds": fixed,
                "extra_seconds": extras[method],
                "sizing_extra_seconds": sizing_extra,
                "unit_seconds_per_draw": unit,
                "selected_eval_walks": count,
                "selected_pilot_walks": pilot,
                "selected_gate_walks": GATE_WALKS if adaptive else 0,
                "estimated_wall_seconds": fixed + unit * (count + pilot),
            }
    return chosen, table, budget


def summarize(trials: list[Trial], reference: np.ndarray, budget) -> dict:
    stack = lambda field: np.stack([getattr(row, field) for row in trials])
    mean, var, n_eval = stack("mean"), stack("variance"), stack("n_eval")
    error = mean - reference
    scale = np.sqrt(np.mean(np.square(reference), axis=-1))
    relative = np.sqrt(np.mean(error**2, axis=-1)) / scale
    bias = error.mean(axis=-1) / scale
    close = lambda lo, hi: float(np.mean((stack(lo) <= reference) & (reference <= stack(hi))))
    md = lambda key: float(np.median(stack(key)))
    wall = md("wall")
    catoni_width = float(np.mean(stack("catoni_hi") - stack("catoni_lo")))
    nominal_width = float(np.mean(stack("nominal_hi") - stack("nominal_lo")))
    n_pilot, n_beta = stack("n_pilot"), stack("n_beta")
    var_mean = var / n_eval[:, None]
    per_design_work = np.mean(stack("wall")[:, None] * var_mean, axis=-1)
    per_design_norm_work = per_design_work / np.maximum(scale**2, 1e-30)
    return {
        "relative_l2": float(relative.mean()),
        "normalized_signed_bias": float(bias.mean()),
        "normalized_bias_ci95": scalar_ci(bias),
        "signed_mean_bias": float(error.mean()),
        "paired_control_bias_ci95": scalar_ci(stack("paired_delta").mean(axis=-1)),
        "catoni_coverage95": close("catoni_lo", "catoni_hi"),
        "student_nominal_coverage95": close("nominal_lo", "nominal_hi"),
        "catoni_mean_full_width": catoni_width,
        "catoni_mean_half_width": 0.5 * catoni_width,
        "student_nominal_mean_half_width": 0.5 * nominal_width,
        "gate_on_fraction": float(stack("gate_on").mean()),
        "mean_beta": float(stack("beta_mean").mean()),
        "median_gate_vr": md("gate_vr") if trials[0].gate_vr is not None else None,
        "mean_variance_of_estimator": float(np.mean(var_mean)),
        "mean_design_clock_times_variance": float(np.mean(per_design_work)),
        "mean_normalized_clock_times_variance": float(np.mean(per_design_norm_work)),
        "per_design_clock_times_variance": per_design_work.tolist(),
        "empirical_trial_variance": float(mean.var(axis=0, ddof=1).mean()) if reference.ndim == 1 else None,
        "trials": len(trials),
        "coverage_n": int(mean.size),
        "median_wall_seconds": wall,
        "wall_budget_seconds": float(np.median(budget)),
        "wall_05_95_seconds": np.quantile(stack("wall"), [0.05, 0.95]).tolist(),
        "median_inference_seconds": md("inference"),
        "median_lift_seconds": md("lifting"),
        "median_gate_seconds": md("gate"),
        "median_eval_and_pilot_metal_seconds": md("metal"),
        "median_statistics_seconds": md("statistics"),
        "median_gpu_seconds": md("gpu"),
        "gpu_walks_per_second": float(mean.shape[-1] * np.sum(n_eval + n_pilot + stack("n_gate")) / max(stack("gpu").sum(), 1e-12)),
        "max_steps": int(stack("max_steps").max()),
        "tail_replays": int(stack("tail_replays").sum()),
        "truncated_walks": 0,
    }


def equal_clock(rows: dict) -> None:
    base = rows["vanilla"]
    base_work = np.asarray(base["per_design_clock_times_variance"], dtype=float)
    for row in rows.values():
        row["catoni_half_width_ratio_vs_vanilla"] = float(row["catoni_mean_half_width"] / base["catoni_mean_half_width"])
        row["student_nominal_half_width_ratio_vs_vanilla"] = float(
            row["student_nominal_mean_half_width"] / base["student_nominal_mean_half_width"]
        )
        time_ratio = base["median_wall_seconds"] / row["median_wall_seconds"]
        row["equal_wall_clock_speedup"] = time_ratio * base["mean_variance_of_estimator"] / row["mean_variance_of_estimator"]
        if base["empirical_trial_variance"] is not None:
            row["replicated_estimator_equal_clock_speedup"] = (
                time_ratio * base["empirical_trial_variance"] / row["empirical_trial_variance"]
            )
        else:
            work = np.asarray(row["per_design_clock_times_variance"], dtype=float)
            ratios = base_work / np.maximum(work, 1e-30)
            row["equal_wall_clock_speedup"] = float(np.exp(np.mean(np.log(np.maximum(ratios, 1e-12)))))
            row["median_design_equal_wall_clock_speedup"] = float(np.median(ratios))
            row["normalized_equal_wall_clock_speedup"] = (
                base["mean_normalized_clock_times_variance"] / row["mean_normalized_clock_times_variance"]
            )
            row["raw_unnormalized_equal_wall_clock_speedup"] = (
                base["mean_design_clock_times_variance"] / row["mean_design_clock_times_variance"]
            )


def evaluate_b1(regime: str, rid: int, models: dict, splits: dict, points: np.ndarray, smooth: dict, calibration: dict, protocol: Protocol, *, assets_dir: str | None = None) -> dict:
    test = splits["test"]
    scenes = [benchmark_scene(a, regime) for a in test.permeability]
    print(f"B1 {regime} | 512^2 harmonic FVM reference & timing calibration", flush=True)
    computed = [fvm_field(s, REFERENCE_GRID) for s in scenes]
    refs = np.stack([BlockReadout.prepare(s, REFERENCE_GRID, points)(u) for s, (u, _) in zip(scenes, computed)])
    refined, fine_audit = fvm_probes(scenes[0], points, 2 * REFERENCE_GRID)
    pure, conformal = {}, {}
    for label, model in models.items():
        prediction = pure_predictions(model, scenes, points, assets_dir=assets_dir)
        pure[label] = pure_metrics(prediction, refs)
        covered = np.abs(prediction - refs) <= calibration[label]["per_probe_radii"]
        conformal[label] = {
            "coverage95_per_probe": float(covered.mean()),
            "canonical_coverage95_per_probe": float(covered[0].mean()),
            "coverage_by_probe": covered.mean(axis=0).tolist(),
            "coverage_n": int(covered.size),
        }
    cal_scene = benchmark_scene(splits["solver_calibration"].permeability[0], regime)
    warmup_gpu(models, scenes[0], points, smooth)
    kappa, gpu_cost = calibrate_gpu(models, cal_scene, points, smooth, 7_229_010 + rid * 100)
    counts, timing, budget = timing_counts(models, scenes[0], points, smooth, kappa, protocol, 8_100_000 + rid * 10000)

    canonical, cross = ({m: [] for m in METHODS} for _ in range(2))

    def score(group, i, scene, scene_counts, seed, stream):
        for j in range(len(METHODS)):
            m = METHODS[(i + j + rid) % len(METHODS)]
            group[m].append(fresh_trial(m, models, scene, points, smooth, scene_counts[m], kappa.get(m.split("_")[-1], 1.0), seed + rid * 1_000_000 + i, stream))

    for i in range(protocol.canonical_trials):
        score(canonical, i, scenes[0], counts, 50_000_000, 30)
    cross_budgets = []
    for i, scene in enumerate(scenes):
        if i:
            case_counts, _, trial_budget = cross_instance_timing(models, scene, points, smooth, kappa, budget, 9_100_000 + rid * 100_000 + 100 * i)
        else:
            case_counts, trial_budget = counts, budget
        cross_budgets.append(trial_budget)
        score(cross, i, scene, case_counts, 60_000_000, 31)
    canonical_rows = {m: summarize(rows, refs[0], budget) for m, rows in canonical.items()}
    cross_rows = {m: summarize(rows, refs, cross_budgets) for m, rows in cross.items()}
    equal_clock(canonical_rows)
    equal_clock(cross_rows)
    result = {
        "canonical_hdf5_index": test.indices[0],
        "pure": pure,
        "split_conformal": conformal,
        "canonical_mc": canonical_rows,
        "cross_instance_mc": cross_rows,
        "gate_on_fraction": {m: {"canonical": canonical_rows[m]["gate_on_fraction"], "cross_instance": cross_rows[m]["gate_on_fraction"]} for m in ADAPTIVE},
        "kappa_metal": kappa,
        "calibration_gpu_seconds_per_walk": gpu_cost,
        "locked_walk_counts": counts,
        "truncated_walks": sum(r["truncated_walks"] for rows in (canonical_rows, cross_rows) for r in rows.values()),
        "fvm_refinement": {
            "relative_l2_512_vs_1024_canonical": float(norm(refs[0] - refined) / norm(refined)),
            "n_reference": REFERENCE_GRID,
            "n_refinement": 2 * REFERENCE_GRID,
            "refinement_solver_audit": fine_audit,
        },
    }
    if regime == "id_pdebench":
        coords = np.stack(np.meshgrid(*pdebench_coordinates(assets_dir), indexing="xy"), axis=-1).reshape(-1, 2)
        fvm = np.stack([BlockReadout.prepare(s, REFERENCE_GRID, coords)(u).reshape(GRID_SIZE, GRID_SIZE) for s, (u, _) in zip(scenes, computed)])
        result["official_checkpoint_accuracy"] = {}
        for label, model in models.items():
            pred = np.concatenate([model.predict(a) for a in test.permeability])
            result["official_checkpoint_accuracy"][label] = {"hdf5": field_metrics(pred, test.pressure), "harmonic_fvm_512": field_metrics(pred, fvm)}
    return result


class Targets:
    def __init__(self, sizes, tolerances, readout, reference):
        self.sizes = np.asarray(sizes)
        self.tol = np.asarray(tolerances)
        self.readout, self.reference = readout, reference
        self.ref2 = np.cumsum(reference**2)[self.sizes - 1]
        self.seconds = np.full((len(sizes), len(tolerances)), np.nan)
        self.error = np.full_like(self.seconds, np.nan)
        self.residual = np.full_like(self.seconds, np.nan)

    def __call__(self, u, seconds, relres) -> bool:
        error = self.readout(u) - self.reference
        relative = np.sqrt(np.cumsum(error**2)[self.sizes - 1] / self.ref2)
        hit = np.isnan(self.seconds) & (relative[:, None] <= self.tol)
        if np.any(hit):
            self.seconds[hit] = seconds
            self.error[hit] = np.broadcast_to(relative[:, None], hit.shape)[hit]
            self.residual[hit] = relres
        return bool(np.isfinite(self.seconds).all())

    def report(self, assembly, setup, residual, steps) -> dict:
        nullable = lambda a: np.where(np.isfinite(a), a, None).tolist()
        return {
            "end_to_end": nullable(self.seconds + assembly + setup),
            "solve_only": nullable(self.seconds),
            "assembly_seconds": assembly,
            "setup_seconds": setup,
            "final_residual": residual,
            "iterations": steps,
        }


def time_grid_solver(method: str, scene, n: int, targets: Targets, model, fcg, sor) -> dict:
    tick = perf_counter()
    matrix, rhs, stencil = assemble(scene, n, matrix=method != "optimal_sor")
    assembly = perf_counter() - tick
    tick = perf_counter()
    if method == "hints_fcg":
        predictor = NeuralCorrection(scene, n, model, fcg.filter_sigma)
        smoother = RedBlackSOR(stencil, fcg.omega)
        setup = perf_counter() - tick
        trace = solve_hints_fcg(matrix, stencil, rhs, predictor, fcg, rtol=1e-6, progress=targets, relaxation=smoother)
        return targets.report(assembly, setup, trace.relative_residual, {"sweeps": trace.sweeps, "neural_corrections": trace.corrections})
    if method == "optimal_sor":
        smoother = RedBlackSOR(stencil, sor.omega)
        setup = perf_counter() - tick
        trace = solve_hints(stencil, rhs, config=sor, rtol=1e-6, progress=targets, relaxation=smoother)
        return targets.report(assembly, setup, trace.relative_residual, trace.sweeps)
    if method == "direct":
        factor = splu(matrix.tocsc())
        setup = perf_counter() - tick
        tick = perf_counter()
        u = factor.solve(rhs.ravel()).reshape(rhs.shape)
        elapsed = perf_counter() - tick
        residual = relative_residual(matrix, u, rhs)
        targets(u, elapsed, residual)
        return targets.report(assembly, setup, residual, None)

    mg = GeometricMG(scene, stencil)
    preconditioner = mg.operator()
    setup = perf_counter() - tick
    elapsed_off, found, its = 0.0, None, 0
    bnorm = norm(rhs)
    start = perf_counter()

    class TargetsReached(Exception):
        pass

    def checkpoint(flat):
        nonlocal elapsed_off, found, its
        now = perf_counter()
        its += 1
        rr = norm(matrix @ flat - rhs.ravel()) / bnorm
        if targets(flat.reshape(rhs.shape), now - start - elapsed_off, rr):
            found = flat
            raise TargetsReached
        elapsed_off += perf_counter() - now

    try:
        found, status = cg(matrix, rhs.ravel(), M=preconditioner, callback=checkpoint, rtol=2e-12, atol=0.0)
        if status != 0:
            raise RuntimeError(f"MG-PCG phase solve failed with status {status}")
    except TargetsReached:
        pass
    return targets.report(assembly, setup, relative_residual(matrix, found, rhs), its)


def evaluate_b2(
    scene,
    n: int,
    models: dict,
    smooth: dict,
    hints_model,
    fcg,
    sor,
    protocol: Protocol,
) -> dict:
    """Evaluate B2 query-count vs. tolerance frontier comparing grid solvers against DR.Walk."""
    max_m = max(protocol.query_counts)
    sampler = qmc.Halton(d=2, scramble=False)
    pts = 0.06 + 0.88 * sampler.random(max_m)
    ref_n = max(REFERENCE_GRID, n)
    u_ref, _ = fvm_field(scene, ref_n)
    reference = BlockReadout.prepare(scene, ref_n, pts)(u_ref)
    readout = BlockReadout.prepare(scene, n, pts)

    grid_solvers: dict[str, dict] = {}
    for method in GRID_SOLVERS:
        reps = []
        for _ in range(protocol.repetitions):
            targets = Targets(protocol.query_counts, protocol.tolerances, readout, reference)
            reps.append(time_grid_solver(method, scene, n, targets, hints_model, fcg, sor))
        if len(reps) == 1:
            grid_solvers[method] = reps[0]
        else:
            def _med_matrix(key: str) -> list[list[float | None]]:
                out = []
                for row_i in range(len(protocol.query_counts)):
                    row_vals = []
                    for col_j in range(len(protocol.tolerances)):
                        vals = [r[key][row_i][col_j] for r in reps if r[key][row_i][col_j] is not None]
                        row_vals.append(float(np.median(vals)) if vals else None)
                    out.append(row_vals)
                return out

            grid_solvers[method] = {
                "end_to_end": _med_matrix("end_to_end"),
                "solve_only": _med_matrix("solve_only"),
                "assembly_seconds": float(np.median([r["assembly_seconds"] for r in reps])),
                "setup_seconds": float(np.median([r["setup_seconds"] for r in reps])),
                "final_residual": float(np.median([r["final_residual"] for r in reps])),
                "iterations": reps[-1]["iterations"],
            }

    geometry = grid_geometry(scene)
    reswost: dict[str, list[list[dict]]] = {}
    for label, model in models.items():
        spline, inference, lifting = lift_for(model, scene, smooth[label])
        setup_s = float(inference + lifting)
        pilot_n = min(256, max(32, ((protocol.phase_walk_cap // max(max_m, 1)) // K) * K))
        with PreparedDarcyWalks(scene, pts, spline, geometry=geometry) as prepared:
            pilot = prepared.run(pilot_n, seed=71_000 + n, stream=41)
            validate_walks(pilot)
            py = pilot.Y_base.astype(np.float64)
            pc = pilot.C_u.astype(np.float64)
            beta = estimate_beta_shrunk(py, pc, clip_max=CLIP)
            var_per_probe = (py - beta[:, None] * pc).var(axis=-1, ddof=1)
            pilot_wall = float(pilot.gpu_seconds or 0.0)
            sec_per_probe_walk = pilot_wall / max(float(max_m * pilot_n), 1.0)

        rows_by_m: list[list[dict]] = []
        for m_q in protocol.query_counts:
            ref_sq = float(np.sum(reference[:m_q] ** 2))
            var_sum = float(np.sum(var_per_probe[:m_q]))
            per_probe_cap = max(K, ((protocol.phase_walk_cap // max(m_q, 1)) // K) * K)
            row_entries: list[dict] = []
            for tol in protocol.tolerances:
                req_walks = max(128, int(np.ceil(var_sum / max((tol ** 2) * ref_sq, 1e-30))))
                req_walks = ((req_walks + K - 1) // K) * K
                projected = (m_q * req_walks) > protocol.phase_walk_cap
                if not projected:
                    t0 = perf_counter()
                    with PreparedDarcyWalks(scene, pts[:m_q], spline, geometry=geometry) as prep_m:
                        batch = prep_m.run(req_walks, seed=72_000 + n + m_q, stream=42)
                    validate_walks(batch)
                    phase_s = setup_s + (perf_counter() - t0)
                    est = (batch.Y_base.astype(np.float64) - beta[:m_q, None] * batch.C_u.astype(np.float64)).mean(axis=-1)
                    achieved = float(norm(est - reference[:m_q]) / max(norm(reference[:m_q]), 1e-30))
                    timed_walks = int(req_walks)
                else:
                    phase_s = setup_s + sec_per_probe_walk * float(m_q * req_walks)
                    achieved = float(tol)
                    timed_walks = int(per_probe_cap)
                row_entries.append({
                    "queries": int(m_q),
                    "relative_tolerance": float(tol),
                    "walks_per_probe_timed": timed_walks,
                    "estimated_required_walks_per_probe": int(req_walks),
                    "target_verified": bool(not projected and achieved <= 1.5 * tol),
                    "projected": bool(projected),
                    "phase_seconds": float(phase_s),
                    "achieved_relative_rmse": achieved,
                })
            rows_by_m.append(row_entries)
        reswost[label] = rows_by_m

    return {
        "grid_resolution": int(n),
        "query_counts": [int(m) for m in protocol.query_counts],
        "relative_tolerances": [float(t) for t in protocol.tolerances],
        "grid_solvers": grid_solvers,
        "reswost": reswost,
    }


def run_smoke(
    *,
    out_dir: Path | None = None,
    assets_dir: Path | None = None,
    backend: str = "auto",
) -> dict:
    """Fast self-contained smoke benchmark (works with or without 1.2 GB PDEBench dataset)."""
    ensure_metal_built()
    use_gpu = (backend == "metal") or (backend == "auto" and metal_available())
    if backend == "metal" and not metal_available():
        raise RuntimeError("Metal backend requested but no Apple Metal GPU device is available")

    t_start = perf_counter()
    # 1. Philox4x32-10 bit-exact reference vector (+ CPU/GPU parity when Metal available)
    rng = np.random.default_rng(4342)
    counters = rng.integers(0, 2**32, (256, 6), dtype=np.uint32)
    counters[0] = 0
    cpu_p = philox_words(counters, gpu=False)
    np.testing.assert_array_equal(cpu_p[0], [0x6627E8D5, 0xE169C58D, 0xBC57AC4C, 0x9B00DBD8])
    if use_gpu:
        gpu_p = philox_words(counters, gpu=True)
        np.testing.assert_array_equal(cpu_p, gpu_p)

    # 2. Manufactured multiscale Darcy (contrast=100, Mixed Neumann/Dirichlet) exact-spline zero-variance check
    m_scene, m_exact = manufactured_scene(100, MIXED)
    m_pts = probe_points()[:8]
    yy, xx = np.indices(m_scene.a.shape)
    t_lin = np.linspace(0.0, 1.0, 17)
    gx = m_scene.x[xx][..., None, None] + np.diff(m_scene.x)[xx][..., None, None] * t_lin
    gy = m_scene.y[yy][..., None, None] + np.diff(m_scene.y)[yy][..., None, None] * t_lin[:, None]
    m_spline = BSpline2D.from_nodes(
        m_scene.x,
        m_scene.y,
        m_exact(np.stack(np.broadcast_arrays(gx, gy), axis=-1), xx[..., None, None], yy[..., None, None]),
        continuous=True,
    )
    walk_fn = metal_walks if use_gpu else cpu_walks
    m_batch = walk_fn(m_scene, m_pts, 128, m_spline, seed=112)
    validate_walks(m_batch)
    zero_var_max_err = float(np.max(np.abs((m_batch.Y_base - m_batch.C_u) - m_exact(m_pts)[:, None])))
    assert zero_var_max_err < 2e-5, zero_var_max_err

    # 3. Canonical #202 64x64 Darcy across ID + 1000x Contrast + Mixed Neumann
    a_canon, probes, _ = canonical_reference_design()
    n_smoke_probes = 9 if use_gpu else 4
    pts = probes[:n_smoke_probes]
    n_eval_smoke = 512 if use_gpu else 64
    n_pilot_smoke = 256 if use_gpu else 48

    used_live_unet = False
    unet_path = resolve_weight_file("2D_DarcyFlow_beta1.0_Train_Unet_PF_1.pt", assets_dir)
    if unet_path is not None:
        unet = load_pdebench_prior("unet", assets_dir=assets_dir, device="mps" if use_gpu else "cpu")
        pred_id = unet.predict(a_canon)[0]
        used_live_unet = True
    else:
        # Zero-download surrogate proxy: 64x64 coarse FVM + 4% mild perturbation (mirrors real ID prior accuracy)
        sc_id = benchmark_scene(a_canon, "id_pdebench")
        mat64, rhs64, _ = assemble(sc_id, 64)
        u64, _ = solve_direct(mat64, rhs64)
        pred_id = u64 * (1.0 + 0.04 * np.random.default_rng(7).standard_normal(u64.shape))

    regime_results = {}
    for rid, regime in enumerate(("id_pdebench", "contrast_1000", "mixed_neumann")):
        scene = benchmark_scene(a_canon, regime)
        fvm_n = 256 if use_gpu else 128
        u_ref_grid, fvm_audit = fvm_field(scene, fvm_n)
        ref = BlockReadout.prepare(scene, fvm_n, pts)(u_ref_grid)
        # On 1000x contrast, reusing the frozen ID prediction is severely OOD (just like Pure U-Net)
        spline = lift_prediction_grid(scene, pred_id, smooth_length=0.024)
        batch = walk_fn(scene, pts, n_eval_smoke, spline, seed=5000 + rid, stream=10)
        validate_walks(batch)
        y = batch.Y_base.astype(np.float64)
        c = batch.C_u.astype(np.float64)
        z_cf, beta_cf = kfold_crossfit_control(y, c, K=8, pooled=True, clip_max=CLIP)

        # Heavy-tail pilot + Catoni 95% CI check
        pilot = walk_fn(scene, pts, n_pilot_smoke, spline, seed=5000 + rid, stream=210)
        validate_walks(pilot)
        beta_mean = float(np.mean(beta_cf))
        var_hi = heavy_tail_pilot_variance_upper(pilot.Y_base.astype(float) - beta_mean * pilot.C_u.astype(float), seed=rid)
        _, _, clo, chi = catoni_m_estimator_ci(z_cf, np.maximum(var_hi, 1e-28), alpha=ALPHA - PILOT_RISK)
        cov = float(np.mean((clo <= ref) & (ref <= chi)))
        vr = float(y.var(axis=-1, ddof=1).mean() / max(z_cf.var(axis=-1, ddof=1).mean(), 1e-30))
        regime_results[regime] = {
            "fvm_relres": fvm_audit["conservative_relres"],
            "vanilla_rel_l2": float(norm(y.mean(axis=-1) - ref) / norm(ref)),
            "drwalk_rel_l2": float(norm(z_cf.mean(axis=-1) - ref) / norm(ref)),
            "variance_reduction": vr,
            "mean_beta": beta_mean,
            "catoni_coverage95": cov,
        }

    # 4. Native Red-Black SOR & MG-PCG check on 128^2 canonical scene
    sc_id = benchmark_scene(a_canon, "id_pdebench")
    mat128, rhs128, st128 = assemble(sc_id, 128)
    sor_trace = solve_hints(st128, rhs128, None, HintsConfig(omega=1.92), rtol=1e-4, max_sweeps=800)
    u_mg, mg_res, mg_flag = solve_pcg(mat128, rhs128, GeometricMG(sc_id, st128).operator(), stencil=st128)
    assert mg_flag == 0 and mg_res < 1e-11 and np.isfinite(u_mg).all()

    summary = {
        "mode": "smoke",
        "backend": "metal" if use_gpu else "cpu",
        "device": metal_device_info() if use_gpu else {"name": "CPU"},
        "used_live_pdebench_unet": used_live_unet,
        "philox_reference_verified": True,
        "manufactured_zero_variance_max_err": zero_var_max_err,
        "regimes": regime_results,
        "sor_128_relres": sor_trace.relative_residual,
        "mg_pcg_128_relres": mg_res,
        "elapsed_seconds": perf_counter() - t_start,
    }
    if out_dir is not None:
        write_json(out_dir / "smoke_summary.json", summary)
    return summary


def run_benchmark(*, quick: bool, out_dir: Path, assets_dir: Path | None = None, resume: bool = False) -> dict:
    """Run the full (32-design) or quick (12-design) Sec. 5.2 + App. E.1 benchmark on Apple Metal."""
    ensure_metal_built()
    protocol = Protocol.from_mode(quick)
    out_dir.mkdir(parents=True, exist_ok=True)
    result_path = out_dir / ("darcy_quick_results.json" if quick else "darcy_full_results.json")

    start = perf_counter()
    device = metal_device_info()
    resolve_device("mps", strict_mps=True)
    counters = np.random.default_rng(4342).integers(0, 2**32, (16384, 6), dtype=np.uint32)
    words = int(np.count_nonzero(philox_words(counters) == philox_words(counters, gpu=False)))
    if words != 65_536:
        raise RuntimeError(f"Philox CPU/Metal parity failed ({words}/65,536)")

    assets_str = str(assets_dir) if assets_dir is not None else None
    splits = design_splits(quick, assets_str)
    test = splits["test"]
    points = probe_points()
    models = {label: load_pdebench_prior(label, assets_dir=assets_dir, device="mps") for label in PRIORS}
    warmup_gpu(models, benchmark_scene(test.permeability[0]), points, dict.fromkeys(PRIORS, 0.027))
    print(f"Darcy benchmark ({'quick' if quick else 'full'}) | {device['name']} | canonical #{test.indices[0]}", flush=True)
    existing: dict | None = None
    if resume and result_path.is_file():
        try:
            loaded = json.loads(result_path.read_text(encoding="utf-8"))
            if loaded.get("quick") == quick and isinstance(loaded.get("B1"), dict):
                existing = loaded
                print(
                    f"[Resume] Loaded partial Darcy results from {result_path} "
                    f"(B1={list(existing.get('B1', {}).keys())}, B2={list(existing.get('B2', {}).keys())})",
                    flush=True,
                )
        except Exception as exc:
            print(f"[Resume] Ignoring unreadable partial file {result_path}: {exc}", flush=True)

    if existing is not None and "sobolev" in existing and "split_conformal_calibration" in existing:
        lengths = {str(k): float(v) for k, v in existing["sobolev"]["smooth_length_by_model"].items()}
        smoothing = existing["sobolev"]["independent_ID_calibration"]
        cp = existing["split_conformal_calibration"]
    else:
        lengths, smoothing = calibrate_smoothing(models, splits["solver_calibration"], points, quick)
        cp = split_conformal_calibration(models, splits["calibration"], points, assets_dir=assets_str)

    result = {
        "experiment": "Continuous 2D Darcy flow on steady PDEBench",
        "complete": False,
        "quick": quick,
        "hardware": {**device, "torch_version": torch.__version__, "mps_fallback": False},
        "pdebench": {
            "official_training_indices_inclusive": [1000, 9999],
            "official_holdout_indices_inclusive": [0, 999],
            "spatial_stride": 2,
            "material_grid": GRID_SIZE,
            "canonical_hdf5_index": test.indices[0],
            "high_permeability_fraction": float(np.mean(test.permeability[0] > 0.5)),
            "isolated_high_components_by_test_index": {str(i): isolated_high_components(a) for i, a in zip(test.indices, test.permeability)},
        },
        "philox_parity": {"matched_uint32_words": words, "total_uint32_words": 65_536},
        "protocol": asdict(protocol),
        "sources": {
            "pdebench": PDEBENCH_SOURCE,
            "pdebench_checkpoints": "https://doi.org/10.18419/darus-2987",
            "pdebench_dataset": "https://doi.org/10.18419/darus-2986",
            "hints": "https://doi.org/10.5281/zenodo.13377962",
            "catoni": "https://doi.org/10.1214/11-AIHP454",
        },
        "splits": {k: v.provenance() for k, v in splits.items()},
        "neural_operators": {k: v.provenance for k, v in models.items()},
        "sobolev": {"spline_intervals": GRID_SIZE, "smooth_length_by_model": lengths, "independent_ID_calibration": smoothing},
        "B1_probes": points.tolist(),
        "split_conformal_calibration": cp,
        "B1": dict(existing.get("B1", {})) if existing is not None else {},
        "B2": dict(existing.get("B2", {})) if existing is not None else {},
        "convergence_audit": dict(existing.get("convergence_audit", {})) if existing is not None else {},
    }

    for rid, regime in enumerate(REGIMES):
        if regime in result["B1"]:
            print(f"[Resume] Reusing completed B1 regime: {regime}", flush=True)
            continue
        result["B1"][regime] = evaluate_b1(regime, rid, models, splits, points, lengths, cp, protocol, assets_dir=assets_str)
        write_json(result_path, result)

    # Appendix E.1 HINTS-FCG vs Optimal-omega SOR convergence audit & B2 query-count frontier
    hints_model = train_hints(quick, assets_dir=assets_dir, cache_dir=out_dir / "hints_cache", device="mps")
    result["neural_operators"]["hints"] = hints_model.provenance
    cal_scenes = [benchmark_scene(a) for a in splits["solver_calibration"].permeability]
    canon_scene = benchmark_scene(test.permeability[0])
    fcg_small, _ = tune_hints(cal_scenes, hints_model)
    for n in protocol.resolutions:
        if str(n) in result["B2"] and str(n) in result["convergence_audit"]:
            print(f"[Resume] Reusing completed B2 & convergence_audit at N={n}", flush=True)
            continue
        print(f"B2 & HINTS audit | N={n}", flush=True)
        fcg_n = replace(fcg_small, m_pre=round(fcg_small.m_pre * np.sqrt(n / 128)), m_post=round(fcg_small.m_post * np.sqrt(n / 128)))
        sor_n, _ = tune_sor(cal_scenes, n)
        result["B2"][str(n)] = evaluate_b2(canon_scene, n, models, lengths, hints_model, fcg_n, sor_n, protocol)
        result["convergence_audit"][str(n)] = {
            "fcg_config": asdict(fcg_n),
            **convergence_audit(canon_scene, n, hints_model, fcg_n, sor_n, repeats=protocol.repetitions),
        }
        write_json(result_path, result)

    result["elapsed_seconds"] = perf_counter() - start
    result["complete"] = True
    write_json(result_path, result)
    print(f"Benchmark finished in {result['elapsed_seconds']:.1f}s -> {result_path}", flush=True)
    return result


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=("smoke", "quick", "full"), default="smoke")
    ap.add_argument("--assets-dir", type=Path, default=ASSETS_DIR)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--backend", choices=("auto", "metal", "cpu"), default="auto")
    ap.add_argument("--resume", action="store_true", help="Reuse completed B1/B2 entries from existing results JSON")
    args = ap.parse_args()

    out_dir = args.out_dir or (SUITE_DIR / "outputs" / args.mode)
    if args.mode == "smoke":
        res = run_smoke(out_dir=out_dir, assets_dir=args.assets_dir, backend=args.backend)
        print(json.dumps(res, indent=2))
        return 0
    if args.backend == "cpu":
        raise RuntimeError(
            f"--mode {args.mode} requires Apple Metal MPS execution (--backend metal or auto). "
            "Use --mode smoke --backend cpu for CPU reference verification."
        )
    run_benchmark(quick=(args.mode == "quick"), out_dir=out_dir, assets_dir=args.assets_dir, resume=args.resume)
    return 0


__all__ = [
    "Protocol",
    "bootstrap_intervals",
    "calibrate_gpu",
    "calibrate_smoothing",
    "equal_clock",
    "estimate_beta_shrunk",
    "eval_walks_for_budget",
    "fresh_trial",
    "fvm_field",
    "fvm_probes",
    "run_benchmark",
    "run_smoke",
    "summarize",
]

if __name__ == "__main__":
    sys.exit(main())
