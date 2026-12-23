#!/usr/bin/env python3
"""Equal-wall-clock EIT reconstruction on the real-laboratory KTC 2023 saline tank.

Reproduces Sec. 5.4 (final paragraph), App. E.3, Fig. 14, and Tab. 10:
  - Zero-leakage frozen 16x16 U-Net surrogate (trained strictly on synthetic 1-2 circles)
  - Four equal-wall-clock methods: Pure Neural GD, Vanilla DiffWoS, Fixed beta=1, DR.Walk
  - Official KTC 2023 Zenodo 10986692 evaluation (train_data1, L4_d1, L6_d3, L7_d2,
    train_data4 saline drift, and 7-level occlusion ladder)
  - Self-contained synthetic fallback for offline smoke verification without Zenodo archives
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import importlib.util
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter
from types import FunctionType, SimpleNamespace
import zlib

if importlib.util.find_spec("drwalk") is None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import torch
from scipy import linalg, ndimage, signal

from drwalk.cv_stats import student_t_ci

from experiments.ktc2023_eit.backend import (
    PILOT_STREAM,
    MetalCEM,
    WalkStats,
    _edge_lookup,
    _pilot_sites,
    active_mask,
    fit_beta,
    grid_quadrature,
)
from experiments.ktc2023_eit.ktc_data import (
    DEFAULT_DATA_DIR,
    ELECTRODES,
    KTC_Z,
    KTCFEM,
    SALINE_REFERENCE,
    has_ktc_data,
    inventory,
    load_target,
    official_modules,
    scoring_function,
    solve_grounded,
)
from experiments.ktc2023_eit.models import (
    GRID,
    SurrogateCEM,
    SyntheticCEM,
    circle_phantom,
    grid_points,
    synthetic_patterns,
    train_surrogate,
)

SUITE_DIR = Path(__file__).resolve().parent
METHODS = ("pure_neural", "vanilla_diffwos", "fixed_beta1", "diff_reswost")
SEEDS = (101, 202, 303)
THETA_BOUNDS = (-3.8, 3.2)
ALPHA_BOUNDS = (0.70, 1.30)
TV_DELTA = 0.08
ORDER = 1
PILOT_WALKS = 16
PILOT_QUERIES = 16
PILOT_EVERY = 4
GATE = 1.05
DIAGNOSTIC_WALK_COUNTS = (16, 32, 64, 128, 256, 512, 1024)
DIAGNOSTIC_REPLICATES = 4
MASK = active_mask(GRID)
PILOT_GRID = grid_quadrature(MASK, ORDER).points
PILOT_INDICES, PILOT_ASSIGNMENT = _pilot_sites(PILOT_GRID.tobytes(), PILOT_QUERIES)
PILOT_WEIGHTS = np.bincount(PILOT_ASSIGNMENT)
CELL_COORDINATES = grid_points()
PIXEL_AXIS = (np.arange(256) + 0.5) / 128 - 1
PIXEL_X, PIXEL_Y = np.meshgrid(PIXEL_AXIS, -PIXEL_AXIS)
PIXEL_DOMAIN = PIXEL_X**2 + PIXEL_Y**2 <= 1
PIXEL_XY = np.stack((PIXEL_X, PIXEL_Y), axis=-1)
LADDER_COUNTS = (2356, 1624, 1404, 1200, 1012, 630, 513)


def cell_edges() -> tuple[np.ndarray, np.ndarray]:
    ids = np.full((GRID, GRID), -1, dtype=int)
    ids[MASK] = np.arange(MASK.sum())
    pairs = np.concatenate([np.column_stack((x[:-1].ravel(), x[1:].ravel())) for x in (ids, ids.T)])
    return tuple(pairs[(pairs >= 0).all(axis=1)].T)


EDGES = cell_edges()


@dataclass(frozen=True)
class Prior:
    tv: float
    l2: float

    def penalty(self, theta: np.ndarray) -> tuple[float, np.ndarray]:
        a, b = EDGES
        jump = theta[a] - theta[b]
        root = np.hypot(jump, TV_DELTA)
        edge_gradient = self.tv * jump / root
        gradient = self.l2 * theta + np.bincount(a, edge_gradient, minlength=len(theta))
        gradient -= np.bincount(b, edge_gradient, minlength=len(theta))
        value = self.tv * root.sum() + 0.5 * self.l2 * np.dot(theta, theta)
        return float(value), gradient


@dataclass(frozen=True)
class Settings:
    lr: float
    walks: int = 0


@dataclass(frozen=True)
class InversionData:
    injections: np.ndarray
    mpat: np.ndarray
    observed: np.ndarray
    mask: np.ndarray

    @classmethod
    def masked(cls, injections, mpat, observed, mask):
        mask = np.asarray(mask, dtype=bool)
        array = np.where(mask, observed, 0.0)
        if not mask.any() or not np.isfinite(array).all() or np.linalg.norm(array) == 0:
            raise ValueError("Inversion requires finite, nonzero active difference data")
        return cls(injections, mpat, array, mask)


@dataclass(frozen=True)
class LaboratoryCase:
    name: str
    level: int
    data: InversionData
    full_difference: np.ndarray
    truth: np.ndarray
    photo: Path | None = None

    @property
    def metadata(self):
        return {
            "name": self.name,
            "level": self.level,
            "active_measurements": int(self.data.mask.sum()),
            "active_measurement_mask_sha256": hashlib.sha256(np.packbits(self.data.mask)).hexdigest(),
            "removed_electrodes": list(range(1, 2 * (self.level - 1) + 1)),
        }


@dataclass(frozen=True)
class Gradient:
    value: np.ndarray
    objective: float
    stats: WalkStats = WalkStats()
    beta: np.ndarray | None = None
    control_seconds: float | None = None


@dataclass(frozen=True)
class Pilot:
    seconds: float
    stats: WalkStats
    mean_beta: float
    gate_open_rate: float
    projected_equal_time_gain: float


@dataclass(frozen=True)
class Snapshot:
    checkpoint_seconds: float
    accepted_seconds: float
    steps: int
    state: np.ndarray
    objective_at_previous_step: float | None


def full_theta(state: np.ndarray) -> np.ndarray:
    theta = np.zeros_like(MASK, dtype=float)
    theta[MASK] = state[:-1]
    return theta


def torch_field(theta: np.ndarray, device: torch.device) -> torch.Tensor:
    return torch.as_tensor(theta[None], dtype=torch.float32, device=device)


def fit_control(metal, sigma, nodes, seed, cost_ratio):
    start = perf_counter()
    rng = np.random.default_rng(seed ^ 0xE17)
    projection = rng.choice((-1.0, 1.0), size=(PILOT_QUERIES, 2, ELECTRODES)).astype(np.float32)
    probe = metal.engine.grad_walks(
        PILOT_GRID[PILOT_INDICES],
        sigma,
        metal.disk.mu,
        lookup=_edge_lookup(metal.disk, GRID, 0.94),
        control=nodes,
        projection=projection,
        walks=PILOT_WALKS,
        seed=seed,
        first_stream=PILOT_STREAM,
    )
    samples = probe.raw[0]
    local = fit_beta(samples, cost_ratio, GATE)
    base = np.var(samples[..., 0], axis=1, dtype=np.float64) * PILOT_WEIGHTS
    remaining = base / np.where(local.beta > 0, local.variance_ratio, 1.0)
    trace = base.sum()
    gain = trace / (cost_ratio * max(remaining.sum(), np.finfo(float).eps * trace)) if trace else 0.0
    beta = local.beta[PILOT_ASSIGNMENT] if gain > GATE else np.zeros(len(PILOT_GRID))
    pilot = Pilot(perf_counter() - start, probe.stats, float(beta.mean()), float(np.mean(beta > 0)), float(gain))
    return beta, pilot


class InverseProblem:
    """An inversion can access its active measurements and geometry only."""

    def __init__(self, data: InversionData, trained, metal: MetalCEM):
        self.data = data
        self.metal = metal
        self.device = trained.device
        self.operator = trained.operator
        self.surrogate = SurrogateCEM(
            self.operator, trained.disk, data.injections, data.mpat, order=ORDER
        ).to(self.device)
        self.norm2 = np.dot(data.observed, data.observed)
        self.mask = data.mask
        self.reference = metal.reference
        self.target = self.reference[self.mask] + data.observed[self.mask]
        self.torch_target = torch.as_tensor(self.target, dtype=torch.float32, device=self.device)
        self.torch_mask = torch.tensor(np.flatnonzero(self.mask), device=self.device)
        self.first_state = np.r_[np.zeros(MASK.sum()), 1.0]
        self.curvature = self.linearized_curvature()

    def linearized_curvature(self) -> np.ndarray:
        """Common homogeneous Gauss-Newton metric, including the nuisance gain."""
        q = grid_quadrature(MASK, 1)
        g0 = self.metal.disk.grad_psi0(q.points)
        y = self.metal.disk.Y0
        u = g0 @ solve_grounded(y, self.data.injections)
        w = g0 @ solve_grounded(y, self.data.mpat)
        sensitivity = -SALINE_REFERENCE * q.weights[:, None] * np.einsum("qim,qik->qkm", w, u).reshape(len(q.cells), -1)
        jacobian = np.vstack((sensitivity, self.reference))[:, self.mask]
        return jacobian @ jacobian.T / self.norm2

    def preconditioner(self, prior: Prior):
        hessian = self.curvature.copy()
        n = len(hessian) - 1
        a, b = EDGES
        smooth = max(prior.tv / 0.30, 1e-5)
        np.add.at(hessian, (a, a), smooth)
        np.add.at(hessian, (b, b), smooth)
        hessian[a, b] -= smooth
        hessian[b, a] -= smooth
        hessian[np.arange(n), np.arange(n)] += prior.l2 + 0.002 * np.median(hessian.diagonal()[:-1])
        return linalg.cho_factor(hessian, check_finite=False)

    def control(self, theta: np.ndarray) -> np.ndarray:
        with torch.inference_mode():
            return self.operator(torch_field(theta, self.device))[0].cpu().numpy()

    def surrogate_difference(self, state: np.ndarray) -> np.ndarray:
        with torch.inference_mode():
            return self.surrogate(torch_field(full_theta(state), self.device), 1 / state[-1])[0].cpu().numpy()

    def gradient(
        self,
        state,
        method,
        prior,
        settings,
        seed,
        cost_ratio,
        *,
        cached_beta=None,
        override_control=None,
        pilots=None,
    ):
        theta = full_theta(state)
        gain = float(state[-1])
        regularization, prior_gradient = prior.penalty(state[:-1])
        if method == "pure_neural":
            x = torch_field(theta, self.device).requires_grad_(True)
            k = torch.tensor(gain, device=self.device, requires_grad=True)
            predicted = self.surrogate.voltages(x, self.operator(x))[0].index_select(0, self.torch_mask)
            loss = (k * predicted - self.torch_target).square().sum() / (2 * self.norm2)
            dx, dk = torch.autograd.grad(loss, (x, k))
            value = np.r_[dx.detach().cpu().numpy()[0][MASK] + prior_gradient, float(dk.item())]
            return Gradient(value, float(loss.item()) + regularization)

        sigma = SALINE_REFERENCE * np.exp(theta)
        nonconstant = bool(np.any(state[:-1]))
        nodes, fitted, control_seconds = None, None, None
        adaptive = method == "diff_reswost"
        if nonconstant and (method == "fixed_beta1" or adaptive):
            fitted = cached_beta if adaptive else np.ones(1)
        refresh = nonconstant and adaptive and fitted is None
        if refresh or (fitted is not None and fitted.any()):
            start = perf_counter()
            nodes = self.control(theta) if override_control is None else override_control
            control_seconds = perf_counter() - start
            if refresh:
                fitted, pilot = fit_control(self.metal, sigma, nodes, seed, cost_ratio)
                if pilots is not None:
                    pilots.append(pilot)
        beta = 0.0 if fitted is None else (1.0 if method == "fixed_beta1" else fitted)
        adjoint = self.metal.adjoint(
            sigma,
            self.data.observed / gain,
            reference=self.reference / gain,
            vincl=self.mask,
            weights=np.full(len(self.data.observed), gain**2 / self.norm2),
            walks=settings.walks,
            seed=seed,
            order=ORDER,
            control=nodes,
            beta=beta,
        )
        modeled = adjoint.forward.Uel[self.mask]
        residual = gain * modeled - self.target
        dgain = np.dot(residual, modeled) / self.norm2
        gradient = adjoint.gradient[MASK] * sigma[MASK] + prior_gradient
        return Gradient(
            np.r_[gradient, dgain],
            adjoint.loss + regularization,
            adjoint.forward.stats,
            fitted,
            control_seconds,
        )


def walk_seed(seed: int, step: int) -> int:
    return (seed << 32) | step


def numerical_failure(error: Exception) -> bool:
    return isinstance(error, (linalg.LinAlgError, FloatingPointError)) or isinstance(error.__cause__, linalg.LinAlgError)


def optimize(problem, method, prior, settings, cost_ratio, seed, budget, checkpoints):
    """Retain only completed updates at each common wall-clock deadline."""
    start = perf_counter()
    metric = problem.preconditioner(prior)
    state = problem.first_state.copy()
    snapshots = []
    all_stats = WalkStats()
    recent, pilots, control_times, gate_rates, betas = [], [], [], [], []
    steps = attempts = failures = 0
    last_update = 0.0
    late_update = False
    previous_loss = cached_beta = None
    schedule = iter(checkpoints)
    checkpoint = next(schedule, None)

    def close_checkpoints(until):
        nonlocal checkpoint
        while checkpoint is not None and checkpoint <= until:
            snapshots.append(Snapshot(float(checkpoint), last_update, steps, state.copy(), previous_loss))
            checkpoint = next(schedule, None)

    close_checkpoints(0.0)
    while True:
        elapsed = perf_counter() - start
        if elapsed >= budget or (recent and elapsed + 1.15 * max(recent[-3:]) >= budget):
            break
        attempts += 1
        effective = settings
        beta = None if steps % PILOT_EVERY == 0 or method != "diff_reswost" else cached_beta
        step_start = perf_counter()
        try:
            g = problem.gradient(
                state,
                method,
                prior,
                effective,
                walk_seed(seed, attempts),
                cost_ratio,
                cached_beta=beta,
                pilots=pilots,
            )
            if not np.isfinite(g.value).all() or not np.isfinite(g.objective):
                raise FloatingPointError("Nonfinite gradient")
        except (linalg.LinAlgError, FloatingPointError, RuntimeError) as error:
            if not numerical_failure(error):
                raise
            if method == "pure_neural":
                raise RuntimeError(f"The surrogate optimizer failed at step {steps}") from error
            failures += 1
            effective = Settings(settings.lr, 2 * settings.walks)
            try:
                g = problem.gradient(
                    state,
                    method,
                    prior,
                    effective,
                    walk_seed(seed, attempts | 0x80000000),
                    cost_ratio,
                    cached_beta=beta,
                    pilots=pilots,
                )
            except (linalg.LinAlgError, RuntimeError) as retry:
                if not numerical_failure(retry):
                    raise
                recent.append(perf_counter() - step_start)
                close_checkpoints(min(budget, perf_counter() - start))
                continue
            if not np.isfinite(g.value).all() or not np.isfinite(g.objective):
                recent.append(perf_counter() - step_start)
                close_checkpoints(min(budget, perf_counter() - start))
                continue
        all_stats += g.stats
        if g.control_seconds is not None:
            control_times.append(g.control_seconds)
        step_rate = settings.lr * (0.25 + 0.75 * (1 - min(elapsed / budget, 1.0)))
        increment = -step_rate * linalg.cho_solve(metric, g.value, check_finite=False)
        trust = max(1.0, np.max(np.abs(increment[:-1])) / 0.46, abs(increment[-1]) / 0.038)
        proposed = state + increment / trust
        proposed[:-1] = np.clip(proposed[:-1], *THETA_BOUNDS)
        proposed[-1] = np.clip(proposed[-1], 1 / ALPHA_BOUNDS[1], 1 / ALPHA_BOUNDS[0])
        now = perf_counter() - start
        recent.append(perf_counter() - step_start)
        close_checkpoints(now)
        if now > budget:
            late_update = True
            break
        state, last_update, previous_loss = proposed, now, g.objective
        steps += 1
        if g.beta is not None:
            gate_rates.append(float(np.mean(g.beta > 0)))
            betas.append(float(np.mean(g.beta)))
            cached_beta = g.beta
        if method == "vanilla_diffwos":
            cached_beta = None
    spent = perf_counter() - start
    close_checkpoints(budget)
    pilot_times = [p.seconds for p in pilots]
    for pilot in pilots:
        all_stats += pilot.stats
    metadata = {
        "budget_seconds": budget,
        "optimization_wall_seconds": spent,
        "last_accepted_seconds": last_update,
        "discarded_late_update": late_update,
        "accepted_steps": steps,
        "attempted_steps": attempts,
        "linear_solve_retries": failures,
        "walks": all_stats.walks,
        "gpu_seconds": all_stats.gpu_seconds,
        "gpu_walks_per_second": all_stats.walks_per_second,
        "truncated_walks": all_stats.truncated_walks,
        "gate_open_rate": float(np.mean(gate_rates)) if gate_rates else (0.0 if method != "pure_neural" else None),
        "mean_beta": float(np.mean(betas)) if betas else (0.0 if method != "pure_neural" else None),
        "pilot_refreshes": len(pilots),
        "pilot_ms_median": 1000 * float(np.median(pilot_times)) if pilots else None,
        "pilot_ms_p95": 1000 * float(np.quantile(pilot_times, 0.95)) if pilots else None,
        "pilot_wall_seconds": sum(pilot_times),
        "pilot_budget_fraction": sum(pilot_times) / budget,
        "pilot_all_off_refreshes": sum(p.gate_open_rate == 0.0 for p in pilots),
        "pilot_history": [
            {
                "seconds": p.seconds,
                "mean_beta": p.mean_beta,
                "gate_open_rate": p.gate_open_rate,
                "projected_equal_time_gain": p.projected_equal_time_gain,
            }
            for p in pilots
        ],
        "control_transfer_and_inference_seconds": float(sum(control_times)),
    }
    return snapshots, metadata


def metal_for(data: InversionData, engine=None) -> MetalCEM:
    return MetalCEM(injections=data.injections, mpat=data.mpat, engine=engine)


def synthetic_validation(trained, labels: SyntheticCEM):
    """A mixed two-circle phantom for blind optimization design and timing."""
    injections, mpat = synthetic_patterns()
    raw = circle_phantom(((-0.28, -0.26, 0.25, 0.11), (0.29, 0.23, 0.30, 8.0)))
    theta = ndimage.gaussian_filter(raw, 0.48) * MASK
    alpha = 1.047
    v_ref = trained.disk.measure(injections, mpat)
    _, d_u = labels.solve(theta, injections, mpat)
    observed = (d_u + v_ref) / alpha - v_ref
    data = InversionData.masked(injections, mpat, observed, np.ones(len(observed), bool))
    return InverseProblem(data, trained, metal_for(data)), np.r_[theta[MASK], 1 / alpha]


def calibrate_cost(problem, validation_state):
    """Measure GPU throughput using the same diffuse synthetic field for both kernels."""
    theta = full_theta(validation_state)
    theta += 0.026 * np.sin(3 * CELL_COORDINATES[..., 0] + 2 * CELL_COORDINATES[..., 1] + 0.4) * MASK
    metal = problem.metal
    q = grid_quadrature(MASK, ORDER)
    sigma = SALINE_REFERENCE * np.exp(theta)
    nodes = problem.control(theta)
    kwargs = {"lookup": _edge_lookup(metal.disk, GRID, 0.94), "walks": 128}
    for control in (None, nodes):
        metal.engine.grad_walks(q.points[:1], sigma, metal.disk.mu, control=control, **kwargs)
    timing = {}
    for key, control in (("vanilla", None), ("controlled", nodes)):
        runs = [
            metal.engine.grad_walks(q.points, sigma, metal.disk.mu, control=control, seed=7310 + k, **kwargs).stats
            for k in range(3)
        ]
        timing[key] = float(np.median([run.walks_per_second for run in runs]))
    ratio = timing["vanilla"] / timing["controlled"]
    print(
        f"{metal.engine.device.name} GPU calibration: vanilla {timing['vanilla']:,.0f} walks/s, "
        f"controlled {timing['controlled']:,.0f} walks/s, calibrated cost {ratio:.2f}x",
        flush=True,
    )
    return {
        "device": metal.engine.device.name,
        "gpu_walks_per_second": timing,
        "cost_ratio": ratio,
        "walks_per_query": 128,
        "queries": len(q.points),
        "repetitions": 3,
    }


def validation_metric(labels, problem, estimate, truth):
    data = problem.data
    _, delta = labels.solve(full_theta(estimate), data.injections, data.mpat)
    residual = (delta + problem.reference) * estimate[-1] - problem.reference - data.observed
    voltage = np.linalg.norm(residual) / np.sqrt(problem.norm2)
    spatial = np.linalg.norm(estimate[:-1] - truth[:-1]) / np.linalg.norm(truth[:-1])
    return float(voltage + 0.025 * spatial), float(voltage), float(spatial)


def tune(labels, problem, truth, cost, quick):
    """Choose one shared prior and give each method the same timed search protocol."""
    warming = Prior(2e-4, 5e-5)
    for method in METHODS:
        problem.gradient(0.9 * truth + 0.1 * problem.first_state, method, warming, Settings(0.5, 32), 18832, cost)
    prior_records = []
    selected = {}
    prior_seconds = 0.40 if quick else 3.5
    prior_grid = (Prior(1.2e-4, 5e-5), Prior(3e-4, 1.2e-4)) if quick else (
        Prior(4e-5, 2e-5),
        Prior(1.2e-4, 5e-5),
        Prior(3e-4, 1.2e-4),
        Prior(8e-4, 2e-4),
    )
    for prior in prior_grid:
        trials = {}
        for method in METHODS:
            config = Settings(0.70, 0 if method == "pure_neural" else 16)
            trail, _ = optimize(problem, method, prior, config, cost, 4201, prior_seconds, [prior_seconds])
            value, voltage, spatial = validation_metric(labels, problem, trail[-1].state, truth)
            trials[method] = {
                "validation_metric": value,
                "relative_voltage_residual": voltage,
                "relative_theta_error": spatial,
            }
        joint = float(np.mean([rec["validation_metric"] for rec in trials.values()]))
        prior_records.append({"prior": asdict(prior), "validation_metric": joint, "methods": trials})
    shared = Prior(**min(prior_records, key=lambda rec: rec["validation_metric"])["prior"])
    records = {}
    screen_seconds = 0.45 if quick else 2.5
    ranking_seconds = screen_seconds if quick else 6.0
    for method in METHODS:
        def candidate(config, budget, seed):
            trail, summary = optimize(problem, method, shared, config, cost, seed, budget, [budget])
            value, voltage, spatial = validation_metric(labels, problem, trail[-1].state, truth)
            return {
                "settings": asdict(config),
                "validation_metric": value,
                "relative_voltage_residual": voltage,
                "relative_theta_error": spatial,
                "accepted_steps": summary["accepted_steps"],
                "gate_open_rate": summary["gate_open_rate"],
                "last_accepted_seconds": summary["last_accepted_seconds"],
            }

        # Enforce >= 16 walks (>= PILOT_WALKS per stream) so the 32-electrode stochastic CEM
        # admittance system remains well-conditioned without linear-solve retries.
        walk_counts = (0,) if method == "pure_neural" else ((16, 32) if quick else (16, 32, 64, 128))
        rates = (0.72,) if quick else (0.38, 0.72, 1.08)
        configurations = [Settings(lr, walks) for walks in walk_counts for lr in rates]
        candidates = [candidate(cfg, screen_seconds, 4202) for cfg in configurations]
        finalists = sorted(candidates, key=lambda rec: rec["validation_metric"])[:3]
        ranking = finalists if quick else [candidate(Settings(**c["settings"]), ranking_seconds, 4203) for c in finalists]
        chosen = min(ranking, key=lambda rec: rec["validation_metric"])
        selected[method] = Settings(**chosen["settings"])
        records[method] = {"screening": candidates, "finalists": ranking, "chosen": chosen}
        print(
            f"Synthetic tune {method}: lr {selected[method].lr:.2f}, walks {selected[method].walks}, "
            f"validation residual {chosen['relative_voltage_residual']:.4f}",
            flush=True,
        )
    return (
        shared,
        selected,
        {
            "shared_prior_candidates": prior_records,
            "method_search": records,
            "shared_prior_seconds_per_method": prior_seconds,
            "screening_seconds": screen_seconds,
            "finalist_seconds": ranking_seconds,
            "theta_error_weight": 0.025,
            "selection_seeds": [4202, 4203],
            "validation_alpha": float(1 / truth[-1]),
        },
    )


def interpolate(theta: np.ndarray, xy: np.ndarray) -> np.ndarray:
    """Bilinear log conductivity from cell centers in the disk coordinate system."""
    coordinates = (xy[..., ::-1] + 1) * (GRID / 2) - 0.5
    return ndimage.map_coordinates(
        theta,
        np.moveaxis(coordinates, -1, 0),
        order=1,
        mode="grid-constant",
        cval=0.0,
    )


def segment(log_saline_relative: np.ndarray) -> tuple[np.ndarray, float]:
    """Three classes by symmetric Otsu thresholding about the estimated saline."""
    magnitude = np.abs(log_saline_relative[PIXEL_DOMAIN])
    histogram, edges = np.histogram(magnitude, bins=256)
    mid = (edges[1:] + edges[:-1]) / 2
    cumulative = np.cumsum(histogram)[:-1]
    moments = np.cumsum(histogram * mid)
    valid = (cumulative > 0) & (cumulative < magnitude.size)
    threshold = 0.18
    if np.any(valid):
        count = cumulative[valid]
        criterion = (magnitude.size * moments[:-1][valid] - count * moments[-1]) ** 2 / (
            count * (magnitude.size - count)
        )
        threshold = max(threshold, float(edges[1:-1][valid][np.argmax(criterion)]))
    return (
        np.where(
            PIXEL_DOMAIN & (log_saline_relative < -threshold),
            1,
            np.where(PIXEL_DOMAIN & (log_saline_relative > threshold), 2, 0),
        ).astype(np.uint8),
        threshold,
    )


def official_scorer(data_root: Path = DEFAULT_DATA_DIR):
    """Execute the organizer's scorer with FFT evaluation of the same convolutions."""
    _, _, scoring = official_modules(data_root)
    signal_api = SimpleNamespace(convolve2d=signal.fftconvolve)
    ssim = FunctionType(scoring.ssim.__code__, {**scoring.ssim.__globals__, "sps": signal_api})
    score = FunctionType(scoring.scoringFunction.__code__, {**scoring.scoringFunction.__globals__, "ssim": ssim})
    phantom = PIXEL_DOMAIN & (PIXEL_X > 0.29) & (PIXEL_Y > 0.18)
    truth = 2 * phantom.astype(np.uint8)
    test = np.roll(truth, 14, axis=1)
    if abs(score(truth, test) - scoring_function(truth, test)) > 1e-12:
        raise RuntimeError("KTCScoring FFT convolution mismatch")
    return score


def overlaps(truth, reconstruction):
    def measures(t, r):
        both = np.count_nonzero(t & r)
        either = np.count_nonzero(t | r)
        return (2 * both / (np.count_nonzero(t) + np.count_nonzero(r)), both / either) if either else (1.0, 1.0)

    dice, iou = measures(truth != 0, reconstruction != 0)
    per_class = [measures(truth == k, reconstruction == k) for k in (1, 2)]
    return {
        "inclusion_dice": dice,
        "inclusion_iou": iou,
        "macro_dice": float(np.mean(np.array(per_class)[:, 0])),
        "class_dice": {"resistive": per_class[0][0], "conductive": per_class[1][0]},
        "class_iou": {"resistive": per_class[0][1], "conductive": per_class[1][1]},
    }


def encode_mask(mask):
    return base64.b64encode(zlib.compress(np.asarray(mask, dtype=np.uint8).tobytes())).decode("ascii")


def decode_mask(payload):
    return np.frombuffer(zlib.decompress(base64.b64decode(payload)), dtype=np.uint8).reshape(256, 256)


class OfficialVerifier:
    """Mesh_dense scoring, run after optimization so it cannot affect a trajectory."""

    def __init__(self, data: InversionData, data_root: Path = DEFAULT_DATA_DIR):
        self.fem = KTCFEM("dense", data.injections, data.mpat, root=data_root)
        self.reference = self.fem.solve(SALINE_REFERENCE)
        self.score = official_scorer(data_root)

    def score_checkpoint(self, case, snapshot):
        theta = full_theta(snapshot.state)
        alpha = float(1 / snapshot.state[-1])
        full_lab = case.full_difference
        selected = case.data.mask
        conductivity = alpha * SALINE_REFERENCE * np.exp(interpolate(theta, self.fem.mesh.xy))
        modeled = self.fem.solve(conductivity) - self.reference if snapshot.steps else np.zeros_like(self.reference)
        difference = modeled - full_lab
        reconstruction, threshold = segment(interpolate(theta, PIXEL_XY))
        return (
            {
                "seconds": snapshot.checkpoint_seconds,
                "last_accepted_seconds": snapshot.accepted_seconds,
                "steps": snapshot.steps,
                "previous_step_objective": snapshot.objective_at_previous_step,
                "alpha": alpha,
                "saline_drift_percent": 100 * (alpha - 1),
                "fem_active_residual": float(np.linalg.norm(difference[selected]) / np.linalg.norm(full_lab[selected])),
                "fem_full_residual": float(np.linalg.norm(difference) / np.linalg.norm(full_lab)),
                "fem_occluded_only_residual": (
                    float(np.linalg.norm(difference[~selected]) / np.linalg.norm(full_lab[~selected]))
                    if (~selected).any()
                    else None
                ),
                "ktc_ssim": float(self.score(case.truth, reconstruction)),
                "segment_threshold_log_ratio": threshold,
                **overlaps(case.truth, reconstruction),
            },
            reconstruction,
        )

    def scaling(self, theta, alpha):
        """Compare the gain approximation at fixed z, and the exact CEM scaling law."""
        sigma = SALINE_REFERENCE * np.exp(interpolate(theta, self.fem.mesh.xy))
        u = self.fem.solve(sigma, KTC_Z)
        scaled = self.fem.solve(alpha * sigma, KTC_Z)
        if alpha >= 1:
            exact = self.fem.solve(sigma, alpha * KTC_Z) / alpha
        else:
            exact = self.fem.solve(alpha * sigma, KTC_Z / alpha)
        exact_reference = scaled if alpha >= 1 else u / alpha
        error = np.linalg.norm(scaled - u / alpha)
        diff_norm = np.linalg.norm(scaled - self.reference)
        relative_difference = float(error / diff_norm) if diff_norm > 0 else None
        return {
            "alpha": alpha,
            "fixed_z_relative_difference_voltage_error": relative_difference,
            "fixed_z_relative_absolute_voltage_error": float(error / np.linalg.norm(scaled)),
            "fixed_z_passes_difference_voltage_0_01_percent": (
                relative_difference < 1e-4 if relative_difference is not None else None
            ),
            "relative_error_with_contact_impedance_rescaling": (
                float(np.linalg.norm(exact - exact_reference) / diff_norm) if diff_norm > 0 else None
            ),
            "contact_impedance": KTC_Z,
        }


class SyntheticVerifier:
    """Offline cut-cell SyntheticCEM verifier for self-contained smoke fallback."""

    def __init__(self, labels: SyntheticCEM, data: InversionData):
        self.labels = labels
        self.data = data
        self.reference = labels.disk.measure(data.injections, data.mpat)

    def score_checkpoint(self, case, snapshot):
        theta = full_theta(snapshot.state)
        alpha = float(1 / snapshot.state[-1])
        full_lab = case.full_difference
        selected = case.data.mask
        if snapshot.steps:
            _, delta = self.labels.solve(theta, self.data.injections, self.data.mpat)
            modeled = (delta + self.reference) / alpha - self.reference
        else:
            modeled = np.zeros_like(self.reference)
        difference = modeled - full_lab
        reconstruction, threshold = segment(interpolate(theta, PIXEL_XY))
        return (
            {
                "seconds": snapshot.checkpoint_seconds,
                "last_accepted_seconds": snapshot.accepted_seconds,
                "steps": snapshot.steps,
                "previous_step_objective": snapshot.objective_at_previous_step,
                "alpha": alpha,
                "saline_drift_percent": 100 * (alpha - 1),
                "fem_active_residual": float(np.linalg.norm(difference[selected]) / np.linalg.norm(full_lab[selected])),
                "fem_full_residual": float(np.linalg.norm(difference) / np.linalg.norm(full_lab)),
                "fem_occluded_only_residual": (
                    float(np.linalg.norm(difference[~selected]) / np.linalg.norm(full_lab[~selected]))
                    if (~selected).any()
                    else None
                ),
                "ktc_ssim": float(scoring_function(case.truth, reconstruction)),
                "segment_threshold_log_ratio": threshold,
                **overlaps(case.truth, reconstruction),
            },
            reconstruction,
        )


def gradient_diagnostics(problem, state, method, prior, cost, *, reps=DIAGNOSTIC_REPLICATES, corrupted=None):
    """Trace variance over independent Philox replicates at the identical state and walk count."""
    if not np.any(state[:-1]):
        return {
            "walks_per_query_per_stream": 0,
            "replicates": 0,
            "variance_trace": 0.0,
            "vanilla_variance_trace": 0.0,
            "variance_reduction": None,
            "gate_open_rate": 0.0 if method != "pure_neural" else None,
            "mean_beta": 0.0 if method != "pure_neural" else None,
        }
    probe_control = None
    if method in ("fixed_beta1", "diff_reswost"):
        probe_control = problem.control(full_theta(state)) if corrupted is None else corrupted
    retry_count = 0
    for walks in DIAGNOSTIC_WALK_COUNTS:
        settings = Settings(0.0, walks)
        baseline, experimental, opened, beta, pilots = [], [], [], [], []
        try:
            for k in range(reps):
                seed = walk_seed(51673, k)
                plain = problem.gradient(state, "vanilla_diffwos", prior, settings, seed, cost)
                baseline.append(plain.value[:-1])
                if method == "pure_neural":
                    continue
                result = (
                    plain
                    if method == "vanilla_diffwos"
                    else problem.gradient(
                        state,
                        method,
                        prior,
                        settings,
                        seed,
                        cost,
                        override_control=probe_control,
                        pilots=pilots,
                    )
                )
                experimental.append(result.value[:-1])
                if result.beta is not None:
                    opened.append(np.mean(result.beta > 0))
                    beta.append(result.beta.mean())
        except (linalg.LinAlgError, RuntimeError) as error:
            if not numerical_failure(error):
                raise
            retry_count += 1
        else:
            break
    else:
        return {
            "walks_per_query_per_stream": walks,
            "replicates": 0,
            "linear_solve_retries": retry_count,
            "variance_trace": None,
            "vanilla_variance_trace": None,
            "variance_reduction": None,
            "gate_open_rate": None,
            "mean_beta": None,
        }
    variance = float(np.var(experimental, axis=0, ddof=1).sum()) if experimental else 0.0
    base_variance = float(np.var(baseline, axis=0, ddof=1).sum())
    return {
        "walks_per_query_per_stream": walks,
        "replicates": reps,
        "linear_solve_retries": retry_count,
        "variance_trace": variance,
        "vanilla_variance_trace": base_variance,
        "variance_reduction": base_variance / variance if variance > 0 else None,
        "gate_open_rate": float(np.mean(opened)) if opened else (0.0 if method != "pure_neural" else None),
        "mean_beta": float(np.mean(beta)) if beta else (0.0 if method != "pure_neural" else None),
        "pilot_projected_equal_time_gain": (
            float(np.mean([p.projected_equal_time_gain for p in pilots])) if pilots else None
        ),
        "maximum_paired_gradient_difference": (
            float(np.max(np.abs(np.asarray(baseline) - experimental))) if experimental else None
        ),
    }


def run_case(
    case,
    trained,
    engine,
    prior,
    settings,
    calibration,
    seeds,
    budget,
    *,
    intervals,
    quick,
    verifier,
):
    problem = InverseProblem(case.data, trained, metal_for(case.data, engine))
    cost = calibration["cost_ratio"]
    times = np.linspace(0, budget, intervals + 1)
    runs = {method: [] for method in METHODS}
    for seed in seeds:
        offset = SEEDS.index(seed) % len(METHODS)
        for method in METHODS[offset:] + METHODS[:offset]:
            snapshots, metadata = optimize(problem, method, prior, settings[method], cost, seed, budget, times)
            runs[method].append((seed, snapshots, metadata))
            print(
                f"{case.name} L{case.level} {seed} {method}: {metadata['accepted_steps']} updates in "
                f"{metadata['last_accepted_seconds']:.2f} s",
                flush=True,
            )
    packed = {}
    for method in METHODS:
        packed[method] = []
        for seed, snapshots, metadata in runs[method]:
            checkpoints = []
            for snapshot in snapshots:
                item, reco = verifier.score_checkpoint(case, snapshot)
                if method == "pure_neural":
                    predicted = problem.surrogate_difference(snapshot.state)
                    active_residual = (predicted - case.data.observed)[case.data.mask]
                    item["surrogate_active_residual"] = float(np.linalg.norm(active_residual) / np.sqrt(problem.norm2))
                item["gradient"] = gradient_diagnostics(
                    problem,
                    snapshot.state,
                    method,
                    prior,
                    cost,
                    reps=2 if quick else DIAGNOSTIC_REPLICATES,
                )
                item["theta_active"] = snapshot.state[:-1].tolist()
                checkpoints.append(item)
            packed[method].append(
                {
                    "seed": seed,
                    "settings": asdict(settings[method]),
                    "timing": metadata,
                    "checkpoints": checkpoints,
                    "final_segmentation": encode_mask(reco),
                    "final_log_sigma_over_sigma0_grid": (
                        full_theta(snapshots[-1].state) - np.log(snapshots[-1].state[-1])
                    ).tolist(),
                }
            )
            final = checkpoints[-1]
            print(
                f"  {case.name} L{case.level} {seed} {method}: active {final['fem_active_residual']:.4f}, "
                f"full {final['fem_full_residual']:.4f}, SSIM {final['ktc_ssim']:.4f}",
                flush=True,
            )
    return {"target": case.metadata, "truth": encode_mask(case.truth), "runs": packed, "seconds": times.tolist()}


def lab_case(number: int, level: int | None = None, *, data_root: Path = DEFAULT_DATA_DIR) -> LaboratoryCase:
    target = load_target(number, level=level, root=data_root)
    data = InversionData.masked(target.injections, target.mpat, target.occluded_difference, target.vincl)
    np.testing.assert_allclose(data.observed[data.mask], target.difference[data.mask], rtol=0, atol=0)
    return LaboratoryCase(target.name, level or 1, data, target.difference, target.ground_truth, target.photo)


def ladder_cases(canonical: LaboratoryCase, *, data_root: Path = DEFAULT_DATA_DIR) -> list[LaboratoryCase]:
    cases = []
    for level in range(1, 8):
        masked_protocol = load_target(1, level=level, root=data_root)
        np.testing.assert_array_equal(masked_protocol.injections, canonical.data.injections)
        np.testing.assert_array_equal(masked_protocol.mpat, canonical.data.mpat)
        data = InversionData.masked(
            canonical.data.injections,
            canonical.data.mpat,
            canonical.data.observed,
            masked_protocol.vincl,
        )
        cases.append(
            LaboratoryCase(canonical.name, level, data, canonical.full_difference, canonical.truth, canonical.photo)
        )
    if tuple(c.data.mask.sum() for c in cases) != LADDER_COUNTS:
        raise RuntimeError(f"Unexpected official KTC occlusion counts {[int(c.data.mask.sum()) for c in cases]}")
    return cases


def synthetic_smoke_case(labels: SyntheticCEM) -> LaboratoryCase:
    """Self-contained synthetic 32-electrode mixed-contrast phantom for offline smoke tests."""
    injections, mpat = synthetic_patterns()
    theta_true = circle_phantom(((-0.30, 0.22, 0.25, 0.12), (0.28, -0.22, 0.27, 7.0)))
    alpha_true = 1.06
    v_ref = labels.disk.measure(injections, mpat)
    _, d_u = labels.solve(theta_true, injections, mpat)
    observed = (d_u + v_ref) / alpha_true - v_ref
    mask = np.ones(len(observed), dtype=bool)
    data = InversionData.masked(injections, mpat, observed, mask)
    truth_field = interpolate(theta_true, PIXEL_XY)
    truth_mask = np.where(
        PIXEL_DOMAIN & (truth_field < -0.5),
        1,
        np.where(PIXEL_DOMAIN & (truth_field > 0.5), 2, 0),
    ).astype(np.uint8)
    return LaboratoryCase("synthetic_mixed_phantom", 1, data, observed, truth_mask, None)


def ladder_variance_audit(cases, level_runs, metal):
    """Replay vanilla draws at adaptive endpoints to audit nonlinear amplification."""
    q = grid_quadrature(MASK, ORDER)
    g0 = metal.disk.grad_psi0(q.points)
    basis = linalg.helmert(ELECTRODES).T
    lookup = _edge_lookup(metal.disk, GRID, 0.94)
    audit = {}
    for case in cases:
        level = str(case.level)
        checkpoint = level_runs[level]["runs"]["diff_reswost"][0]["checkpoints"][-1]
        probe = checkpoint["gradient"]
        if not probe["replicates"]:
            continue
        sigma = SALINE_REFERENCE * np.exp(full_theta(np.r_[checkpoint["theta_active"], 1 / checkpoint["alpha"]]))
        observed = case.data.observed[case.data.mask]
        norm = np.linalg.norm(observed)
        min_eigenvalue_ratios, residuals = [], []
        for k in range(probe["replicates"]):
            samples = metal.engine.grad_walks(
                q.points,
                sigma,
                metal.disk.mu,
                lookup=lookup,
                streams=3,
                walks=probe["walks_per_query_per_stream"],
                seed=walk_seed(51673, k),
            )
            admittance = metal._admittance(sigma, q, g0[None] + samples.base, g0)
            spectrum = linalg.eigvalsh(basis.T @ admittance @ basis)
            min_eigenvalue_ratios.extend((spectrum[:, 0] / spectrum[:, -1]).tolist())
            for matrix in admittance:
                currents = solve_grounded(matrix, metal.injections)
                voltage = (metal.mpat.T @ currents).ravel(order="F") / checkpoint["alpha"] - metal.reference
                residuals.append(float(np.linalg.norm(voltage[case.data.mask] - observed) / norm))
        audit[level] = {
            "walks_per_query_per_stream": probe["walks_per_query_per_stream"],
            "sampled_systems": len(residuals),
            "minimum_grounded_eigenvalue_ratio": min(min_eigenvalue_ratios),
            "median_sampled_active_residual": float(np.median(residuals)),
            "maximum_sampled_active_residual": max(residuals),
        }
    return {
        "interpretation": (
            "The endpoint variance ratios measure the paired sampled gradients. "
            "Low grounded eigenvalues in vanilla draws can amplify the nonlinear solve and gradient variance."
        ),
        "vanilla_at_adaptive_ladder_endpoints": audit,
    }


def curve_summary(canonical):
    """Aggregate per-checkpoint mean and 95% Student-t CI across seeds using drwalk.cv_stats."""
    outcome = {}
    for method, runs in canonical["runs"].items():
        values = np.array([[c["fem_full_residual"] for c in run["checkpoints"]] for run in runs], dtype=float)
        if len(values) == 1:
            mean = values[0]
            low = mean
            high = mean
        else:
            mean, _, low, high = student_t_ci(values.T, alpha=0.05)
        outcome[method] = {
            "mean": np.asarray(mean).tolist(),
            "lower_95": np.asarray(low).tolist(),
            "upper_95": np.asarray(high).tolist(),
            "independent_seeds": int(len(values)),
        }
    return outcome


def summarize_run_comparisons(run):
    values = {}
    for method, records in run["runs"].items():
        final = [r["checkpoints"][-1] for r in records]
        names = ("fem_active_residual", "fem_full_residual", "ktc_ssim", "inclusion_dice", "inclusion_iou", "macro_dice")
        values[method] = {name: float(np.mean([c[name] for c in final])) for name in names}
    return values


def comparisons(results):
    cases = {
        "canonical": results["canonical"],
        **results.get("gallery", {}),
        **{f"ladder_L{n}": run for n, run in results.get("ladder", {}).items()},
    }
    outcomes = {}
    for name, group in cases.items():
        metrics = summarize_run_comparisons(group)
        ours = metrics["diff_reswost"]
        outcomes[name] = {
            "methods": metrics,
            "adaptive_beats_all": {
                metric: all(sign * ours[metric] < sign * metrics[m][metric] for m in METHODS[:-1])
                for metric, sign in (("fem_active_residual", 1), ("fem_full_residual", 1), ("ktc_ssim", -1))
            },
        }
    return outcomes


def run_benchmark(args: argparse.Namespace) -> dict:
    data_dir = Path(args.data_dir)
    ckpt_path = Path(args.ckpt) if args.ckpt is not None else (data_dir / "eit_surrogate_g16.pt")
    is_smoke = args.mode == "smoke"
    use_synthetic = bool(args.synthetic_fallback)
    if not use_synthetic and not has_ktc_data(data_dir):
        if is_smoke:
            print(
                f"[Info] Official KTC 2023 archives not found in {data_dir}; "
                "running self-contained synthetic 32-electrode CEM smoke benchmark.",
                flush=True,
            )
            use_synthetic = True
        else:
            raise FileNotFoundError(
                f"Full mode requires KTC 2023 Zenodo 10986692 archives in {data_dir}. "
                "Run `python -m experiments.ktc2023_eit.assets.setup_assets --download` or `--local-source <dir>`."
            )

    allow_untrained = bool(is_smoke and use_synthetic and not ckpt_path.is_file())
    if allow_untrained:
        print(
            f"[Info] Checkpoint {ckpt_path} absent in synthetic smoke mode; "
            "using seed-initialized untrained EITOperator for fast smoke verification.",
            flush=True,
        )
    trained = train_surrogate(ckpt_path, device=args.device, allow_untrained=allow_untrained)
    labels = SyntheticCEM(trained.disk)
    validation, synthetic_truth = synthetic_validation(trained, labels)
    calibration = calibrate_cost(validation, synthetic_truth)
    cost = calibration["cost_ratio"]
    prior, settings, tuning = tune(labels, validation, synthetic_truth, cost, quick=is_smoke)

    stress_state = 0.80 * synthetic_truth + 0.20 * validation.first_state
    corrupted = -2.0 * validation.control(full_theta(stress_state))
    stress = {
        method: gradient_diagnostics(
            validation,
            stress_state,
            method,
            prior,
            cost,
            reps=2 if is_smoke else DIAGNOSTIC_REPLICATES,
            corrupted=corrupted,
        )
        for method in METHODS[1:]
    }
    print(
        f"Corrupted control ratios: fixed {stress['fixed_beta1']['variance_reduction']}, "
        f"adaptive {stress['diff_reswost']['variance_reduction']}, "
        f"gate open {stress['diff_reswost']['gate_open_rate']}",
        flush=True,
    )

    engine = validation.metal.engine
    budget = args.budget if args.budget is not None else (0.85 if is_smoke else 25.0)
    ladder_budget = args.ladder_budget if args.ladder_budget is not None else (0.70 if is_smoke else 18.0)
    seeds = SEEDS[: (1 if is_smoke else args.seeds)]
    common = (trained, engine, prior, settings, calibration)

    model_hash = None
    if ckpt_path.is_file():
        with ckpt_path.open("rb") as fh:
            model_hash = hashlib.sha256(fh.read()).hexdigest()

    if use_synthetic:
        case = synthetic_smoke_case(labels)
        verifier = SyntheticVerifier(labels, case.data)
        full = run_case(case, *common, seeds, budget, intervals=1, quick=True, verifier=verifier)
        results = {
            "schema_version": 2,
            "mode": "synthetic_smoke",
            "hardware": calibration,
            "surrogate": {
                **trained.metrics,
                "checkpoint_sha256": model_hash,
                "loaded_from_cache": trained.cached,
            },
            "protocol": {
                "grid": GRID,
                "active_cells": int(MASK.sum()),
                "active_radius": 0.94,
                "electrodes": ELECTRODES,
                "saline_reference": SALINE_REFERENCE,
                "contact_impedance": KTC_Z,
                "regularization": {**asdict(prior), "tv_delta": TV_DELTA},
                "budget_seconds": budget,
                "seeds": list(seeds),
            },
            "synthetic_tuning": tuning,
            "canonical": {**full, "curve": curve_summary(full)},
            "corrupted_prior": {"results": stress},
        }
        results["comparisons"] = comparisons(results)
        return results

    # Official KTC 2023 Zenodo 10986692 evaluation (opened strictly after frozen tuning)
    source_hashes = inventory(data_dir)
    canonical = lab_case(1, data_root=data_dir)
    canon_verifier = OfficialVerifier(canonical.data, data_root=data_dir)
    full = run_case(
        canonical,
        *common,
        seeds,
        budget,
        intervals=1 if is_smoke else 13,
        quick=is_smoke,
        verifier=canon_verifier,
    )
    gallery = {canonical.name: {**full, "runs": {m: r[:1] for m, r in full["runs"].items()}}}

    results = {
        "schema_version": 2,
        "mode": args.mode,
        "hardware": calibration,
        "source_inventory": source_hashes,
        "quick": is_smoke,
        "surrogate": {
            **trained.metrics,
            "checkpoint_sha256": model_hash,
            "loaded_from_cache": trained.cached,
        },
        "protocol": {
            "grid": GRID,
            "active_cells": int(MASK.sum()),
            "active_radius": 0.94,
            "electrodes": ELECTRODES,
            "saline_reference": SALINE_REFERENCE,
            "contact_impedance": KTC_Z,
            "initial_alpha": 1.0,
            "initial_theta": 0.0,
            "log_ratio_bounds": list(THETA_BOUNDS),
            "alpha_bounds": list(ALPHA_BOUNDS),
            "quadrature_order": ORDER,
            "regularization": {**asdict(prior), "tv_delta": TV_DELTA},
            "budget_seconds": budget,
            "ladder_budget_seconds": ladder_budget,
            "seeds": list(seeds),
            "pilot_stream": PILOT_STREAM,
            "pilot_walks": PILOT_WALKS,
            "pilot_queries": PILOT_QUERIES,
            "pilot_every_steps": PILOT_EVERY,
            "pilot_cost_gate": GATE,
        },
        "synthetic_tuning": tuning,
        "canonical": {**full, "curve": curve_summary(full)},
        "gallery": gallery,
        "corrupted_prior": {
            "construction": "negative twice the frozen prediction on a mixed synthetic phantom",
            "results": stress,
        },
    }

    if not is_smoke:
        for level, number in ((4, 1), (6, 3), (7, 2)):
            case = lab_case(number, level, data_root=data_dir)
            gallery[case.name] = run_case(
                case,
                *common,
                seeds[:1],
                budget,
                intervals=1,
                quick=False,
                verifier=OfficialVerifier(case.data, data_root=data_dir),
            )
        drift_case = lab_case(4, data_root=data_dir)
        drift_verifier = OfficialVerifier(drift_case.data, data_root=data_dir)
        drift = run_case(
            drift_case,
            *common,
            seeds[:1],
            budget,
            intervals=1,
            quick=False,
            verifier=drift_verifier,
        )
        scale = {"synthetic_at_8_3_percent": drift_verifier.scaling(full_theta(synthetic_truth), 1.083), "real_recovered_alpha": {}}
        for method, records in drift["runs"].items():
            end = records[0]["checkpoints"][-1]
            scale["real_recovered_alpha"][method] = drift_verifier.scaling(
                full_theta(np.r_[end["theta_active"], 1 / end["alpha"]]),
                end["alpha"],
            )
        ladder = ladder_cases(canonical, data_root=data_dir)
        level_runs = {}
        for case in ladder:
            level_runs[str(case.level)] = run_case(
                case,
                *common,
                seeds[:1],
                ladder_budget,
                intervals=1,
                quick=False,
                verifier=OfficialVerifier(case.data, data_root=data_dir),
            )
        results["saline_drift"] = {"expected_fraction": 0.083, "scaling": scale, "experiment": drift}
        results["ladder"] = level_runs
        results["variance_conditioning_audit"] = ladder_variance_audit(
            ladder, level_runs, metal_for(canonical.data, engine)
        )

    results["comparisons"] = comparisons(results)
    return results


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke", help="Execution mode")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help="Directory containing KTC 2023 Zenodo 10986692 archives and extracted folders",
    )
    parser.add_argument(
        "--ckpt",
        type=Path,
        default=None,
        help="Optional explicit path to eit_surrogate_g16.pt (defaults to <data-dir>/eit_surrogate_g16.pt)",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Directory where JSON results are written (defaults to outputs/<mode>)",
    )
    parser.add_argument(
        "--synthetic-fallback",
        action="store_true",
        help="Run self-contained synthetic 32-electrode CEM smoke test without KTC Zenodo archives",
    )
    parser.add_argument("--budget", type=float, default=None, help="Wall-clock budget in seconds per case/method")
    parser.add_argument("--ladder-budget", type=float, default=None, help="Wall-clock budget per occlusion ladder level")
    parser.add_argument("--seeds", type=int, choices=range(1, len(SEEDS) + 1), default=3)
    parser.add_argument("--device", choices=("auto", "mps", "cpu"), default="auto")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.budget is not None and not (np.isfinite(args.budget) and args.budget > 0):
        raise SystemExit("--budget must be positive and finite")
    if args.ladder_budget is not None and not (np.isfinite(args.ladder_budget) and args.ladder_budget > 0):
        raise SystemExit("--ladder-budget must be positive and finite")

    out_dir = args.out_dir if args.out_dir is not None else (SUITE_DIR / "outputs" / args.mode)
    out_dir.mkdir(parents=True, exist_ok=True)
    results = run_benchmark(args)
    out_name = "ktc2023_full_results.json" if args.mode == "full" else "ktc2023_smoke_results.json"
    out_path = out_dir / out_name
    tmp = out_path.with_suffix(".json.tmp")
    try:
        tmp.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        tmp.replace(out_path)
    finally:
        tmp.unlink(missing_ok=True)
    print(f"Saved KTC 2023 EIT results to {out_path}", flush=True)


if __name__ == "__main__":
    main()
