"""Statistical control-variate, cross-fitting, U-statistic, and CI primitives.

Self-contained NumPy/SciPy module shared across DR.Walk benchmark suites:
  - Cross-fitted and sample-split control-variate estimators
    (``kfold_crossfit_control``, ``sample_split_cv``, ``estimate_beta_pilot``, ``fit_beta``)
  - Unbiased pairwise U-statistics for squared-error losses and gradients
    (``grad_u_stat``, ``squared_loss_u_stat``, ``gradient_variance``)
  - Heavy-tail / finite-sample confidence intervals and anytime-valid stopping
    (``catoni_m_estimator``, ``student_t_ci``, ``empirical_bernstein_ci``,
    ``pilot_variance_upper``, ``anytime_valid_stopping``, ``nstherm_eq14_estimator``)
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Callable

import numpy as np
from scipy.stats import chi2, t


def estimate_beta_pilot(
    Y_base_pilot: np.ndarray,
    C_pilot: np.ndarray,
    delta_0: float = 1e-12,
    clip_max: float = 1.0,
    *,
    axis: int = -1,
) -> np.ndarray:
    """Fit clipped ridge control-variate coefficient on independent pilot walks."""
    y_arr, c_arr = np.broadcast_arrays(
        np.asarray(Y_base_pilot, dtype=np.float64),
        np.asarray(C_pilot, dtype=np.float64),
    )
    n_pilot = y_arr.shape[axis]
    if n_pilot < 4 or delta_0 <= 0.0 or clip_max < 0.0:
        raise ValueError("Require at least four pilot walks and valid clipping parameters")
    y_cent = y_arr - y_arr.mean(axis=axis, keepdims=True)
    c_cent = c_arr - c_arr.mean(axis=axis, keepdims=True)
    cov = np.sum(y_cent * c_cent, axis=axis)
    var = np.sum(c_cent * c_cent, axis=axis)
    return np.clip(cov / (var + (n_pilot - 1) * float(delta_0)), 0.0, float(clip_max))


def fit_beta(
    Y_base: np.ndarray,
    control: np.ndarray,
    *,
    pooled: bool = False,
    delta_0: float = 1e-14,
    clip_max: float = 1.0,
    axis: int | None = None,
) -> np.ndarray:
    """Fit independent (or probe-pooled) control coefficients along the walk axis.

    For arrays of shape ``(S, N_pilot, ...)``, ``axis`` defaults to ``1`` (the walk axis).
    For 1D arrays of shape ``(N_pilot,)``, ``axis`` defaults to ``0``.
    """
    y_arr = np.asarray(Y_base, dtype=np.float64)
    c_arr = np.asarray(control, dtype=np.float64)
    if y_arr.shape != c_arr.shape or y_arr.ndim == 0:
        raise ValueError("Beta fitting requires matching non-scalar paired arrays")
    walk_axis = 0 if (axis is None and y_arr.ndim == 1) else (1 if axis is None else int(axis))
    walk_axis = walk_axis % y_arr.ndim
    if y_arr.shape[walk_axis] < 4 or delta_0 <= 0.0 or clip_max < 0.0:
        raise ValueError("Beta fitting requires at least four paired pilot draws per probe")
    centered_base = y_arr - y_arr.mean(axis=walk_axis, keepdims=True)
    centered_control = c_arr - c_arr.mean(axis=walk_axis, keepdims=True)
    if pooled and y_arr.ndim >= 2:
        axes: int | tuple[int, ...] = (0, walk_axis) if walk_axis != 0 else 0
    else:
        axes = walk_axis
    cov = np.sum(centered_base * centered_control, axis=axes)
    var = np.sum(centered_control * centered_control, axis=axes)
    return np.clip(cov / (var + float(delta_0)), 0.0, float(clip_max))


def sample_split_cv(
    Y_base: np.ndarray,
    C: np.ndarray,
    *,
    pilot_fraction: float = 0.25,
    n_pilot: int | None = None,
    delta_0: float = 1e-12,
    clip_max: float = 1.0,
    pooled: bool = False,
    axis: int = -1,
) -> tuple[np.ndarray, np.ndarray]:
    """Disjoint sample-split control variate: fit beta on pilot prefix, apply to evaluation suffix.

    Because the pilot and evaluation walk sets are strictly disjoint, the returned
    corrected evaluation samples preserve zero bias whenever ``E[C] = 0``.
    """
    y_arr, c_arr = np.broadcast_arrays(
        np.asarray(Y_base, dtype=np.float64),
        np.asarray(C, dtype=np.float64),
    )
    if y_arr.ndim == 0:
        raise ValueError("Expected non-scalar paired arrays")
    ax = int(axis) % y_arr.ndim
    n_total = y_arr.shape[ax]
    if n_pilot is None:
        if not (0.0 < pilot_fraction < 1.0):
            raise ValueError("pilot_fraction must lie strictly in (0, 1)")
        n_p = int(round(n_total * float(pilot_fraction)))
    else:
        n_p = int(n_pilot)
    if n_p < 4 or (n_total - n_p) < 2:
        raise ValueError(
            f"Sample splitting requires n_pilot >= 4 and n_eval >= 2 (got n_pilot={n_p}, n_total={n_total})"
        )

    y_moved = np.moveaxis(y_arr, ax, -1)
    c_moved = np.moveaxis(c_arr, ax, -1)
    y_pilot, y_eval = y_moved[..., :n_p], y_moved[..., n_p:]
    c_pilot, c_eval = c_moved[..., :n_p], c_moved[..., n_p:]

    if pooled and y_pilot.ndim >= 2:
        y_cent = y_pilot - y_pilot.mean(axis=-1, keepdims=True)
        c_cent = c_pilot - c_pilot.mean(axis=-1, keepdims=True)
        cov = float(np.sum(y_cent * c_cent))
        var = float(np.sum(c_cent * c_cent))
        n_probes = int(np.prod(y_pilot.shape[:-1]))
        beta = np.asarray(
            np.clip(cov / (var + n_probes * (n_p - 1) * float(delta_0)), 0.0, float(clip_max)),
            dtype=np.float64,
        )
        corrected = y_eval - beta * c_eval
    else:
        beta = estimate_beta_pilot(y_pilot, c_pilot, delta_0=delta_0, clip_max=clip_max, axis=-1)
        corrected = y_eval - np.asarray(beta)[..., None] * c_eval

    return np.moveaxis(corrected, -1, ax), np.asarray(beta, dtype=np.float64)


def kfold_crossfit_control(
    Y_base: np.ndarray,
    C_u: np.ndarray,
    K: int = 8,
    *,
    pooled: bool = False,
    delta_0: float = 1e-14,
    clip_max: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """K-fold leave-one-fold-out cross-fitted control variate along the last axis.

    The last axis contains independent walks and must be divisible by ``K >= 2``.
    Each fold's control coefficient ``beta_k`` is estimated strictly from the other
    ``K - 1`` folds (centered within each probe, including when pooling across probes),
    guaranteeing exact unbiasedness whenever ``E[C_u] = 0``.
    """
    y = np.asarray(Y_base)
    c = np.asarray(C_u)
    if (
        y.shape != c.shape
        or not y.ndim
        or not isinstance(K, (int, np.integer))
        or K < 2
        or y.shape[-1] % K != 0
        or y.shape[-1] < K
        or not np.isfinite(delta_0)
        or delta_0 <= 0.0
        or clip_max < 0.0
    ):
        raise ValueError("Provide paired samples, equally sized folds, and positive regularization")
    fit_count = y.shape[-1] * (int(K) - 1) // int(K)
    if fit_count < 2:
        raise ValueError("At least two training walks are required for each fold")

    shape = (*y.shape[:-1], int(K), y.shape[-1] // int(K))
    y_folds = y.reshape(shape)
    c_folds = c.reshape(shape)
    dot = "...kn,...kn->...k"

    def _leave_out(total_by_fold: np.ndarray) -> np.ndarray:
        other = np.zeros_like(total_by_fold)
        other[..., 1:] = np.cumsum(total_by_fold[..., :-1], axis=-1)
        other[..., :-1] += np.cumsum(total_by_fold[..., :0:-1], axis=-1)[..., ::-1]
        return other

    sy = _leave_out(y_folds.sum(axis=-1, dtype=np.float64))
    sc = _leave_out(c_folds.sum(axis=-1, dtype=np.float64))
    cov = _leave_out(np.einsum(dot, y_folds, c_folds, dtype=np.float64)) - sy * sc / fit_count
    var = _leave_out(np.einsum(dot, c_folds, c_folds, dtype=np.float64)) - sc * sc / fit_count
    if pooled:
        axes = tuple(range(cov.ndim - 1))
        cov = cov.sum(axis=axes)
        var = var.sum(axis=axes)
    beta = np.clip(cov / (np.maximum(var, 0.0) + float(delta_0)), 0.0, float(clip_max))
    corrected = (y_folds - beta[..., None] * c_folds).reshape(np.shape(Y_base))
    return corrected, beta


def grad_u_stat(u_hat: np.ndarray, udot_hat: np.ndarray, u_ref: np.ndarray) -> np.ndarray:
    """Leave-one-out U-statistic contraction for squared-error loss gradients.

    Given ``u_hat`` shaped ``(S, N_eval)``, ``udot_hat`` shaped ``(S, N_eval, P)``, and
    targets ``u_ref`` shaped ``(S,)``, contracts each walk's derivative against the mean
    residual of the remaining ``N_eval - 1`` independent walks.
    """
    u_arr = np.asarray(u_hat, dtype=np.float64)
    udot_arr = np.asarray(udot_hat, dtype=np.float64)
    ref_arr = np.asarray(u_ref, dtype=np.float64)
    n_eval = u_arr.shape[1]
    if n_eval < 2 or udot_arr.shape[:2] != u_arr.shape or ref_arr.shape != u_arr.shape[:1]:
        raise ValueError("The leave-one-out contraction requires paired samples and N_eval >= 2")
    residual = u_arr - ref_arr[:, None]
    loo = (residual.sum(axis=1, keepdims=True) - residual) / (n_eval - 1)
    return np.mean(udot_arr * loo[..., None], axis=1)


def squared_loss_u_stat(u_hat: np.ndarray, u_ref: np.ndarray) -> float:
    """Unbiased order-two U-statistic estimator of ``0.5 * mean((E[u_hat] - u_ref)^2)``."""
    residual = np.asarray(u_hat, dtype=np.float64) - np.asarray(u_ref, dtype=np.float64)[:, None]
    n_eval = residual.shape[1]
    if n_eval < 2:
        raise ValueError("Unbiased squared-loss U-statistic requires at least 2 walks")
    return float(
        np.mean((residual.sum(axis=1) ** 2 - np.sum(residual ** 2, axis=1)) / (2 * n_eval * (n_eval - 1)))
    )


def gradient_variance(
    u_hat: np.ndarray,
    udot_hat: np.ndarray,
    u_ref: np.ndarray,
    *,
    N_eval: int | None = None,
    means: tuple[np.ndarray, np.ndarray] | None = None,
) -> float:
    """Plug-in variance estimate for the sensor-averaged U-statistic gradient."""
    u = np.asarray(u_hat, dtype=np.float64)
    v = np.asarray(udot_hat, dtype=np.float64)
    n_eval = u.shape[1] if N_eval is None else int(N_eval)
    mu = u.mean(axis=1, keepdims=True)
    mv = v.mean(axis=1)
    centered_u = u - mu
    centered_v = v - mv[:, None, :]
    var_u = np.mean(centered_u ** 2, axis=1)[:, None]
    var_v = np.mean(centered_v ** 2, axis=1)
    cov = np.mean(centered_u[..., None] * centered_v, axis=1)
    expected_u, expected_v = (mu[:, 0], mv) if means is None else means
    r = (expected_u - np.asarray(u_ref, dtype=np.float64))[:, None]
    variance = (expected_v ** 2 * var_u + r ** 2 * var_v + 2.0 * r * expected_v * cov) / n_eval
    variance += (var_u * var_v + cov ** 2) / (n_eval * (n_eval - 1))
    return float(variance.sum() / (len(u) ** 2))


def _evaluation(samples: np.ndarray, alpha: float) -> tuple[np.ndarray, int]:
    arr = np.asarray(samples, dtype=np.float64)
    if arr.ndim == 0 or arr.shape[-1] < 2 or not (0.0 < alpha < 1.0) or not np.isfinite(arr).all():
        raise ValueError("Require finite samples of size >= 2 and alpha in (0, 1)")
    return arr, arr.shape[-1]


@lru_cache(maxsize=512)
def _t_critical(n_eval: int, alpha: float) -> float:
    return float(t.ppf(1.0 - alpha / 2.0, n_eval - 1))


def _interval(
    mean: np.ndarray | float,
    ci_radius: np.ndarray | float,
) -> tuple[np.ndarray | float, np.ndarray | float, np.ndarray | float, np.ndarray | float]:
    return mean, ci_radius, mean - ci_radius, mean + ci_radius


def student_t_ci(samples: np.ndarray, alpha: float = 0.05):
    """Two-sided Student-t confidence interval ``(mean, radius, low, high)`` along the last axis."""
    arr, n_eval = _evaluation(samples, alpha)
    return _interval(
        arr.mean(axis=-1),
        _t_critical(n_eval, alpha) * arr.std(axis=-1, ddof=1) / np.sqrt(n_eval),
    )


def _catoni_psi(z: np.ndarray) -> np.ndarray:
    a = np.abs(z)
    return np.sign(z) * np.log1p(a * (1.0 + 0.5 * a))


@lru_cache(maxsize=512)
def _chi_lower(df: int, alpha: float) -> float:
    return float(chi2.ppf(alpha, df))


def pilot_variance_upper(
    samples: np.ndarray,
    risk: float = 0.005,
    *,
    safety_factor: float = 1.25,
    range_B: float | None = None,
) -> np.ndarray | float:
    """Pilot-only variance upper bound (distribution-free Hoeffding if ``range_B`` given, else chi-square)."""
    arr, n = _evaluation(samples, risk)
    if safety_factor < 1.0:
        raise ValueError("The variance safety factor must be at least one")
    if range_B is None:
        return safety_factor * arr.var(axis=-1, ddof=1) * (n - 1) / _chi_lower(n - 1, risk)
    if range_B < 0.0 or np.any(np.ptp(arr, axis=-1) > range_B):
        raise ValueError("range_B must bound the entire support")
    pairs = arr[..., : 2 * (n // 2)].reshape((*arr.shape[:-1], n // 2, 2))
    differences = 0.5 * (pairs[..., 1] - pairs[..., 0]) ** 2
    bound = differences.mean(axis=-1) + 0.5 * (range_B ** 2) * np.sqrt(np.log(1.0 / risk) / (2 * (n // 2)))
    return np.minimum(0.25 * (range_B ** 2), safety_factor * bound)


def catoni_m_estimator(samples: np.ndarray, v0_sq: np.ndarray | float, alpha: float = 0.05):
    """Catoni heavy-tail M-estimator and confidence interval with safeguarded Newton root finding.

    Returns ``(mean, ci_radius, low, high)`` given a supplied variance upper bound ``v0_sq``.
    """
    arr, n_eval = _evaluation(samples, alpha)
    v0_sq_arr = np.broadcast_to(np.asarray(v0_sq, dtype=np.float64), arr.shape[:-1])
    log_term = 2.0 * np.log(2.0 / alpha)
    if n_eval <= log_term or np.any(~np.isfinite(v0_sq_arr) | (v0_sq_arr < 0.0)):
        raise ValueError("Require N_eval > 2 log(2/alpha) and a finite nonnegative v0_sq")
    lo, hi = arr.min(axis=-1), arr.max(axis=-1)
    if np.any((v0_sq_arr == 0.0) & (lo != hi)):
        raise ValueError("Nonconstant evaluation samples require a positive variance bound")
    v0 = np.sqrt(v0_sq_arr)
    v_safe = np.where(v0 > 0.0, v0, 1.0)
    alpha_c = np.sqrt(log_term * (n_eval - log_term)) / (n_eval * v_safe)
    mean = arr.mean(axis=-1)
    for _ in range(64):
        z = alpha_c[..., None] * (arr - mean[..., None])
        a = np.abs(z)
        score = _catoni_psi(z).mean(axis=-1)
        derivative = -alpha_c * ((1.0 + a) / (1.0 + a * (1.0 + 0.5 * a))).mean(axis=-1)
        converged = np.abs(score) <= 5e-15
        if np.all(converged):
            break
        lo = np.where(score > 0.0, mean, lo)
        hi = np.where(score < 0.0, mean, hi)
        candidate = mean - score / derivative
        mean = np.where(
            converged,
            mean,
            np.where((candidate > lo) & (candidate < hi), candidate, 0.5 * (lo + hi)),
        )
    return _interval(mean, v0 * np.sqrt(log_term / (n_eval - log_term)))


catoni_m_estimator_ci = catoni_m_estimator


def empirical_bernstein_ci(samples: np.ndarray, range_B: float, alpha: float = 0.05):
    """Empirical Bernstein confidence interval ``(mean, radius, low, high)`` for bounded samples."""
    arr, n_eval = _evaluation(samples, alpha)
    if range_B < 0.0 or np.any(np.ptp(arr, axis=-1) > range_B):
        raise ValueError("range_B must bound the entire support")
    log_term = np.log(4.0 / alpha)
    ci_radius = (
        np.sqrt(2.0 * arr.var(axis=-1, ddof=1) * log_term / n_eval)
        + 7.0 * range_B * log_term / (3.0 * (n_eval - 1))
    )
    return _interval(arr.mean(axis=-1), ci_radius)


@dataclass(frozen=True)
class SequentialInterval:
    """Result of an anytime-valid doubling empirical Bernstein stopping test."""

    mean: float
    ci_radius: float
    low: float
    high: float
    N_eval: int
    reached_tolerance: bool


def anytime_valid_stopping(
    draw: Callable[[int], np.ndarray],
    range_B: float,
    tolerance: float,
    *,
    N_initial: int = 32,
    N_max: int = 1_048_576,
    alpha: float = 0.05,
) -> SequentialInterval:
    """Anytime-valid doubling sequential stopping rule using union-bounded Bernstein CIs."""
    if not (2 <= N_initial <= N_max and tolerance > 0.0 and 0.0 < alpha < 1.0):
        raise ValueError("Invalid stopping configuration")
    batches: list[np.ndarray] = []
    n_eval, n_target, step = 0, int(N_initial), 0
    interval = (0.0, float("inf"), float("-inf"), float("inf"))
    while n_target <= N_max:
        new = np.asarray(draw(n_target - n_eval), dtype=np.float64)
        if new.shape != (n_target - n_eval,):
            raise ValueError("draw must return one independent sample per requested walk")
        batches.append(new)
        n_eval = n_target
        risk = 6.0 * alpha / (np.pi * np.pi * (step + 1) ** 2)
        interval = empirical_bernstein_ci(np.concatenate(batches), range_B, risk)
        if float(interval[1]) <= tolerance:
            return SequentialInterval(
                float(interval[0]), float(interval[1]), float(interval[2]), float(interval[3]), n_eval, True
            )
        step += 1
        n_target *= 2
    return SequentialInterval(
        float(interval[0]), float(interval[1]), float(interval[2]), float(interval[3]), n_eval, False
    )


def nstherm_eq14_estimator(
    Y_base: np.ndarray,
    C: np.ndarray,
    *,
    return_selection: bool = False,
):
    """Heuristic binary control-variate switch comparing 95% prefix stability of base vs. reduced."""
    y_arr, c_arr = np.broadcast_arrays(
        np.asarray(Y_base, dtype=np.float64),
        np.asarray(C, dtype=np.float64),
    )
    z_arr = y_arr - c_arr
    n_eval = y_arr.shape[-1]
    if n_eval < 2:
        raise ValueError("At least two walks are required for the binary switch")
    prefix = max(1, min(n_eval - 1, 95 * n_eval // 100))

    def _mean_and_deviation(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        first = values[..., :prefix].sum(axis=-1)
        last = values[..., prefix:].sum(axis=-1)
        return (first + last) / n_eval, np.abs(prefix * last - (n_eval - prefix) * first)

    base, dev_base = _mean_and_deviation(y_arr)
    reduced, dev_reduce = _mean_and_deviation(z_arr)
    select = dev_reduce < dev_base
    selected = np.where(select, reduced, base)
    return (selected, select) if return_selection else selected


__all__ = [
    "SequentialInterval",
    "anytime_valid_stopping",
    "catoni_m_estimator",
    "catoni_m_estimator_ci",
    "empirical_bernstein_ci",
    "estimate_beta_pilot",
    "fit_beta",
    "grad_u_stat",
    "gradient_variance",
    "kfold_crossfit_control",
    "nstherm_eq14_estimator",
    "pilot_variance_upper",
    "sample_split_cv",
    "squared_loss_u_stat",
    "student_t_ci",
]
