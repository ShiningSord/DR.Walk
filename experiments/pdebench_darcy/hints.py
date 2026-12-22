"""HINTS-SOR, HINTS-FCG, and native two-color Red-Black SOR smoothers for 2D Darcy flow."""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import numpy as np
from scipy import sparse
from scipy.linalg.blas import daxpy, ddot
from scipy.ndimage import gaussian_filter

from .backend import _library
from .fvm import assemble, norm
from .models import IMAGE_SIZE, operator_inputs

OMEGAS = (1.75, 1.85, 1.92, 1.95, 1.97, 1.98, 1.99)


def damped_jacobi(stencil, b: np.ndarray, u: np.ndarray, sweeps: int, omega: float = 2.0 / 3.0) -> np.ndarray:
    inverse = omega / stencil.diag
    for _ in range(sweeps):
        u += inverse * (b - stencil.apply(u))
    return u


class RedBlackSOR:
    """Two-color SOR on a padded cell grid with native C++ inner loops."""

    def __init__(self, stencil, omega: float) -> None:
        if stencil.n % 2 or not 0 < omega < 2:
            raise ValueError("red-black relaxation requires even n and 0 < omega < 2")
        self.n = stencil.n
        self.omega = float(omega)
        self.stencil = stencil
        self.inverse = 1.0 / stencil.diag
        self.view = stencil.native_view(self.inverse)
        self._native = _library().darcy_sor
        self._product = _library().darcy_stencil_product

    def pack(self, u: np.ndarray) -> np.ndarray:
        packed = np.zeros((self.n + 2, self.n + 2), dtype=np.float64)
        packed[1:-1, 1:-1] = u
        return packed

    def unpack(self, packed: np.ndarray) -> np.ndarray:
        return np.ascontiguousarray(packed[1:-1, 1:-1])

    def rhs(self, b: np.ndarray) -> np.ndarray:
        return np.ascontiguousarray(b, dtype=np.float64)

    def sweep(self, packed: np.ndarray, rhs: np.ndarray, sweeps: int, *, reverse: bool = False) -> None:
        self._native(self.view, rhs.ctypes.data, packed.ctypes.data, int(sweeps), self.omega, int(reverse))

    def apply(self, u: np.ndarray) -> np.ndarray:
        arr = np.ascontiguousarray(u, dtype=np.float64)
        out = np.empty_like(arr)
        self._product(self.view, arr.ctypes.data, out.ctypes.data)
        return out


def _axis_prolongation(coarse: int, fine: int, parity: list[int]) -> sparse.csr_matrix:
    index = (np.arange(fine) + 0.5) * coarse / fine - 0.5
    base = np.floor(index).astype(int)
    t = index - base
    ws = np.stack((-0.5 * t * (1 - t) ** 2, 1 - 2.5 * t * t + 1.5 * t**3, 0.5 * t + 2 * t * t - 1.5 * t**3, -0.5 * t * t * (1 - t)), axis=-1)
    ii = base[:, None] + np.arange(-1, 3)
    ws[ii < 0] *= parity[0]
    ws[ii >= coarse] *= parity[1]
    ii = np.where(ii < 0, -1 - ii, np.where(ii >= coarse, 2 * coarse - 1 - ii, ii))
    return sparse.csr_matrix((ws.ravel(), (np.repeat(np.arange(fine), 4), ii.ravel())), shape=(fine, coarse))


class NeuralCorrection:
    """Restrict integrated residuals, infer with ResidualFNO, and prolong cell errors."""

    def __init__(self, scene, n: int, operator, filter_sigma: float = 0.0) -> None:
        if not scene.is_uniform_grid or scene.a.shape != (IMAGE_SIZE, IMAGE_SIZE) or n % IMAGE_SIZE:
            raise ValueError("HINTS requires an FVM grid aligned with the 64x64 neural grid")
        self.operator = operator
        self.ratio = n // IMAGE_SIZE
        self.filter_sigma = float(filter_sigma)
        self.inputs = operator_inputs(scene.a, np.ones_like(scene.a))
        parity = [-1 if scene.dirichlet_mask & (1 << wall) else 1 for wall in range(4)]
        self.x = _axis_prolongation(IMAGE_SIZE, n, parity[:2]).toarray() if self.ratio > 1 else None
        self.y = _axis_prolongation(IMAGE_SIZE, n, parity[2:]).toarray() if self.ratio > 1 else None

    def __call__(self, rhs: np.ndarray) -> np.ndarray:
        n, k = IMAGE_SIZE, self.ratio
        r = rhs.reshape(n, k, n, k).sum(axis=(1, 3)) if k > 1 else rhs
        if self.filter_sigma:
            r = gaussian_filter(r, self.filter_sigma, mode="reflect", radius=2)
        scale = norm(r) * n
        if scale <= np.finfo(np.float64).tiny:
            return np.zeros_like(rhs)
        self.inputs[0, 1] = r * (n * n / scale)
        e = self.operator.raw_inputs(self.inputs)[0].astype(np.float64) * scale
        if self.x is not None:
            e = (self.y @ e) @ self.x.T
        return e


@dataclass(frozen=True)
class HintsConfig:
    omega: float = 1.99
    cadence: int = 16


@dataclass(frozen=True)
class FCGConfig:
    m_pre: int = 2
    m_post: int = 2
    m_trunc: int = 10
    omega: float = 1.4
    filter_sigma: float = 0.0


@dataclass
class SolverTrace:
    solution: np.ndarray
    relative_residual: float
    sweeps: int
    corrections: int
    history: list
    seconds: float


def _dot(x: np.ndarray, y: np.ndarray) -> float:
    return float(ddot(x.ravel(), y.ravel()))


def _neural_step(u: np.ndarray, residual: np.ndarray, apply, predictor) -> None:
    e = predictor(residual)
    ae = apply(e)
    energy = _dot(e, ae)
    if energy > 0.0:
        u += (_dot(residual, e) / energy) * e


def _progress(callback, u: np.ndarray, start: float, elapsed_off: float, rr: float) -> tuple[bool, float]:
    if callback is None:
        return False, elapsed_off
    now = perf_counter()
    done = callback(u, now - start - elapsed_off, rr)
    return bool(done), elapsed_off + perf_counter() - now


def solve_hints(
    stencil,
    rhs: np.ndarray,
    correction=None,
    config: HintsConfig = HintsConfig(),
    *,
    rtol: float = 1e-6,
    max_sweeps: int = 100_000,
    progress=None,
    relaxation: RedBlackSOR | None = None,
) -> SolverTrace:
    """HINTS-SOR with periodic energy-minimizing neural steps, or pure SOR when correction is None."""
    start = perf_counter()
    relax = RedBlackSOR(stencil, config.omega) if relaxation is None else relaxation
    base_norm = max(norm(rhs), np.finfo(float).tiny)
    u = np.zeros_like(rhs)
    residual = rhs
    history, used, calls = [(0, norm(residual) / base_norm)], 0, 0
    elapsed_off = 0.0
    while used < max_sweeps and history[-1][1] > rtol:
        if correction is not None:
            _neural_step(u, residual, stencil.apply, correction)
            calls += 1
        packed = relax.pack(u)
        chunk = min(config.cadence, max_sweeps - used)
        relax.sweep(packed, relax.rhs(rhs), chunk)
        u = relax.unpack(packed)
        used += chunk
        residual = rhs - stencil.apply(u)
        rr = norm(residual) / base_norm
        history.append((used, rr))
        done, elapsed_off = _progress(progress, u, start, elapsed_off, rr)
        if done:
            break
    return SolverTrace(u, history[-1][1], used, calls, history, perf_counter() - start - elapsed_off)


def solve_hints_fcg(
    matrix,
    stencil,
    rhs: np.ndarray,
    correction,
    config: FCGConfig = FCGConfig(),
    *,
    rtol: float = 1e-6,
    maxiter: int = 1500,
    progress=None,
    relaxation: RedBlackSOR | None = None,
) -> SolverTrace:
    """Truncated flexible CG with a symmetric SOR / neural / reverse-SOR preconditioner."""
    start = perf_counter()
    relax = RedBlackSOR(stencil, config.omega) if relaxation is None else relaxation
    shape = rhs.shape
    apply = relax.apply

    u = np.zeros_like(rhs)
    residual = rhs.copy()
    scale = max(norm(rhs), np.finfo(float).tiny)
    rr = norm(residual) / scale
    history, directions = [(0, rr)], []
    sweeps, calls, elapsed_off = 0, 0, 0.0
    packed = np.zeros((shape[0] + 2, shape[1] + 2), dtype=np.float64)
    for iteration in range(1, maxiter + 1):
        if rr <= rtol:
            break
        packed.fill(0.0)
        local_rhs = relax.rhs(residual)
        relax.sweep(packed, local_rhs, config.m_pre)
        z = relax.unpack(packed)
        _neural_step(z, residual - apply(z), apply, correction)
        packed.fill(0.0)
        packed[1:-1, 1:-1] = z
        relax.sweep(packed, local_rhs, config.m_post, reverse=True)
        direction = relax.unpack(packed)
        sweeps += config.m_pre + config.m_post
        calls += 1
        flat = direction.ravel()
        for p, ap, energy in directions:
            daxpy(p, flat, a=-ddot(flat, ap) / energy)
        product = apply(direction)
        energy = _dot(direction, product)
        if not energy > 0.0:
            raise FloatingPointError("HINTS-FCG search direction lost positive energy")
        step = _dot(residual, direction) / energy
        daxpy(flat, u.ravel(), a=step)
        daxpy(product.ravel(), residual.ravel(), a=-step)
        rr = norm(residual) / scale
        if rr <= rtol:
            residual = rhs - (matrix @ u.ravel()).reshape(shape)
            rr = norm(residual) / scale
        history.append((iteration, rr))
        directions.append((flat, product.ravel(), energy))
        if len(directions) > config.m_trunc:
            directions.pop(0)
        done, elapsed_off = _progress(progress, u, start, elapsed_off, rr)
        if done:
            break
    return SolverTrace(u, rr, sweeps, calls, history, perf_counter() - start - elapsed_off)


def tune_sor(scenes, n: int) -> tuple[HintsConfig, dict]:
    burn = max(96, n // 2)
    duration = max(96, n // 2)
    scores = {omega: [] for omega in OMEGAS}
    for scene in scenes:
        _, rhs, stencil = assemble(scene, n, matrix=False)
        scale = norm(rhs)
        for omega in OMEGAS:
            sor = RedBlackSOR(stencil, omega)
            u, b = sor.pack(np.zeros_like(rhs)), sor.rhs(rhs)
            sor.sweep(u, b, burn)
            before = norm(rhs - stencil.apply(sor.unpack(u))) / scale
            t0 = perf_counter()
            sor.sweep(u, b, duration)
            elapsed = perf_counter() - t0
            after = norm(rhs - stencil.apply(sor.unpack(u))) / scale
            contraction = np.log(max(before, 1e-18) / max(after, 1e-18))
            remaining = duration * np.log(max(after, 1e-6) / 1e-6) / max(contraction, 1e-12)
            scores[omega].append({"before": before, "after": after, "timed_seconds": elapsed, "estimated_sweeps": burn + duration + float(remaining)})
    median = {w: float(np.median([v["estimated_sweeps"] for v in rows])) for w, rows in scores.items()}
    selected = min(median, key=median.get)
    return HintsConfig(selected), {"burn_sweeps": burn, "timed_sweeps": duration, "median_predicted_sweeps": median, "per_design": scores}


def tune_hints(scenes, operator, n: int = 128) -> tuple[FCGConfig, list]:
    candidates = (
        FCGConfig(8, 8, omega=1.75),
        FCGConfig(12, 12, omega=1.75),
        FCGConfig(8, 8, omega=1.82),
        FCGConfig(12, 12, omega=1.82),
        FCGConfig(12, 12, omega=1.75, filter_sigma=0.65),
    )
    measurements = [[] for _ in candidates]
    for scene in scenes:
        a, b, s = assemble(scene, n)
        for config, rows in zip(candidates, measurements):
            predictor = NeuralCorrection(scene, n, operator, config.filter_sigma)
            trace = solve_hints_fcg(a, s, b, predictor, config, rtol=1e-5, maxiter=450)
            rows.append({"seconds": trace.seconds, "sweeps": trace.sweeps, "relative_residual": trace.relative_residual, "corrections": trace.corrections})
    eligible = [i for i, rows in enumerate(measurements) if all(row["relative_residual"] <= 1e-5 for row in rows)]
    best = min(eligible or range(len(candidates)), key=lambda i: np.median([row["seconds"] for row in measurements[i]]))
    return candidates[best], list(zip(candidates, measurements))


def convergence_audit(scene, n: int, operator, fcg_config: FCGConfig, sor_config: HintsConfig, *, repeats: int = 2) -> dict:
    matrix, rhs, stencil = assemble(scene, n)
    predictor = NeuralCorrection(scene, n, operator, fcg_config.filter_sigma)
    t0 = perf_counter()
    predictor(rhs)
    warm_inference = perf_counter() - t0
    rows = {"hints_fcg": [], "hints_sor": [], "optimal_sor": []}
    for _ in range(repeats):
        traces = {
            "hints_fcg": solve_hints_fcg(matrix, stencil, rhs, predictor, fcg_config),
            "hints_sor": solve_hints(stencil, rhs, predictor, sor_config),
            "optimal_sor": solve_hints(stencil, rhs, None, sor_config),
        }
        for method, trace in traces.items():
            rows[method].append({"relative_residual": trace.relative_residual, "seconds": trace.seconds, "sweeps": trace.sweeps, "neural_corrections": trace.corrections})
    fm, sm = rows["hints_fcg"], rows["optimal_sor"]
    beats_sweeps = np.median([r["sweeps"] for r in fm]) < np.median([r["sweeps"] for r in sm])
    beats_clock = np.median([r["seconds"] for r in fm]) < np.median([r["seconds"] for r in sm])
    all_reached = all(r["relative_residual"] < 1e-6 for group in rows.values() for r in group)
    return {
        **rows,
        "verified": bool(all_reached and beats_sweeps and beats_clock),
        "beats_optimal_sor_in_sweeps": bool(beats_sweeps),
        "beats_optimal_sor_in_wall_time": bool(beats_clock),
        "all_reached_relres_1e_6": all_reached,
        "warm_neural_correction_seconds": warm_inference,
    }


__all__ = [
    "FCGConfig",
    "HintsConfig",
    "NeuralCorrection",
    "OMEGAS",
    "RedBlackSOR",
    "SolverTrace",
    "convergence_audit",
    "damped_jacobi",
    "solve_hints",
    "solve_hints_fcg",
    "tune_hints",
    "tune_sor",
]
