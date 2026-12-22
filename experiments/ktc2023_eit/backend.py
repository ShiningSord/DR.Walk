"""Apple Metal DR.Walk 2D EIT engine and 32-electrode CEM forward/adjoint estimator."""

from __future__ import annotations

import ctypes as ct
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import subprocess
from time import perf_counter

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy import linalg

from drwalk.cv_stats import estimate_beta_pilot

from .ktc_data import (
    DEFAULT_DATA_DIR,
    ELECTRODES,
    KTC_Z,
    SALINE_REFERENCE,
    DiskCEM,
    ground,
    load_reference,
    solve_grounded,
    voltage_vector,
)

METAL_DIR = Path(__file__).resolve().parent / "metal"
LIBRARY = METAL_DIR / "libdrwalk_eit2d.dylib"
CONTROL = 1
MANUFACTURED = 2
PILOT_STREAM = 0x80000000
_UINT = ct.c_uint32


def ensure_metal_built(*, force: bool = False) -> Path:
    """Compile experiments/ktc2023_eit/metal/libdrwalk_eit2d.dylib if absent or forced."""
    if force or not LIBRARY.is_file():
        cmd = ["make", "-C", str(METAL_DIR)]
        if force:
            cmd.append("clean")
        cmd.append("all")
        subprocess.run(cmd, check=True)
    return LIBRARY


def metal_available() -> bool:
    """Return True if the Apple Metal EIT GPU engine initializes cleanly."""
    try:
        ensure_metal_built()
        eng = MetalEngine(LIBRARY)
        return bool(eng.device.name.startswith("Apple "))
    except Exception:
        return False


class _Problem(ct.Structure):
    _fields_ = [
        ("grid", _UINT),
        ("max_steps", _UINT),
        ("features", _UINT),
        ("lookup_size", _UINT),
        ("eps_interface", ct.c_float),
        ("eps_electrode", ct.c_float),
        ("max_mu", ct.c_float),
        ("mu", ct.c_float * ELECTRODES),
        ("slope_minus", ct.c_float),
        ("slope_plus", ct.c_float),
        ("slope_y", ct.c_float),
        ("intercept", ct.c_float),
    ]


class _Batch(ct.Structure):
    _fields_ = [
        (name, _UINT)
        for name in (
            "queries",
            "walks",
            "streams",
            "first_stream",
            "first_walk",
            "seed_lo",
            "seed_hi",
            "partials",
        )
    ]


class _Stats(ct.Structure):
    _fields_ = [
        ("gpu_seconds", ct.c_double),
        ("total_steps", ct.c_uint64),
        ("truncated_walks", ct.c_uint64),
    ]


@dataclass(frozen=True)
class Device:
    name: str
    threadgroup_memory: int
    simd_width: int


@dataclass(frozen=True)
class WalkStats:
    gpu_seconds: float = 0.0
    total_steps: int = 0
    truncated_walks: int = 0
    walks: int = 0

    @property
    def walks_per_second(self) -> float:
        return self.walks / self.gpu_seconds if self.gpu_seconds else 0.0

    def __add__(self, other: WalkStats) -> WalkStats:
        return WalkStats(
            self.gpu_seconds + other.gpu_seconds,
            self.total_steps + other.total_steps,
            self.truncated_walks + other.truncated_walks,
            self.walks + other.walks,
        )


@dataclass(frozen=True)
class WalkEstimate:
    base: np.ndarray
    control: np.ndarray | None
    raw: np.ndarray | None
    stats: WalkStats

    def corrected(self, beta: float | np.ndarray = 0.0) -> np.ndarray:
        beta = np.asarray(beta)
        if not np.all(np.isfinite(beta)) or np.any((beta < 0) | (beta > 1)):
            raise ValueError("beta must lie in [0, 1]")
        if self.control is None:
            if np.any(beta):
                raise ValueError("A nonzero beta requires a control walk")
            return self.base
        if beta.ndim:
            if beta.shape != (self.base.shape[1],):
                raise ValueError("Provide a scalar beta or one value per query")
            beta = beta.reshape(1, len(beta), *([1] * (self.base.ndim - 2)))
        return self.base - beta * self.control


def _array(data, shape, label, dtype=np.float32):
    a = np.ascontiguousarray(data, dtype=dtype)
    if a.shape != shape or not np.all(np.isfinite(a)):
        raise ValueError(f"{label} must be finite with shape {shape}")
    return a


def _pointer(a: np.ndarray | None):
    return None if a is None else a.ctypes.data


class MetalEngine:
    """Low-level Metal batched point and antithetic gradient walks."""

    def __init__(self, path: Path | None = None):
        lib_path = ensure_metal_built() if path is None else Path(path)
        try:
            self._lib = ct.CDLL(str(lib_path))
        except OSError as error:
            raise RuntimeError(f"Build the EIT Metal library with `make -C metal all` ({lib_path})") from error
        self._lib.eit_last_error.restype = ct.c_char_p
        self._lib.eit_device.argtypes = [ct.POINTER(ct.c_char), _UINT, ct.POINTER(_UINT), ct.POINTER(_UINT)]
        self._lib.eit_philox_words.argtypes = [ct.c_void_p, _UINT, ct.c_void_p, ct.c_int]
        args = [
            ct.POINTER(_Problem),
            *([ct.c_void_p] * 4),
            ct.POINTER(_Batch),
            *([ct.c_void_p] * 3),
            ct.POINTER(_Stats),
        ]
        self._lib.eit_metal_point_walks.argtypes = args
        self._lib.eit_metal_grad_walks.argtypes = args
        name, memory, width = ct.create_string_buffer(256), _UINT(), _UINT()
        self._check(self._lib.eit_device(name, ct.sizeof(name), ct.byref(memory), ct.byref(width)))
        self.device = Device(name.value.decode(), memory.value, width.value)

    def _check(self, code: int):
        if code:
            raise RuntimeError(self._lib.eit_last_error().decode())

    def philox_words(self, counters: np.ndarray, *, gpu: bool = True) -> np.ndarray:
        counters = np.ascontiguousarray(counters, dtype=np.uint32)
        if counters.ndim != 2 or counters.shape[1] != 6 or len(counters) >= 2**32:
            raise ValueError("Expected [count, 6] Philox counters and keys")
        output = np.empty((len(counters), 4), np.uint32)
        self._check(self._lib.eit_philox_words(_pointer(counters), len(counters), _pointer(output), int(gpu)))
        return output

    def point_walks(self, xy, sigma, mu, **kwargs) -> WalkEstimate:
        return self._walk(False, xy, sigma, mu, **kwargs)

    def grad_walks(self, xy, sigma, mu, **kwargs) -> WalkEstimate:
        return self._walk(True, xy, sigma, mu, **kwargs)

    def _walk(
        self,
        gradient,
        xy,
        sigma,
        mu,
        *,
        lookup=None,
        control=None,
        projection=None,
        walks=1024,
        streams=1,
        seed=0,
        first_stream=0,
        first_walk=0,
        max_steps=262144,
        eps_interface=1e-5,
        eps_electrode=1e-5,
        manufactured=None,
    ) -> WalkEstimate:
        sigma = np.asarray(sigma)
        if sigma.ndim != 2 or not 2 <= len(sigma) <= 32:
            raise ValueError("Expected a square conductivity grid of size 2-32")
        g = len(sigma)
        sigma = _array(sigma, (g, g), "Conductivity")
        queries = len(xy)
        xy = _array(xy, (queries, 2), "Query")
        mu = _array(np.broadcast_to(mu, (32,)), (32,), "Robin coefficients")
        if not (
            0 < walks <= 2**32 - first_walk
            and 0 <= first_walk < 2**32
            and 0 <= first_stream < 2**32
            and 0 < streams <= min(64, 2**32 - first_stream)
            and 0 <= seed < 2**64
            and 0 < max_steps <= 2**24
            and 0 < queries < 2**32
        ):
            raise ValueError("Invalid EIT walk budget or Philox range")
        size = 0
        if lookup is not None:
            shape = np.shape(lookup)
            if len(shape) != 4:
                raise ValueError("Expected a four-dimensional edge-gradient lookup")
            size = shape[-2]
            lookup = _array(lookup, (2, g + 1, size, 32), "Edge-gradient lookup")
        if control is not None:
            control = _array(control, (g + 1, g + 1, 32), "Q1 control")
        dims = 2 if gradient else 1
        if projection is not None:
            if not gradient and np.shape(projection) == (queries, 32):
                projection = np.asarray(projection)[:, None, :]
            projection = _array(projection, (queries, dims, 32), "Raw projection")
        flag = (CONTROL if control is not None else 0) | (MANUFACTURED if manufactured is not None else 0)
        exact = _array((0.0,) * 4 if manufactured is None else manufactured, (4,), "Manufactured coefficients")
        p = _Problem(g, max_steps, flag, size, eps_interface, eps_electrode, 0.0, (ct.c_float * 32)(*mu), *exact)
        raw = np.empty((streams, queries, walks, 2), dtype=np.float32) if projection is not None else None
        fields = 2 if control is not None else 1
        average = np.zeros((streams, queries, fields, dims, 32), dtype=np.float64)
        stats = WalkStats()
        fn = self._lib.eit_metal_grad_walks if gradient else self._lib.eit_metal_point_walks
        width = self.device.simd_width
        block_bytes = 32 * dims * fields * 4 + (width * 8 if raw is not None else 0)
        chunk = max(1, (96 << 20) // (queries * streams * block_bytes)) * width
        chunk = min(chunk, max(width, (1 << 21) // (queries * streams * width) * width))
        for start in range(0, walks, chunk):
            count = min(walks - start, chunk)
            b = _Batch(
                queries,
                count,
                streams,
                first_stream,
                first_walk + start,
                seed & 0xFFFFFFFF,
                seed >> 32,
                0,
            )
            sums = np.empty(average.shape, np.float32)
            samples = np.empty((streams, queries, count, 2), np.float32) if raw is not None else None
            s = _Stats()
            self._check(
                fn(
                    ct.byref(p),
                    _pointer(xy),
                    _pointer(sigma),
                    _pointer(lookup),
                    _pointer(control),
                    ct.byref(b),
                    _pointer(projection),
                    _pointer(sums),
                    _pointer(samples),
                    ct.byref(s),
                )
            )
            stats += WalkStats(s.gpu_seconds, s.total_steps, s.truncated_walks, streams * queries * count)
            if s.truncated_walks:
                raise RuntimeError(f"{s.truncated_walks} Metal trajectories exceeded {max_steps} steps")
            average += (count / walks) * sums.astype(np.float64)
            if raw is not None:
                raw[:, :, start : start + count] = samples
        base = average[:, :, 0]
        cv = average[:, :, 1] if control is not None else None
        if not gradient:
            base = base[..., 0, :]
            cv = cv[..., 0, :] if cv is not None else None
        return WalkEstimate(base, cv, raw, stats)


@dataclass(frozen=True)
class PilotFit:
    beta: np.ndarray
    variance_ratio: np.ndarray
    equal_time_ratio: np.ndarray
    cost_ratio: float
    seconds: float = 0.0


def fit_beta(samples: np.ndarray, cost_ratio: float, gate: float = 1.05) -> PilotFit:
    """Fit cost-gated beta from independent [query, pilot walk, (base, control)] samples."""
    samples = np.asarray(samples, dtype=float)
    if (
        samples.ndim != 3
        or samples.shape[1] < 4
        or samples.shape[2] != 2
        or not np.all(np.isfinite(samples))
        or not 0 < cost_ratio < np.inf
        or not 0 < gate < np.inf
    ):
        raise ValueError("Invalid pilot walks, cost ratio or gate")
    a_raw, c_raw = samples[..., 0], samples[..., 1]
    beta = estimate_beta_pilot(a_raw, c_raw, delta_0=1e-30, clip_max=1.0, axis=1)
    a = a_raw - a_raw.mean(axis=1, keepdims=True)
    c = c_raw - c_raw.mean(axis=1, keepdims=True)
    a2 = np.einsum("qw,qw->q", a, a)
    residual = a - beta[:, None] * c
    variance = np.einsum("qw,qw->q", residual, residual)
    ratio = np.divide(a2, variance, out=np.ones_like(a2), where=(a2 > 0) & (variance > 0))
    ratio[(a2 > 0) & (variance == 0)] = np.inf
    adjusted = ratio / cost_ratio
    return PilotFit(np.where(adjusted > gate, beta, 0.0), ratio, adjusted, cost_ratio)


def active_mask(grid: int, radius: float = 0.94) -> np.ndarray:
    """Cells fully inside the safe radius, indexed from bottom to top."""
    if grid not in range(2, 33) or not 0 < radius <= 0.97:
        raise ValueError("Expected grid in 2-32 and a safe radius in (0, .97]")
    lines = np.linspace(-1, 1, grid + 1)
    far = np.maximum(lines[1:] ** 2, lines[:-1] ** 2)
    return far[:, None] + far < radius**2


@lru_cache(maxsize=2)
def _edge_lookup(disk: DiskCEM, grid: int, active_radius: float) -> np.ndarray:
    size = 1025
    t = np.linspace(-1, 1, size)
    lines = np.linspace(-1, 1, grid + 1)
    x, y = np.meshgrid(lines, t, indexing="ij")
    values = np.zeros((2, grid + 1, size, 32), np.float32)
    valid = x * x + y * y <= (active_radius + 0.006) ** 2
    points = np.stack((x[valid], y[valid]), axis=-1)
    values[0, valid] = disk.grad_psi0(points)[:, 0]
    values[1, valid] = disk.grad_psi0(points[:, ::-1])[:, 1]
    return values


@dataclass(frozen=True)
class Quadrature:
    points: np.ndarray
    cells: np.ndarray
    weights: np.ndarray


@lru_cache(maxsize=32)
def _cached_quadrature(grid: int, selection: bytes, order: int) -> Quadrature:
    return grid_quadrature(np.frombuffer(selection, dtype=bool).reshape(grid, grid), order)


@lru_cache(maxsize=32)
def _cached_baseline(disk: DiskCEM, grid: int, selection: bytes, order: int):
    q = _cached_quadrature(grid, selection, order)
    return q, disk.grad_psi0(q.points)


@lru_cache(maxsize=32)
def _pilot_sites(points: bytes, count: int) -> tuple[np.ndarray, np.ndarray]:
    """Cover the disk with farthest-first probes and assign each query its nearest probe."""
    xy = np.frombuffer(points, dtype=np.float64).reshape(-1, 2)
    distances = np.square(xy).sum(axis=1)
    site = int(np.argmin(distances))
    sites, rows = [], []
    for _ in range(count):
        sites.append(site)
        distance = np.square(xy - xy[site]).sum(axis=1)
        rows.append(distance)
        distances = distance if len(sites) == 1 else np.minimum(distances, distance)
        site = int(np.argmax(distances))
    return np.array(sites), np.argmin(rows, axis=0)


def grid_quadrature(mask: np.ndarray, order: int = 2, *, cut_order: int | None = None) -> Quadrature:
    """Tensor Gauss integration on cells, with split limits on cut disk cells."""
    g = len(mask)
    xg, wg = leggauss(order)
    xc, wc = leggauss(cut_order or max(order, 8))
    h = 2 / g
    points, weights, cells = [], [], []
    for j, i in np.argwhere(mask):
        a, b, c, d = i * h - 1, (i + 1) * h - 1, j * h - 1, (j + 1) * h - 1
        full = max(a * a, b * b) + max(c * c, d * d) <= 1
        if full:
            cuts = [a, b]
        else:
            r = np.sqrt(np.maximum(0.0, 1 - np.square([c, d])))
            cuts = np.unique(np.clip(np.r_[a, b, -r, r], a, b))
        xnodes, xweights = (xg, wg) if full else (xc, wc)
        for left, right in zip(cuts[:-1], cuts[1:]):
            x = left + (xnodes + 1) * (right - left) / 2
            edge = np.sqrt(1 - x * x)
            lo, hi = np.maximum(c, -edge), np.minimum(d, edge)
            valid = hi > lo
            if not np.any(valid):
                continue
            ymax, ymin = hi[valid, None], lo[valid, None]
            ys = ymin + (ymax - ymin) * (xnodes + 1) / 2
            xy = np.stack((np.broadcast_to(x[valid, None], ys.shape), ys), axis=-1).reshape(-1, 2)
            weight = (right - left) * xweights[valid, None] * (ymax - ymin) * xweights / 4
            points.extend(xy)
            weights.extend(weight.ravel())
            cells.extend([j * g + i] * len(xy))
    return Quadrature(np.asarray(points).reshape(-1, 2), np.asarray(cells, dtype=int), np.asarray(weights))


@dataclass(frozen=True)
class ForwardResult:
    Uel: np.ndarray
    dU: np.ndarray
    Y: np.ndarray
    stats: WalkStats
    pilot: PilotFit | None = None


@dataclass(frozen=True)
class AdjointResult:
    loss: float
    gradient: np.ndarray
    background_gradient: float | None
    forward: ForwardResult
    pilot: PilotFit | None


class MetalCEM:
    """Full CEM Green correction on a cellwise-constant conductivity grid."""

    def __init__(
        self,
        grid: int = 16,
        *,
        sigma_bg: float = SALINE_REFERENCE,
        z: float | np.ndarray = KTC_Z,
        safe_radius: float = 0.94,
        aliases: int = 120,
        injections=None,
        mpat=None,
        engine: MetalEngine | None = None,
        data_root: Path = DEFAULT_DATA_DIR,
    ):
        self.engine = MetalEngine() if engine is None else engine
        self.grid = grid
        self.active = active_mask(grid, safe_radius)
        self.safe_radius = safe_radius
        self.disk = DiskCEM(sigma_bg, z, aliases)
        if injections is None or mpat is None:
            i, m, _ = load_reference(data_root)
            injections = i if injections is None else injections
            mpat = m if mpat is None else mpat
        self.injections = np.asarray(injections, dtype=float)
        self.mpat = np.asarray(mpat, dtype=float)
        for name, a in (("Injections", self.injections), ("Measurement patterns", self.mpat)):
            if a.ndim != 2 or a.shape[0] != 32 or not np.all(np.isfinite(a)) or np.max(np.abs(a.sum(axis=0))) > 1e-9:
                raise ValueError(f"{name} must have 32 rows and zero column sums")
        self.reference = self.disk.measure(self.injections, self.mpat)

    def _sigma(self, sigma) -> np.ndarray:
        native = np.asarray(sigma)
        a = _array(sigma, (self.grid, self.grid), "Conductivity", dtype=np.float64)
        if native.dtype.kind == "f" and native.dtype.itemsize < a.dtype.itemsize:
            rounded = np.asarray(self.disk.sigma, dtype=native.dtype)
            a = np.where(a == rounded, self.disk.sigma, a)
        if np.any(a <= 0) or np.any(a[~self.active] != self.disk.sigma):
            raise ValueError("Conductivity must be positive, with fixed saline in the water collar")
        return a

    def _fields(
        self,
        sigma,
        q,
        g0,
        *,
        walks,
        streams,
        seed,
        control,
        beta,
        pilot_walks,
        gate,
        cost_ratio,
        pilot_queries,
    ):
        if np.all(sigma == self.disk.sigma) and control is None:
            return np.broadcast_to(g0, (streams, *g0.shape)), g0, WalkStats(), None
        table = None if np.all(sigma == self.disk.sigma) else _edge_lookup(self.disk, self.grid, self.safe_radius)
        opts = dict(lookup=table, seed=seed)
        pilot = None
        pilot_stats = WalkStats()
        if isinstance(beta, str):
            pilot_start = perf_counter()
            if beta != "pilot" or control is None:
                raise ValueError("Use 'pilot' with a Q1 control to fit beta")
            if pilot_queries is not None and (pilot_queries < 1 or cost_ratio is None):
                raise ValueError("A sparse pilot requires positive pilot_queries and a calibrated cost ratio")
            points = q.points
            assignment = None
            if pilot_queries is not None and pilot_queries < len(points):
                indices, assignment = _pilot_sites(points.tobytes(), pilot_queries)
                points = points[indices]
            rng = np.random.default_rng(seed ^ 0xE17)
            projection = rng.choice((-1.0, 1.0), size=(len(points), 2, ELECTRODES)).astype(np.float32)
            if cost_ratio is None:
                for nodes in (None, control):
                    self.engine.grad_walks(
                        q.points[:1],
                        sigma,
                        self.disk.mu,
                        control=nodes,
                        walks=32,
                        first_stream=PILOT_STREAM - 1,
                        **opts,
                    )
            sample = self.engine.grad_walks(
                points,
                sigma,
                self.disk.mu,
                control=control,
                projection=projection,
                walks=pilot_walks,
                first_stream=PILOT_STREAM,
                **opts,
            )
            pilot_stats = sample.stats
            if cost_ratio is None:
                vanilla = self.engine.grad_walks(
                    q.points,
                    sigma,
                    self.disk.mu,
                    walks=pilot_walks,
                    first_stream=PILOT_STREAM,
                    **opts,
                )
                pilot_stats += vanilla.stats
                cost_ratio = sample.stats.gpu_seconds / vanilla.stats.gpu_seconds
            fitted = fit_beta(sample.raw[0], cost_ratio, gate)
            if assignment is None:
                assignment = slice(None)
            pilot = PilotFit(
                fitted.beta[assignment],
                fitted.variance_ratio[assignment],
                fitted.equal_time_ratio[assignment],
                cost_ratio,
                perf_counter() - pilot_start,
            )
            beta = pilot.beta
        selected = control if np.any(beta) else None
        result = self.engine.grad_walks(
            q.points,
            sigma,
            self.disk.mu,
            control=selected,
            walks=walks,
            streams=streams,
            **opts,
        )
        return g0[None] + result.corrected(beta), g0, pilot_stats + result.stats, pilot

    def _admittance(self, sigma, q, fields, g0):
        w = (sigma.ravel()[q.cells] - self.disk.sigma) * q.weights
        y = self.disk.Y0 + np.einsum("q,qik,...qim->...km", w, g0, fields, optimize=True)
        return ground(y)

    def _result(self, y, stats, pilot=None):
        try:
            u = solve_grounded(y, self.injections)
        except linalg.LinAlgError as error:
            raise RuntimeError("The sampled CEM is not positive definite. Increase the walk budget.") from error
        voltages = voltage_vector(self.mpat.T @ u)
        return ForwardResult(voltages, voltages - self.reference, y, stats, pilot)

    def _interface_admittance(self, sigma, *, order, walks, streams, seed, control, beta):
        """Integrate the Green correction by parts in each cell."""
        g = self.grid
        h = 2 / g
        nodes, weights = leggauss(order)
        points, axes, jumps = [], [], []
        for axis, a in enumerate((sigma, sigma.T)):
            for j, i in np.argwhere(a[:, 1:] != a[:, :-1]):
                normal = np.full(order, (i + 1) * h - 1)
                tangent = (j + (nodes + 1) / 2) * h - 1
                point = np.column_stack((normal, tangent))
                points.extend(point if axis == 0 else point[:, ::-1])
                axes.extend([axis] * order)
                jumps.extend((a[j, i] - a[j, i + 1]) * weights * (h / 2))
        points = np.asarray(points)
        baseline = self.disk.psi0(points)
        normal = self.disk.grad_psi0(points)[np.arange(len(points)), axes]
        result = self.engine.point_walks(
            points,
            sigma,
            self.disk.mu,
            lookup=_edge_lookup(self.disk, g, self.safe_radius),
            control=control if np.any(beta) else None,
            walks=walks,
            streams=streams,
            seed=seed,
        )
        psi = baseline + result.corrected(beta).mean(axis=0)
        y = self.disk.Y0 + (normal.T * jumps) @ psi
        return ground(y), result.stats

    def forward(
        self,
        sigma,
        *,
        walks=1024,
        streams=1,
        order=2,
        seed=0,
        control=None,
        beta=0.0,
        pilot_walks=256,
        gate=1.05,
        integration="volume",
        cost_ratio: float | None = None,
        pilot_queries: int | None = None,
    ) -> ForwardResult:
        sigma = self._sigma(sigma)
        changed = sigma != self.disk.sigma
        if not changed.any():
            return self._result(self.disk.Y0, WalkStats())
        if integration == "interface":
            if isinstance(beta, str):
                raise ValueError("Pass a scalar beta for interface integration")
            y, stats = self._interface_admittance(
                sigma,
                order=order,
                walks=walks,
                streams=streams,
                seed=seed,
                control=control,
                beta=beta,
            )
            return self._result(y, stats)
        if integration != "volume":
            raise ValueError("Integration must be volume or interface")
        q, g0 = _cached_baseline(self.disk, self.grid, changed.tobytes(), order)
        fields, g0, stats, pilot = self._fields(
            sigma,
            q,
            g0,
            walks=walks,
            streams=streams,
            seed=seed,
            control=control,
            beta=beta,
            pilot_walks=pilot_walks,
            gate=gate,
            cost_ratio=cost_ratio,
            pilot_queries=pilot_queries,
        )
        return self._result(self._admittance(sigma, q, fields.mean(axis=0), g0), stats, pilot)

    def adjoint(
        self,
        sigma,
        observed,
        *,
        reference=None,
        vincl=None,
        weights=None,
        parameter_mask=None,
        background=False,
        walks=1024,
        order=2,
        seed=0,
        control=None,
        beta=0.0,
        pilot_walks=256,
        gate=1.05,
        cost_ratio: float | None = None,
        pilot_queries: int | None = None,
    ) -> AdjointResult:
        """Cyclic three-stream contraction for 1/2 ||W^(1/2)(Uel - reference - observed)||^2."""
        sigma = self._sigma(sigma)
        size = self.mpat.shape[1] * self.injections.shape[1]
        observed = np.asarray(observed, dtype=float).reshape(size, order="F")
        fixed = np.zeros(size) if reference is None else np.asarray(reference, dtype=float).reshape(size, order="F")
        mask = np.isfinite(observed) if vincl is None else np.asarray(vincl, dtype=bool).reshape(size, order="F")
        weight = np.ones(size) if weights is None else np.asarray(weights, dtype=float).reshape(size, order="F")
        if not (
            np.all(np.isfinite(observed[mask]))
            and np.all(np.isfinite(fixed[mask]))
            and np.all(np.isfinite(weight[mask]))
            and np.all(weight[mask] >= 0)
        ):
            raise ValueError("Invalid adjoint observations, reference or weights")
        weight = np.where(mask, weight, 0.0)
        target = np.where(mask, observed + fixed, 0.0)
        parameters = self.active if parameter_mask is None else np.asarray(parameter_mask, dtype=bool)
        if parameters.shape != self.active.shape or np.any(parameters & ~self.active):
            raise ValueError("Cell parameters must lie inside the safe radius")
        selection = np.ones_like(parameters) if background else parameters | (sigma != self.disk.sigma)
        q, g0 = _cached_baseline(self.disk, self.grid, selection.tobytes(), order)
        fields, g0, stats, pilot = self._fields(
            sigma,
            q,
            g0,
            walks=walks,
            streams=3,
            seed=seed,
            control=control,
            beta=beta,
            pilot_walks=pilot_walks,
            gate=gate,
            cost_ratio=cost_ratio,
            pilot_queries=pilot_queries,
        )
        ys = self._admittance(sigma, q, fields, g0)
        forward = self._result(ys.mean(axis=0), stats)
        density = np.zeros(len(q.points))
        background_derivative = 0.0 if background else None
        inside_params = parameters.ravel()[q.cells]
        for a in range(3):
            u = solve_grounded(ys[a], self.injections)
            residual = weight * (voltage_vector(self.mpat.T @ u) - target)
            r = residual.reshape(self.mpat.shape[1], self.injections.shape[1], order="F")
            lam = solve_grounded(ys[a], self.mpat @ r)
            b, c = (a + 1) % 3, (a + 2) % 3
            coupling = u @ lam.T
            sample = -np.einsum("qim,mn,qin->q", fields[b], coupling, fields[c], optimize=True)
            density += sample / 3
            if background:
                baseline = -np.einsum("qim,mn,qin->q", g0, coupling, g0, optimize=True)
                whole_disk = -np.sum(self.disk.bulk_gram * coupling)
                background_derivative += (
                    whole_disk + np.dot(q.weights, np.where(inside_params, -baseline, sample - baseline))
                ) / 3
        by_cell = np.bincount(q.cells, weights=q.weights * density, minlength=self.grid**2).reshape(sigma.shape)
        residual = forward.Uel - target
        loss = 0.5 * np.dot(weight, residual**2)
        return AdjointResult(float(loss), np.where(parameters, by_cell, 0.0), background_derivative, forward, pilot)
