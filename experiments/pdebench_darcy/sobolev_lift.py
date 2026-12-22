"""Trend-preserving biharmonic DCT-II Sobolev lift and continuous-trace 2D cubic B-splines."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.fft import dct, dctn, dst, idct, idst
from scipy.interpolate import BSpline
from scipy.linalg import solve_banded

from .problems import ALL_DIRICHLET, BOTTOM, LEFT, RIGHT, TOP


@lru_cache(maxsize=24)
def _prefilter(n: int) -> np.ndarray:
    if n < 3:
        raise ValueError("a not-a-knot cubic spline needs at least four nodes")
    band = np.zeros((9, n + 3))
    for row, cols, vals in ((0, np.arange(5), [1, -4, 6, -4, 1]), (n + 2, np.arange(n - 2, n + 3), [1, -4, 6, -4, 1])):
        band[4 + row - cols, cols] = vals
    cols = np.arange(1, n + 2)
    band[5, cols - 1] = 1
    band[4, cols] = 4
    band[3, cols + 1] = 1
    return band


def _coefficients(values: np.ndarray, axis: int) -> np.ndarray:
    moved = np.moveaxis(values, axis, 0)
    n = len(moved) - 1
    rhs = np.zeros((n + 3, int(np.prod(moved.shape[1:], dtype=int))))
    rhs[1:-1] = 6.0 * moved.reshape(n + 1, -1)
    solved = solve_banded((4, 4), _prefilter(n), rhs, overwrite_b=True, check_finite=False)
    return np.moveaxis(solved.reshape(n + 3, *moved.shape[1:]), 0, axis)


@lru_cache(maxsize=24)
def _basis(n: int) -> BSpline:
    return BSpline(np.arange(-3, n + 4, dtype=float), np.eye(n + 3), 3)


@dataclass(frozen=True)
class BSpline2D:
    """Piecewise tensor-product cubic splines with padded cardinal coefficients."""

    x: np.ndarray
    y: np.ndarray
    coefficients: np.ndarray
    continuous: bool = False

    @classmethod
    def from_nodes(cls, x, y, values, *, continuous: bool = False) -> BSpline2D:
        arr = np.asarray(values, dtype=np.float64)
        if arr.ndim != 4 or arr.shape[:2] != (len(y) - 1, len(x) - 1) or not np.isfinite(arr).all():
            raise ValueError("spline nodes must be a finite (blocks_y, blocks_x, nodes_y, nodes_x) array")
        c = _coefficients(_coefficients(arr, -1), -2)
        return cls(np.asarray(x), np.asarray(y), np.ascontiguousarray(c, dtype=np.float32), continuous)

    @property
    def intervals(self) -> tuple[int, int]:
        return self.coefficients.shape[-1] - 3, self.coefficients.shape[-2] - 3

    def evaluate(self, points, blocks=None) -> np.ndarray:
        xy = np.asarray(points, dtype=float)
        nx, ny = self.intervals
        if blocks is None:
            ix = np.clip(np.searchsorted(self.x, xy[:, 0], side="right") - 1, 0, len(self.x) - 2)
            iy = np.clip(np.searchsorted(self.y, xy[:, 1], side="right") - 1, 0, len(self.y) - 2)
        else:
            ix, iy = np.asarray(blocks, dtype=int).T
        sx, sy = nx / (self.x[ix + 1] - self.x[ix]), ny / (self.y[iy + 1] - self.y[iy])
        x = np.clip((xy[:, 0] - self.x[ix]) * sx, 0.0, nx)
        y = np.clip((xy[:, 1] - self.y[iy]) * sy, 0.0, ny)
        c = self.coefficients[iy, ix]
        bx, by = _basis(nx), _basis(ny)
        wx, wy = bx(x), by(y)

        def contract(a, b):
            return np.einsum("pi,pij,pj->p", a, c, b, optimize=True)

        return np.stack(
            (
                contract(wy, wx),
                sx * contract(wy, bx(x, nu=1)),
                sy * contract(by(y, nu=1), wx),
                sx * sx * contract(wy, bx(x, nu=2)) + sy * sy * contract(by(y, nu=2), wx),
            ),
            axis=-1,
        )


@dataclass(frozen=True)
class BSplineGrid2D:
    """One globally C^2 cardinal cubic B-spline over the entire unit square [0, 1]^2."""

    coefficients: np.ndarray

    @classmethod
    def from_nodes(cls, values) -> BSplineGrid2D:
        arr = np.asarray(values, dtype=np.float64)
        if arr.ndim != 2 or min(arr.shape) < 4 or not np.isfinite(arr).all():
            raise ValueError("expected a finite two-dimensional nodal array with at least four nodes per axis")
        coeff = _coefficients(_coefficients(arr, -1), -2)
        return cls(np.ascontiguousarray(coeff, dtype=np.float32))

    @property
    def intervals(self) -> tuple[int, int]:
        sy, sx = self.coefficients.shape
        return sx - 3, sy - 3

    def evaluate(self, points, blocks=None) -> np.ndarray:
        unit = np.array([0.0, 1.0])
        return BSpline2D(unit, unit, self.coefficients[None, None], True).evaluate(points)


def _trend(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    return np.stack(tuple(u * v for u in (np.ones_like(x), x, x * x) for v in (np.ones_like(y), y, y * y)), axis=-1)


@lru_cache(maxsize=32)
def _transforms(cx: int, cy: int, sx: int, sy: int, wx: float, wy: float, smooth_length: float):
    u, v = (np.arange(cx) + 0.5) / cx, (np.arange(cy) + 0.5) / cy
    ux, uy = np.linspace(0.0, 1.0, sx + 1), np.linspace(0.0, 1.0, sy + 1)
    tc = _trend(*np.meshgrid(u - 0.5, v - 0.5, indexing="xy")).reshape(cx * cy, -1)
    tn = _trend(*np.meshgrid(ux - 0.5, uy - 0.5, indexing="xy")).reshape((sx + 1) * (sy + 1), -1)
    kx, ky = np.arange(cx) * np.pi / wx, np.arange(cy) * np.pi / wy
    multiplier = 1.0 / (1.0 + smooth_length**4 * (ky[:, None] ** 2 + kx[None, :] ** 2) ** 2)

    def interpolate(n: int, nodes: np.ndarray) -> np.ndarray:
        a = np.sqrt(2.0 / n) * np.cos(np.pi * nodes[:, None] * np.arange(n))
        a[:, 0] /= np.sqrt(2.0)
        return a

    return tc, np.linalg.pinv(tc), tn, multiplier, interpolate(cx, ux), interpolate(cy, uy)


@lru_cache(maxsize=12)
def _blends(sx: int, sy: int):
    x = np.linspace(0.0, 1.0, sx + 1)
    y = np.linspace(0.0, 1.0, sy + 1)
    x = x * x * (3.0 - 2.0 * x)
    y = y * y * (3.0 - 2.0 * y)
    return (1.0 - x, x), (1.0 - y, y)


def _project_trace(nodes: np.ndarray, a: np.ndarray) -> np.ndarray:
    my, mx, ly, lx = nodes.shape
    px, py = _blends(lx - 1, ly - 1)
    weighted, mass = np.zeros((my + 1, mx + 1)), np.zeros((my + 1, mx + 1))
    for j in (0, 1):
        for i in (0, 1):
            weighted[j : j + my, i : i + mx] += a * nodes[:, :, -j, -i]
            mass[j : j + my, i : i + mx] += a
    consensus = weighted / mass
    for j in (0, 1):
        for i in (0, 1):
            delta = consensus[j : j + my, i : i + mx] - nodes[:, :, -j, -i]
            nodes += delta[..., None, None] * py[j][:, None] * px[i]
            nodes[:, :, -j, -i] = consensus[j : j + my, i : i + mx]
    if mx > 1:
        left, right = nodes[:, :-1, :, -1], nodes[:, 1:, :, 0]
        al, ar = a[:, :-1, None], a[:, 1:, None]
        common = (al * left + ar * right) / (al + ar)
        common[..., [0, -1]] = left[..., [0, -1]]
        nodes[:, :-1] += (common - left)[..., None] * px[1]
        nodes[:, 1:] += (common - right)[..., None] * px[0]
        left[:] = right[:] = common
    if my > 1:
        low, high = nodes[:-1, :, -1, :], nodes[1:, :, 0, :]
        ab, at = a[:-1, :, None], a[1:, :, None]
        common = (ab * low + at * high) / (ab + at)
        common[..., [0, -1]] = low[..., [0, -1]]
        nodes[:-1] += (common - low)[..., None, :] * py[1][:, None]
        nodes[1:] += (common - high)[..., None, :] * py[0][:, None]
        low[:] = high[:] = common
    return nodes


def _filter_block(arrays: np.ndarray, sx: int, sy: int, n: int, smooth_length: float) -> np.ndarray:
    cy, cx = arrays.shape[-2:]
    tc, inverse, tn, multiplier, rx, ry = _transforms(cx, cy, sx, sy, cx / n, cy / n, smooth_length)
    values = arrays.reshape(-1, cx * cy)
    trend = values @ inverse.T
    residual = (values - trend @ tc.T).reshape(-1, cy, cx)
    modes = dctn(residual, type=2, axes=(-2, -1), norm="ortho") * multiplier
    nodal_trend = (trend @ tn.T).reshape(-1, sy + 1, sx + 1)
    return nodal_trend + (ry @ modes) @ rx.T


@lru_cache(maxsize=24)
def _unit_wall_slopes(n: int, side: int) -> np.ndarray:
    derivative = _basis(n)(side * n, nu=1) @ _coefficients(np.eye(n + 1), 0)
    return (n if side else -n) * derivative


@lru_cache(maxsize=64)
def _harmonic_neumann_profiles(n: int, side: int, d_lo: bool, d_hi: bool, opp_dirichlet: bool) -> np.ndarray:
    axis = np.linspace(0.0, 1.0, n + 1)
    t = axis if side else 1.0 - axis
    if d_lo and d_hi:
        k = np.arange(1, n, dtype=np.float64) * np.pi
    elif not d_lo and not d_hi:
        k = np.arange(n + 1, dtype=np.float64) * np.pi
    else:
        k = (np.arange(n, dtype=np.float64) + 0.5) * np.pi
    profiles = np.empty((n + 1, len(k)), dtype=np.float64)
    nonzero = k > 0
    kn = k[nonzero][None, :]
    e_hi = np.exp(-kn * (1.0 - t[:, None]))
    e_lo = np.exp(-kn * (1.0 + t[:, None]))
    e_2k = np.exp(-2.0 * kn)
    if opp_dirichlet:
        profiles[:, nonzero] = (e_hi - e_lo) / (kn * (1.0 + e_2k))
    else:
        profiles[:, nonzero] = (e_hi + e_lo) / (kn * (1.0 - e_2k))
    if not np.all(nonzero):
        profiles[:, ~nonzero] = t[:, None] if opp_dirichlet else (t**3 / 3.0)[:, None]
    wall_slope = _unit_wall_slopes(n, side) @ profiles
    return profiles / wall_slope[None, :]


@lru_cache(maxsize=24)
def _quarter_wave_basis(n: int) -> np.ndarray:
    j = np.arange(1, n + 1, dtype=np.float64)[:, None] / n
    m = (np.arange(n, dtype=np.float64) + 0.5)[None, :]
    return np.sqrt(2.0 / n) * np.sin(np.pi * j * m)


def _harmonic_neumann_lift(delta: np.ndarray, n: int, side: int, d_lo: bool, d_hi: bool, opp_dirichlet: bool) -> np.ndarray:
    profiles = _harmonic_neumann_profiles(n, side, d_lo, d_hi, opp_dirichlet)
    out = np.zeros((n + 1, n + 1), dtype=np.float64)
    if d_lo and d_hi:
        coeffs = dst(delta[1:-1], type=1, norm="ortho")
        out[:, 1:-1] = idst(profiles * coeffs[None, :], type=1, axis=1, norm="ortho")
    elif not d_lo and not d_hi:
        coeffs = dct(delta, type=1)
        out[:] = idct(profiles * coeffs[None, :], type=1, axis=1)
    else:
        values = delta[1:] if d_lo else delta[-2::-1]
        basis = _quarter_wave_basis(n)
        weights = np.ones(n, dtype=np.float64)
        weights[-1] = 0.5
        coeffs = (values * weights) @ basis
        reconstructed = (profiles * coeffs[None, :]) @ basis.T
        if d_lo:
            out[:, 1:] = reconstructed
        else:
            out[:, :-1] = reconstructed[:, ::-1]
    return out


def _impose_neumann_flux(nodes: np.ndarray, scene, dirichlet_trace: bool) -> None:
    my, mx, ly, lx = nodes.shape
    for wall in range(4):
        if scene.dirichlet_mask & (1 << wall):
            continue
        side = wall & 1
        if wall < BOTTOM:
            normal, tangent = scene.x, scene.y
            patches = nodes[:, -side].swapaxes(-1, -2)
            material = scene.a[:, -side]
            ix, iy = (mx - 1 if side else 0), np.arange(my)[:, None]
            nn, nt = lx - 1, ly - 1
            ends = (BOTTOM, TOP)
        else:
            normal, tangent = scene.y, scene.x
            patches = nodes[-side]
            material = scene.a[-side]
            ix, iy = np.arange(mx)[:, None], (my - 1 if side else 0)
            nn, nt = ly - 1, lx - 1
            ends = (LEFT, RIGHT)

        width = np.diff(normal)[-side]
        coords = np.linspace(tangent[:-1], tangent[1:], nt + 1, axis=-1)
        slope = np.einsum("bnt,n->bt", patches, _unit_wall_slopes(nn, side)) / width
        delta = scene.wall_value(wall, coords, ix, iy) / material[:, None] - slope
        common = (material[:-1] * delta[:-1, -1] + material[1:] * delta[1:, 0]) / (material[:-1] + material[1:])
        low, high = delta[:, 0].copy(), delta[:, -1].copy()
        low[1:] = high[:-1] = common
        if dirichlet_trace and scene.dirichlet_mask & (1 << ends[0]):
            low[0] = 0.0
        if dirichlet_trace and scene.dirichlet_mask & (1 << ends[1]):
            high[-1] = 0.0
        (blend_low, blend_high), _ = _blends(nt, nn)
        delta += (low - delta[:, 0])[:, None] * blend_low + (high - delta[:, -1])[:, None] * blend_high
        t = np.linspace(0.0, 1.0, nn + 1)
        ramp = width / 3.0 * (t if side else 1.0 - t) ** 3
        patches += ramp[None, :, None] * delta[:, None, :]


def lift_prediction(
    scene,
    field: np.ndarray,
    *,
    intervals: int | tuple[int, int] = 16,
    smooth_length: float = 0.025,
    dirichlet_trace: bool = False,
    neumann_flux: bool = False,
) -> BSpline2D:
    """Lift a cell-centered prediction into a piecewise C^0/block-C^2 cubic B-spline."""
    arr = np.asarray(field, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] != arr.shape[1] or not np.isfinite(arr).all():
        raise ValueError("expected a finite square cell-centered field")
    n = len(arr)
    if smooth_length < 0:
        raise ValueError("smooth length must be nonnegative")
    sx, sy = (intervals, intervals) if np.isscalar(intervals) else intervals
    my, mx = scene.a.shape
    ix, iy = (np.rint(n * axis).astype(int) for axis in (scene.x, scene.y))
    if not (np.allclose(ix, n * scene.x, atol=1e-10, rtol=0) and np.allclose(iy, n * scene.y, atol=1e-10, rtol=0)):
        raise ValueError("prediction cells must align with material blocks")
    if np.min(np.diff(ix)) < 3 or np.min(np.diff(iy)) < 3:
        raise ValueError("at least three cells per block axis are needed for a quadratic trend")
    if len(set(np.diff(ix))) == len(set(np.diff(iy))) == 1:
        block = arr.reshape(my, n // my, mx, n // mx).transpose(0, 2, 1, 3)
        nodes = _filter_block(block, sx, sy, n, smooth_length).reshape(my, mx, sy + 1, sx + 1)
    else:
        nodes = np.empty((my, mx, sy + 1, sx + 1))
        for j in range(my):
            for i in range(mx):
                block = arr[iy[j] : iy[j + 1], ix[i] : ix[i + 1]]
                nodes[j, i] = _filter_block(block, sx, sy, n, smooth_length)[0]
    _project_trace(nodes, scene.a)
    if dirichlet_trace:
        px, py = _blends(sx, sy)
        for wall in range(4):
            if not scene.dirichlet_mask & (1 << wall):
                continue
            index = wall & 1
            if wall < 2:
                coords = np.linspace(scene.y[:-1], scene.y[1:], sy + 1, axis=-1)
                dst_arr = nodes[:, -index, :, :]
                value = scene.wall_value(wall, coords, mx - 1 if index else 0, np.arange(my)[:, None])
                dst_arr += (value - dst_arr[:, :, -index])[..., None] * px[index]
            else:
                coords = np.linspace(scene.x[:-1], scene.x[1:], sx + 1, axis=-1)
                dst_arr = nodes[-index, :, :, :]
                value = scene.wall_value(wall, coords, np.arange(mx)[:, None], my - 1 if index else 0)
                dst_arr += (value - dst_arr[:, -index, :])[:, None, :] * py[index][:, None]
        _project_trace(nodes, scene.a)
    if neumann_flux and scene.dirichlet_mask != ALL_DIRICHLET:
        _impose_neumann_flux(nodes, scene, dirichlet_trace)
    return BSpline2D.from_nodes(scene.x, scene.y, nodes, continuous=True)


def lift_prediction_grid(
    scene,
    pred: np.ndarray,
    *,
    smooth_length: float = 0.025,
    dirichlet_trace: bool = True,
    neumann_flux: bool = True,
) -> BSplineGrid2D:
    """Sobolev-filter a 64x64 neural field and lift into a global C^2 BSplineGrid2D."""
    field = np.asarray(pred, dtype=np.float64)
    if not scene.is_uniform_grid or field.shape != scene.a.shape or not np.isfinite(field).all():
        raise ValueError("grid lifting needs one finite prediction per uniform-grid cell")
    if not np.isfinite(smooth_length) or smooth_length < 0:
        raise ValueError("smooth length must be finite and nonnegative")
    n = len(field)
    nodes = _filter_block(field[None], n, n, n, smooth_length)[0]
    axis = np.linspace(0.0, 1.0, n + 1)
    blend = _blends(n, n)[0]
    for wall in range(4):
        if not dirichlet_trace or not scene.dirichlet_mask & (1 << wall):
            continue
        side = wall & 1
        patch = nodes.T if wall < BOTTOM else nodes
        patch += blend[side][:, None] * (scene.wall_value(wall, axis) - patch[-side])
    for wall in range(4):
        if not neumann_flux or scene.dirichlet_mask & (1 << wall):
            continue
        side = wall & 1
        patch = nodes.T if wall < BOTTOM else nodes
        material = scene.a.T[-side] if wall < BOTTOM else scene.a[-side]
        lo, hi = np.maximum(np.arange(n + 1) - 1, 0), np.minimum(np.arange(n + 1), n - 1)
        tangent = (LEFT, RIGHT) if wall >= BOTTOM else (BOTTOM, TOP)
        fixed = (n - 1) if side else 0
        ids_lo, ids_hi = ((fixed, lo), (fixed, hi)) if wall < BOTTOM else ((lo, fixed), (hi, fixed))
        slope = scene.wall_value(wall, axis, *ids_lo) + scene.wall_value(wall, axis, *ids_hi)
        slope /= material[lo] + material[hi]
        delta = slope - _unit_wall_slopes(n, side) @ patch
        d_lo = bool(dirichlet_trace and (scene.dirichlet_mask & (1 << tangent[0])))
        d_hi = bool(dirichlet_trace and (scene.dirichlet_mask & (1 << tangent[1])))
        opp_d = bool(dirichlet_trace and (scene.dirichlet_mask & (1 << (wall ^ 1))))
        if d_lo:
            delta[0] = 0.0
        if d_hi:
            delta[-1] = 0.0
        patch += _harmonic_neumann_lift(delta, n, side, d_lo, d_hi, opp_d)
    return BSplineGrid2D.from_nodes(nodes)


__all__ = [
    "BSpline2D",
    "BSplineGrid2D",
    "lift_prediction",
    "lift_prediction_grid",
]
