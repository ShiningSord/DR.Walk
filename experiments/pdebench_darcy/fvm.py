"""Independent cell-centered harmonic-face finite volume (FVM) reference and Geometric MG-PCG."""

from __future__ import annotations

from dataclasses import dataclass
from threading import local

import numpy as np
from scipy import sparse
from scipy.linalg import cho_factor, cho_solve
from scipy.sparse.linalg import LinearOperator, cg, splu, spsolve

from .backend import StencilView, _library
from .problems import BOTTOM, LEFT, RIGHT, TOP


@dataclass
class Stencil:
    east: np.ndarray
    west: np.ndarray
    north: np.ndarray
    south: np.ndarray
    diag: np.ndarray

    @property
    def n(self) -> int:
        return len(self.diag)

    def apply(self, u: np.ndarray) -> np.ndarray:
        result = self.diag * u
        result[:, :-1] -= self.east[:, :-1] * u[:, 1:]
        result[:, 1:] -= self.west[:, 1:] * u[:, :-1]
        result[:-1, :] -= self.north[:-1, :] * u[1:, :]
        result[1:, :] -= self.south[1:, :] * u[:-1, :]
        return result

    def apply_flux(self, u: np.ndarray) -> np.ndarray:
        """Evaluate conservative row sum with cancellation before weighting."""
        wall = self.diag - (self.east + self.west + self.north + self.south)
        result = wall * u
        east = self.east[:, :-1] * (u[:, :-1] - u[:, 1:])
        north = self.north[:-1, :] * (u[:-1, :] - u[1:, :])
        result[:, :-1] += east
        result[:, 1:] -= east
        result[:-1, :] += north
        result[1:, :] -= north
        return result

    def matrix(self) -> sparse.csr_matrix:
        n = self.n
        return sparse.diags(
            (-self.south.ravel()[n:], -self.west.ravel()[1:], self.diag.ravel(), -self.east.ravel()[:-1], -self.north.ravel()[:-n]),
            (-n, -1, 0, 1, n),
            format="csr",
        )

    def native_view(self, inverse: np.ndarray) -> StencilView:
        arrays = self.east, self.west, self.north, self.south, self.diag, inverse
        return StencilView(*(a.ctypes.data for a in arrays), self.n)


def cell_centers(n: int) -> tuple[np.ndarray, np.ndarray]:
    t = (np.arange(n, dtype=np.float64) + 0.5) / n
    return np.meshgrid(t, t, indexing="xy")


def coefficients(scene, n: int) -> np.ndarray:
    if scene.is_uniform_grid:
        g = len(scene.a)
        if n >= g and n % g == 0:
            return scene.a.repeat(n // g, axis=0).repeat(n // g, axis=1) if n != g else scene.a
        if g % n == 0:
            k = g // n
            return 1.0 / (1.0 / scene.a).reshape(n, k, n, k).mean(axis=(1, 3))
        raise ValueError(f"FVM resolution {n} must align with the uniform material grid")
    for axis in (scene.x, scene.y):
        if not np.allclose(n * axis, np.rint(n * axis), rtol=0.0, atol=1e-10):
            raise ValueError(f"FVM resolution {n} does not align with the material faces")
    x, y = cell_centers(n)
    return scene.a[scene.indices(x, y)[::-1]]


def make_stencil(scene, n: int) -> tuple[Stencil, np.ndarray]:
    a = coefficients(scene, n)
    e, w, no, so = (np.zeros_like(a) for _ in range(4))
    left, right = a[:, :-1], a[:, 1:]
    down, up = a[:-1, :], a[1:, :]
    horizontal = 2.0 * left * right / (left + right)
    vertical = 2.0 * down * up / (down + up)
    e[:, :-1], w[:, 1:] = horizontal, horizontal
    no[:-1, :], so[1:, :] = vertical, vertical
    diag = e + w + no + so
    for wall, region in enumerate((np.s_[:, 0], np.s_[:, -1], np.s_[0, :], np.s_[-1, :])):
        if scene.dirichlet_mask & (1 << wall):
            diag[region] += 2.0 * a[region]
    return Stencil(e, w, no, so, diag), a


def assemble(scene, n: int, *, source: np.ndarray | None = None, matrix: bool = True):
    """Integrate source and boundary data with harmonic-face transmissibilities."""
    stencil, a = make_stencil(scene, n)
    h = 1.0 / n
    shift = h / (2.0 * np.sqrt(3.0))
    if source is not None:
        rhs = np.asarray(source, dtype=np.float64).copy() * h * h
        if rhs.shape != (n, n):
            raise ValueError("source averages must form an n x n cell array")
    elif scene.is_uniform_grid:
        f, amp1, wx1, wy1, amp2, wx2, wy2 = scene.source_modes
        axis = (np.arange(n, dtype=float) + 0.5) * h
        rhs = np.full((n, n), f)
        for amp, wx, wy in ((amp1, wx1, wy1), (amp2, wx2, wy2)):
            if amp:
                sx = np.sin(wx * axis) * np.sinc(wx * h / (2.0 * np.pi))
                sy = np.sin(wy * axis) * np.sinc(wy * h / (2.0 * np.pi))
                rhs += amp * sy[:, None] * sx
        rhs *= scene.beta * h * h
    elif np.any(scene.forcing[..., 1:]):
        x, y = cell_centers(n)
        ix, iy = scene.indices(x, y)
        rhs = sum(scene.source(x + dx, y + dy, ix, iy) for dx in (-shift, shift) for dy in (-shift, shift)) * (h * h / 4.0)
    else:
        x, y = cell_centers(n)
        ix, iy = scene.indices(x, y)
        rhs = scene.beta * h * h * scene.forcing[iy, ix, 0]
    axis = (np.arange(n, dtype=float) + 0.5) * h
    for wall, region in enumerate((np.s_[:, 0], np.s_[:, -1], np.s_[0, :], np.s_[-1, :])):
        if not np.any(scene.boundary[region][..., wall, :]):
            continue
        value = 0.5 * (scene.wall_value(wall, axis - shift) + scene.wall_value(wall, axis + shift))
        rhs[region] += value * (2.0 * a[region] if scene.dirichlet_mask & (1 << wall) else h)
    return (stencil.matrix() if matrix else None), rhs, stencil


def norm(x) -> float:
    a = np.asarray(x, dtype=np.float64).ravel()
    return float(np.sqrt(np.einsum("i,i->", a, a)))


def relative_residual(matrix, result: np.ndarray, rhs: np.ndarray) -> float:
    b = rhs.ravel()
    return float(norm(matrix @ result.ravel() - b) / max(norm(b), np.finfo(float).tiny))


def solve_direct(matrix, rhs: np.ndarray, stencil: Stencil | None = None) -> tuple[np.ndarray, float]:
    result = spsolve(matrix, rhs.ravel()).reshape(rhs.shape)
    best = relative_residual(matrix, result, rhs)
    if best >= 9e-12:
        lu = splu(matrix.tocsc())
        candidate = result.ravel().copy()
        for _ in range(3):
            product = matrix @ candidate if stencil is None else stencil.apply_flux(candidate.reshape(rhs.shape)).ravel()
            candidate += lu.solve(rhs.ravel() - product)
            residual = relative_residual(matrix, candidate, rhs)
            if residual < best:
                result, best = candidate.copy().reshape(rhs.shape), residual
    return result, best


class GeometricMG:
    """Symmetric geometric V-cycle preconditioner for PCG with rediscretized coarse faces."""

    def __init__(self, scene, fine: Stencil, *, coarse_n: int = 8, sweeps: int = 2) -> None:
        self.sweeps = sweeps
        self.stencils = [fine]
        self.transfers = []
        n = fine.n
        while n % 2 == 0 and n // 2 >= coarse_n:
            m = n // 2
            if not scene.is_uniform_grid and any(
                not np.allclose(m * axis, np.rint(m * axis), rtol=0.0, atol=1e-10) for axis in (scene.x, scene.y)
            ):
                break
            self.transfers.append([self._axis_transfer(m, scene.dirichlet_mask, walls) for walls in ((BOTTOM, TOP), (LEFT, RIGHT))])
            self.stencils.append(make_stencil(scene, m)[0])
            n = m
        coarsest = self.stencils[-1].matrix()
        self.native = scene.is_uniform_grid and self.stencils[-1].n <= 8
        self.mask = scene.dirichlet_mask
        if self.stencils[-1].n <= 32:
            factor = cho_factor(coarsest.toarray())
            self.coarse_solve = lambda b: cho_solve(factor, b)
        else:
            self.coarse_solve = splu(coarsest.tocsc()).solve
        self.inverse_diag = [0.7 / s.diag for s in self.stencils[:-1]]
        if self.native:
            self.native_inverses = [1.0 / s.diag for s in self.stencils]
            self.views = (StencilView * len(self.stencils))(*(s.native_view(i) for s, i in zip(self.stencils, self.native_inverses)))
            self.coarse_inverse = np.ascontiguousarray(self.coarse_solve(np.eye(coarsest.shape[0])))
            self.work_size = sum((s.n + 2) ** 2 + s.n * s.n * 7 // 4 for s in self.stencils)

    @staticmethod
    def _axis_transfer(m: int, mask: int, walls: tuple[int, int]):
        t = (np.arange(2 * m) + 0.5) / 2.0 - 0.5
        lo = np.floor(t).astype(int)
        frac = t - lo
        index = np.stack((lo, lo + 1))
        weight = np.stack((1.0 - frac, frac))
        if mask & (1 << walls[0]):
            weight[index < 0] *= -1
        if mask & (1 << walls[1]):
            weight[index >= m] *= -1
        return np.clip(index, 0, m - 1), weight

    @staticmethod
    def _interpolate(values: np.ndarray, transfer) -> np.ndarray:
        (yi, yw), (xi, xw) = transfer
        columns = values[:, xi[0]] * xw[0] + values[:, xi[1]] * xw[1]
        return columns[yi[0], :] * yw[0, :, None] + columns[yi[1], :] * yw[1, :, None]

    @staticmethod
    def _restrict(values: np.ndarray, transfer) -> np.ndarray:
        (yi, yw), (xi, xw) = transfer
        m = values.shape[0] // 2
        rows = np.zeros((m, 2 * m))
        np.add.at(rows, yi[0], yw[0, :, None] * values)
        np.add.at(rows, yi[1], yw[1, :, None] * values)
        coarse = np.zeros((m, m))
        np.add.at(coarse.T, xi[0], xw[0, :, None] * rows.T)
        np.add.at(coarse.T, xi[1], xw[1, :, None] * rows.T)
        return coarse

    def _cycle(self, b: np.ndarray, level: int) -> np.ndarray:
        if level == len(self.transfers):
            return self.coarse_solve(b.ravel()).reshape(b.shape)
        s, inverse = self.stencils[level], self.inverse_diag[level]
        u = inverse * b
        for _ in range(self.sweeps - 1):
            u += inverse * (b - s.apply(u))
        coarse = self._restrict(b - s.apply(u), self.transfers[level])
        u += self._interpolate(self._cycle(coarse, level + 1), self.transfers[level])
        for _ in range(self.sweeps):
            u += inverse * (b - s.apply(u))
        return u

    def operator(self) -> LinearOperator:
        n = self.stencils[0].n
        workspace = local()

        def native_cycle(b: np.ndarray) -> np.ndarray:
            b_arr = np.ascontiguousarray(b, dtype=np.float64)
            output = np.empty(n * n)
            if not hasattr(workspace, "array"):
                workspace.array = np.empty(self.work_size)
            work = workspace.array
            _library().darcy_mg_apply(
                self.views,
                len(self.stencils),
                self.mask,
                self.sweeps,
                self.coarse_inverse.ctypes.data,
                b_arr.ctypes.data,
                work.ctypes.data,
                output.ctypes.data,
            )
            return output

        apply = native_cycle if self.native else (lambda b: self._cycle(b.reshape(n, n), 0).ravel())
        return LinearOperator((n * n, n * n), matvec=apply, dtype=np.float64)


def solve_pcg(
    matrix,
    rhs: np.ndarray,
    preconditioner,
    *,
    rtol: float = 3e-13,
    maxiter: int = 1500,
    callback=None,
    stencil: Stencil | None = None,
    residual_limit: float = 1e-11,
) -> tuple[np.ndarray, float, int]:
    result, status = cg(matrix, rhs.ravel(), M=preconditioner, rtol=rtol, atol=0.0, maxiter=maxiter, callback=callback)
    result = result.reshape(rhs.shape)
    if stencil is None:
        return result, relative_residual(matrix, result, rhs), int(status)
    bnorm = max(norm(rhs), np.finfo(float).tiny)
    residual = rhs - stencil.apply_flux(result)
    best = norm(residual) / bnorm
    for _ in range(3):
        if best < residual_limit:
            break
        update, _ = cg(matrix, residual.ravel(), M=preconditioner, rtol=0.12, atol=0.0, maxiter=100)
        candidate = result + update.reshape(rhs.shape)
        defect = rhs - stencil.apply_flux(candidate)
        error = norm(defect) / bnorm
        if error >= best:
            break
        result, residual, best = candidate, defect, error
    if best >= residual_limit:
        tolerance = min(0.05, 0.25 * residual_limit / best)
        tail, _ = cg(matrix, residual.ravel(), M=preconditioner, rtol=tolerance, atol=0.0, maxiter=150)
        tail = tail.reshape(rhs.shape)
        defect = norm(residual - stencil.apply_flux(tail)) / bnorm
        if defect < best:
            result, best = result + tail, defect
    return result, float(best), int(status)


@dataclass
class BlockReadout:
    """One-sided bicubic/bilinear interpolation using only cells owned by the probe's block."""

    indices: np.ndarray
    weights: np.ndarray

    @classmethod
    def prepare(cls, scene, n: int, points, *, order: int = 3, cell_block=None) -> BlockReadout:
        xy = np.asarray(points, dtype=np.float64)
        if xy.ndim != 2 or xy.shape[1] != 2 or not np.isfinite(xy).all() or np.any((xy < 0) | (xy > 1)):
            raise ValueError("readout positions must lie in the closed unit square")
        if order not in (1, 3):
            raise ValueError("readout uses bilinear or bicubic interpolation")
        ix, iy = scene.indices(*xy.T) if cell_block is None else cell_block

        def axis(values, boundaries, index):
            lo = np.rint(n * boundaries[index]).astype(int)
            hi = np.rint(n * boundaries[index + 1]).astype(int)
            degree = order
            if scene.is_uniform_grid and np.any(hi - lo < degree + 1):
                degree = 1
                if np.any(hi - lo < 2):
                    lo, hi = np.zeros_like(lo), np.full_like(hi, n)
            if np.any(hi - lo < degree + 1):
                raise ValueError("too few cells per block for requested interpolation")
            t = n * values - 0.5
            base = np.clip(np.floor(t).astype(int) - (degree - 1) // 2, lo, hi - degree - 1)
            cells = base[:, None] + np.arange(degree + 1)
            nodes = np.arange(degree + 1)
            delta = (t - base)[:, None, None] - nodes[None, None, :]
            den = nodes[:, None] - nodes[None, :]
            diag = np.eye(degree + 1, dtype=bool)
            return cells, np.where(diag, 1.0, delta / np.where(diag, 1.0, den)).prod(axis=-1)

        xs, xw = axis(xy[:, 0], scene.x, ix)
        ys, yw = axis(xy[:, 1], scene.y, iy)
        return cls((ys[:, :, None] * n + xs[:, None, :]).reshape(len(xy), -1), (yw[:, :, None] * xw[:, None, :]).reshape(len(xy), -1))

    def __call__(self, field: np.ndarray) -> np.ndarray:
        return np.einsum("ij,ij->i", np.asarray(field, dtype=np.float64).ravel()[self.indices], self.weights)


__all__ = [
    "BlockReadout",
    "GeometricMG",
    "Stencil",
    "assemble",
    "cell_centers",
    "coefficients",
    "make_stencil",
    "norm",
    "relative_residual",
    "solve_direct",
    "solve_pcg",
]
