"""Scalar-adjoint Mode B and shared-engine Vanilla DiffWoS estimators."""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import numpy as np

from .backend import (
    LBVH,
    WalkProblem,
    WalkStats,
    _MAX_VOXEL_RES,
    _cpu,
    _face_grid,
    _integer,
    _voxel_ids,
    _voxel_values,
    box_primal_walks,
    diffwos_vol_splat,
    diffwos_walk_splat,
    lbvh_query,
    philox_test,
    spline3d_eval,
    surface_normal_deriv_walks,
    vol_primal_walks,
)


@dataclass(frozen=True)
class ModeBResult:
    grad_vertices: np.ndarray
    loss_est: float
    e_box: np.ndarray
    dn_u: np.ndarray
    dn_lam: np.ndarray
    beta_box: np.ndarray
    beta_u: np.ndarray
    beta_lam: np.ndarray
    gated_frac_u: float
    gated_frac_lam: float
    timing_s: float


@dataclass(frozen=True)
class DiffWoSResult:
    grad_vertices: np.ndarray
    loss_est: float
    timing_s: float


@dataclass(frozen=True)
class SurfaceQuadrature:
    points: np.ndarray
    normals: np.ndarray
    triangle_ids: np.ndarray
    barycentric: np.ndarray
    weights: np.ndarray
    ell_eff: np.ndarray
    plus: np.ndarray


def _geometry(vertices, faces):
    vertices = np.array(vertices, dtype=np.float64, copy=True)
    faces = np.array(faces, copy=True)
    mesh = LBVH.build(vertices, faces)
    if np.any(np.abs(vertices.astype(np.float32)) >= np.float32(0.44)):
        raise ValueError("The mesh must lie strictly inside [-0.44, 0.44]^3")
    edges = np.concatenate((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]))
    keys = np.sort(edges, axis=1)
    order = np.lexsort(keys.T)
    ordered = edges[order]
    if (
        len(edges) % 2 or not np.array_equal(ordered[::2], ordered[1::2, ::-1])
        or np.any(np.all(keys[order][1:-1:2] == keys[order][2::2], axis=1))
    ):
        raise ValueError("The mesh must be watertight and consistently oriented")
    a, b, c = vertices[faces].transpose(1, 0, 2)
    if np.einsum("ij,ij->", a, np.cross(b, c)) <= 0:
        raise ValueError("The mesh must have outward winding")
    vertices.flags.writeable = faces.flags.writeable = False
    return vertices, faces, mesh


def surface_quadrature(vertices, faces, mesh, ell, *, order=2, backend="metal"):
    """Area-weighted triangle quadrature with ray-clamped outward offsets."""
    if order == 1:
        rule = np.full((1, 3), 1 / 3)
        probabilities = np.ones(1)
    elif order == 2:
        rule = np.full((3, 3), 1 / 6) + np.eye(3) / 2
        probabilities = np.full(3, 1 / 3)
    else:
        order = _integer(order, "quadrature order", 3, 12)
        t, wt = np.polynomial.legendre.leggauss(order)
        s, ws = np.polynomial.legendre.leggauss(max(2, (order + 1) // 2))
        t, s = (1 + t) / 2, (1 + s) / 2
        r = np.repeat(t**2, len(s))[:, None]
        s = np.tile(s, len(t))[:, None]
        segment = (1 - s) * np.eye(3)[0] + s * np.eye(3)[1]
        wedge = (1 - r) * segment + r / 3
        rule = np.concatenate([np.roll(wedge, i, axis=1) for i in range(3)])
        weight = (t * (1 - t * t) * wt)[:, None] * ws[None, :] / 3
        probabilities = np.tile(weight.ravel(), 3)
    triangles = vertices[faces]
    cross = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    double_area = np.linalg.norm(cross, axis=1)
    points = np.einsum("qk,tkd->tqd", rule, triangles).reshape(-1, 3)
    normals = np.repeat(cross / double_area[:, None], len(rule), axis=0)
    ids = np.repeat(np.arange(len(faces), dtype=np.int32), len(rule))
    weights = (double_area[:, None] * (probabilities / 2)).ravel()
    hit = lbvh_query(mesh, points, mode="offset", directions=normals, ell=ell, triangle_ids=ids, backend=backend)
    return SurfaceQuadrature(
        points, normals, ids, np.tile(rule, (len(faces), 1)), weights,
        hit["distance"], hit["point"],
    )


def _stream_seeds(seed):
    children = np.random.SeedSequence(seed).spawn(3)
    return tuple(int(child.generate_state(1, dtype=np.uint64)[0]) for child in children)


def _slope(stats):
    var_c = stats.var_c
    return np.divide(stats.cov_yc, var_c, out=np.zeros_like(var_c), where=var_c > 0).clip(0, 1)


def _pilot_beta(first, second, cost_ratio):
    pooled = WalkStats(first.n + second.n, first.sums + second.sums)
    beta = _slope(pooled)
    threshold = 1 - 1 / cost_ratio
    eligible = pooled.cov_yc**2 > threshold * pooled.var_y * pooled.var_c
    for train, holdout in ((first, second), (second, first)):
        slope = _slope(train)
        gain = 2 * slope * holdout.cov_yc - slope**2 * holdout.var_c
        eligible &= gain > threshold * holdout.var_y
    beta[~eligible] = 0
    return beta


def _unbiased_loss(mean, sample_variance, n, reference):
    """Mean of the order-two U-statistic for half the squared cell residual."""
    return float(0.5 * np.mean((mean - reference)**2 - sample_variance / n))


class ModeBEstimator:
    """Estimate the cell objective and scalar-adjoint vertex gradient."""

    def __init__(self, vertices, faces, u_ref_faces, *, k=1.0, sigma=10.0, h=6.0,
                 u_tilde=None, lam_tilde=None, N_box=256, N_pilot_u=128, N_eval_u=256,
                 N_pilot_lam=128, N_eval_lam=256, N_pilot_box=None, ell=0.002,
                 epsilon=2e-6, flat_radius=0.032, max_steps=4096, quadrature_order=2,
                 spline_cost_ratio=(1.7, 1.9, 1.8), u_field=0, lam_field=0,
                 seed=0, backend="metal"):
        self.vertices, self.faces, self.mesh = _geometry(vertices, faces)
        self.u_ref_faces = _face_grid(u_ref_faces).copy()
        self.problem = WalkProblem(
            k=k, sigma=sigma, h=h, resolution=self.u_ref_faces.shape[1], ell=ell,
            epsilon=epsilon, flat_radius=flat_radius, max_steps=max_steps,
        )
        self.problem._native()
        _cpu(backend)
        self.backend, self.seed = backend, seed
        self.u_tilde, self.lam_tilde = u_tilde, lam_tilde
        self.u_field, self.lam_field = u_field, lam_field
        self.N_box = _integer(N_box, "N_box", 2)
        self.N_pilot_box = (min(256, self.N_box // 4) if self.N_box >= 8 else 0) if N_pilot_box is None else (
            _integer(N_pilot_box, "N_pilot_box", 0, self.N_box - 2)
        )
        self.N_pilot_u = _integer(N_pilot_u, "N_pilot_u", 0)
        self.N_eval_u = _integer(N_eval_u, "N_eval_u", 1)
        self.N_pilot_lam = _integer(N_pilot_lam, "N_pilot_lam", 0)
        self.N_eval_lam = _integer(N_eval_lam, "N_eval_lam", 1)
        self.cost_ratios = np.asarray(spline_cost_ratio, dtype=float)
        if self.cost_ratios.shape != (3,) or not np.isfinite(self.cost_ratios).all() or np.any(self.cost_ratios < 1):
            raise ValueError("Supply three finite lifted/base spline cost ratios of at least one")
        self.quadrature = surface_quadrature(
            self.vertices, self.faces, self.mesh, ell,
            order=quadrature_order, backend=backend,
        )

    def _box(self, seed):
        cells = self.u_ref_faces.size
        beta = np.zeros(cells)
        pilot = self.N_pilot_box if self.u_tilde is not None and self.N_pilot_box >= 4 else 0
        common = dict(seed=seed, stream=1, backend=self.backend, field=self.u_field)
        if pilot:
            half = pilot // 2
            first = box_primal_walks(self.problem, self.mesh, half, spline=self.u_tilde, **common)
            second = box_primal_walks(self.problem, self.mesh, pilot - half, walk_offset=half, spline=self.u_tilde, **common)
            beta = _pilot_beta(first, second, self.cost_ratios[0])

        n = self.N_box - pilot
        if np.all(beta == 0):
            return box_primal_walks(self.problem, self.mesh, n, walk_offset=pilot, **common), beta
        if np.all(beta > 0):
            return box_primal_walks(self.problem, self.mesh, n, walk_offset=pilot, spline=self.u_tilde, **common), beta

        sums = np.empty((cells, 7))
        for active, lift in ((beta == 0, None), (beta > 0, self.u_tilde)):
            indices = np.flatnonzero(active)
            sums[indices] = box_primal_walks(
                self.problem, self.mesh, n, walk_offset=pilot, cell_indices=indices, spline=lift, **common,
            ).sums
        return WalkStats(n, sums), beta

    def _normal_channel(self, seed, e_box, adjoint):
        q = self.quadrature
        if adjoint:
            spline, field, ratio = self.lam_tilde, self.lam_field, self.cost_ratios[2]
            n_pilot, n_eval = self.N_pilot_lam, self.N_eval_lam
            mode, stream, trace = "adjoint", 2, 0
        else:
            spline, field, ratio = self.u_tilde, self.u_field, self.cost_ratios[1]
            n_pilot, n_eval = self.N_pilot_u, self.N_eval_u
            mode, stream, trace = "primal", 3, 1
        n_pilot = n_pilot if spline is not None and n_pilot >= 4 else 0
        ids = np.arange(len(q.points), dtype=np.uint32)
        beta = np.zeros(len(q.points))
        common = dict(
            mode=mode, e_box_grid=e_box if adjoint else None, field=field, seed=seed,
            stream=stream, backend=self.backend,
        )
        if n_pilot:
            half = n_pilot // 2
            first = surface_normal_deriv_walks(
                self.problem, self.mesh, q.points, q.normals, q.ell_eff,
                half, spline=spline, query_ids=ids, **common,
            )
            second = surface_normal_deriv_walks(
                self.problem, self.mesh, q.points, q.normals, q.ell_eff,
                n_pilot - half, spline=spline, query_ids=ids, walk_offset=half, **common,
            )
            beta = _pilot_beta(first, second, ratio)

        derivatives = np.empty(len(q.points))
        for active, lift in ((beta == 0, None), (beta > 0, spline)):
            if not active.any():
                continue
            ell = q.ell_eff[active].astype(np.float64)
            points, normals, coefficient = q.points[active], q.normals[active], beta[active]
            stats = surface_normal_deriv_walks(
                self.problem, self.mesh, points, normals, ell, n_eval, spline=lift,
                query_ids=ids[active], walk_offset=n_pilot, **common,
            )
            dn = (stats.mean(coefficient) - trace) / ell
            if lift is not None:
                both = spline3d_eval(lift, np.vstack((points, q.plus[active])), backend=self.backend)[:, field]
                surface, plus = np.split(both.astype(np.float64), 2)
                dn += coefficient * (np.einsum("ij,ij->i", surface[:, 1:4], normals) - (plus[:, 0] - surface[:, 0]) / ell)
            derivatives[active] = dn
        return derivatives, beta

    def estimate(self, *, seed=None):
        start = perf_counter()
        seed_box, seed_lam, seed_u = _stream_seeds(self.seed if seed is None else seed)
        stats, beta_box = self._box(seed_box)
        reference = self.u_ref_faces.reshape(-1).astype(np.float64)
        mean = stats.mean(beta_box)
        loss = _unbiased_loss(mean, stats.variance(beta_box), stats.n, reference)
        e_box = ((mean - reference) / 6).reshape(self.u_ref_faces.shape)
        dn_lam, beta_lam = self._normal_channel(seed_lam, e_box, adjoint=True)
        dn_u, beta_u = self._normal_channel(seed_u, e_box, adjoint=False)
        q = self.quadrature
        density = -self.problem.k * dn_u * dn_lam * q.weights
        contribution = (density[:, None, None] * q.barycentric[:, :, None]) * q.normals[:, None, :]
        gradient = np.zeros_like(self.vertices)
        np.add.at(gradient, self.faces[q.triangle_ids].ravel(), contribution.reshape(-1, 3))
        return ModeBResult(
            gradient, loss, e_box, dn_u, dn_lam, beta_box.reshape(e_box.shape), beta_u, beta_lam,
            float(np.mean(beta_u == 0)), float(np.mean(beta_lam == 0)), perf_counter() - start,
        )


class DiffWoSEstimator:
    """Vanilla walk-splatting with one independent nested primal walk per hit."""

    def __init__(self, vertices, faces, u_ref_faces, *, k=1.0, sigma=10.0, h=6.0, N_wos=256,
                 ell=0.002, epsilon=2e-6, flat_radius=0.032, max_steps=4096, seed=0, backend="metal"):
        _, _, self.mesh = _geometry(vertices, faces)
        self.u_ref_faces = _face_grid(u_ref_faces).copy()
        self.problem = WalkProblem(
            k=k, sigma=sigma, h=h, resolution=self.u_ref_faces.shape[1], ell=ell,
            epsilon=epsilon, flat_radius=flat_radius, max_steps=max_steps,
        )
        self.problem._native()
        _cpu(backend)
        self.N_wos, self.seed, self.backend = _integer(N_wos, "N_wos", 2), seed, backend

    def estimate(self, *, seed=None):
        start = perf_counter()
        key = int(np.random.SeedSequence(self.seed if seed is None else seed).generate_state(1, dtype=np.uint64)[0])
        counts, gradient = diffwos_walk_splat(
            self.problem, self.mesh, self.u_ref_faces, self.N_wos,
            seed=key, backend=self.backend,
        )
        mean = counts / self.N_wos
        variance = mean * (1 - mean) * (self.N_wos / (self.N_wos - 1))
        loss = _unbiased_loss(mean, variance, self.N_wos, self.u_ref_faces)
        return DiffWoSResult(gradient, loss, perf_counter() - start)


@dataclass(frozen=True)
class VolumetricModeBResult(ModeBResult):
    e_box: np.ndarray | None
    f_vol_grid: np.ndarray | None
    beta_vol: np.ndarray
    gated_frac_vol: float
    gated_frac_box: float
    quadrature: SurfaceQuadrature
    timings: dict[str, float]


@dataclass(frozen=True)
class VolumetricDiffWoSResult(DiffWoSResult):
    timings: dict[str, float]


def _stratified_surface(vertices, faces, mesh, ell, count, seed, backend):
    triangles = vertices[faces]
    cross = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    double_area = np.linalg.norm(cross, axis=1)
    area_cdf = np.cumsum(double_area / 2)

    counters = np.zeros((count, 4), dtype=np.uint32)
    counters[:, 2] = np.arange(count, dtype=np.uint32)
    counters[:, 3] = 3 * 8 + 5
    words = philox_test(counters, (seed & (2**32 - 1), seed >> 32), backend="cpu")
    shift, u, v = ((words[:, :3].astype(np.float64) + 0.5) * 2**-32).T
    stratum_area = area_cdf[-1] / count
    ids = np.searchsorted(area_cdf, (np.arange(count) + shift) * stratum_area, side="right")
    r = np.sqrt(u)
    barycentric = np.stack((1 - r, r * (1 - v), r * v), axis=1)
    points = np.einsum("qk,qkd->qd", barycentric, triangles[ids])
    normals = cross[ids] / double_area[ids, None]
    hit = lbvh_query(mesh, points, mode="offset", directions=normals, ell=ell, triangle_ids=ids, backend=backend)
    return SurfaceQuadrature(
        points, normals, ids, barycentric, np.full(count, stratum_area),
        hit["distance"], hit["point"],
    )


def _gated_walks(run, ids, n_eval, n_pilot, spline, ratio):
    if spline is None or n_pilot < 4:
        return run(ids, n_eval, 0, None), np.zeros(len(ids))
    half = n_pilot // 2
    first = run(ids, half, 0, spline)
    second = run(ids, n_pilot - half, half, spline)
    beta = _pilot_beta(first, second, ratio)
    sums = np.empty((len(ids), 7))
    for active, lift in ((beta == 0, None), (beta > 0, spline)):
        if active.any():
            sums[active] = run(ids[active], n_eval, n_pilot, lift).sums
    return WalkStats(n_eval, sums), beta


def _cell_pilot(walks, pilot, spline, name):
    if pilot is None:
        pilot = min(256, walks // 4)
    pilot = _integer(pilot, name, 0, walks - 2)
    return pilot if spline is not None and pilot >= 4 else 0


def _cell_loss(mean, variance, n, reference, weights):
    return float(0.5 * np.dot(weights, (mean - reference)**2 - variance / n))


def _bernoulli_loss(counts, walks, reference, weights):
    mean = counts / walks
    variance = mean * (1 - mean) * (walks / (walks - 1))
    return _cell_loss(mean.ravel(), variance.ravel(), walks, reference.ravel(), weights)


def _gated_fraction(beta):
    return float(np.mean(beta == 0)) if beta.size else 0.0


class _VolumetricObjective:
    def __init__(self, vertices, faces, u_ref_vol, u_ref_faces, *, voxel_indices, voxel_mask, voxel_res,
                 w_vol, w_box, k, sigma, h, ell, epsilon, flat_radius, max_steps, seed, backend):
        self.vertices, self.faces, self.mesh = _geometry(vertices, faces)
        self.voxel_res = _integer(voxel_res, "voxel resolution", 1, _MAX_VOXEL_RES)
        self.voxel_indices, self.u_ref_vol, self.voxel_weights = self._volume_observations(
            u_ref_vol, voxel_indices, w_vol, voxel_mask,
        )
        self.w_box = float(u_ref_faces is not None) if w_box is None else float(w_box)
        if not np.isfinite(self.w_box) or self.w_box < 0 or (self.w_box and u_ref_faces is None):
            raise ValueError("A positive finite box weight requires face reference data")
        self.u_ref_faces = None if u_ref_faces is None else _face_grid(u_ref_faces).copy()
        resolution = 24 if self.u_ref_faces is None else self.u_ref_faces.shape[1]
        self.problem = WalkProblem(
            k=k, sigma=sigma, h=h, resolution=resolution, ell=ell,
            epsilon=epsilon, flat_radius=flat_radius, max_steps=max_steps,
        )
        self.problem._native()
        _cpu(backend)
        self.seed, self.backend = seed, backend

    def _volume_observations(self, reference, indices, weight, mask):
        weight = np.asarray(float(reference is not None) if weight is None else weight, dtype=np.float64)
        if not np.isfinite(weight).all() or np.any(weight < 0):
            raise ValueError("Volume weights must be finite and nonnegative")
        if not np.any(weight):
            return np.empty(0, dtype=np.uint32), np.empty(0), np.empty(0)
        if reference is None or (weight.ndim and mask is not None):
            raise ValueError("Supply volume reference data and use a voxel mask with a scalar volume weight")

        res = self.voxel_res
        ids = np.arange(res**3, dtype=np.uint32) if indices is None else _voxel_ids(indices, res)
        if weight.ndim:
            weights = _voxel_values(weight, ids, res, "w_vol", dtype=np.float64)
        elif mask is None:
            weights = np.full(len(ids), float(weight) / len(ids))
        else:
            density = _voxel_values(mask, ids, res, "voxel_mask", dtype=np.float64)
            if np.any(density < 0) or density.max() == 0:
                raise ValueError("The voxel mask must be nonnegative with at least one positive entry")
            density = density / density.max()
            weights = float(weight) * (density / density.sum())

        active = weights > 0
        values = np.asarray(reference)
        if values.shape == ids.shape:
            values = values[active]
        ids = ids[active]
        reference = _voxel_values(values, ids, res, "u_ref_vol").copy()
        return ids, reference, weights[active]


class VolumetricModeBEstimator(_VolumetricObjective):
    """Scalar adjoint for cell-average observations in voxels and on Robin faces."""

    def __init__(self, vertices, faces, u_ref_vol=None, u_ref_faces=None, *, voxel_indices=None,
                 voxel_mask=None, voxel_res=32, w_vol=None, w_box=None, k=1.0, sigma=10.0, h=6.0,
                 u_tilde=None, lam_tilde=None, N_vol=256, N_box=256, N_pilot_vol=None, N_pilot_box=None,
                 N_pilot_u=128, N_eval_u=256, N_pilot_lam=128, N_eval_lam=256, ell=0.002, epsilon=2e-6,
                 flat_radius=0.032, max_steps=4096, quadrature_order=1, Q_surface=None,
                 spline_cost_ratio=(1.7, 1.7, 1.9, 1.8), u_field=0, lam_field=0, seed=0, backend="metal"):
        super().__init__(
            vertices, faces, u_ref_vol, u_ref_faces, voxel_indices=voxel_indices, voxel_mask=voxel_mask,
            voxel_res=voxel_res, w_vol=w_vol, w_box=w_box, k=k, sigma=sigma, h=h, ell=ell,
            epsilon=epsilon, flat_radius=flat_radius, max_steps=max_steps, seed=seed, backend=backend,
        )
        self.u_tilde, self.lam_tilde = u_tilde, lam_tilde
        self.u_field, self.lam_field = u_field, lam_field
        self.N_vol, self.N_box = _integer(N_vol, "N_vol", 2), _integer(N_box, "N_box", 2)
        self.N_pilot_vol = _cell_pilot(self.N_vol, N_pilot_vol, u_tilde, "N_pilot_vol")
        self.N_pilot_box = _cell_pilot(self.N_box, N_pilot_box, u_tilde, "N_pilot_box")
        self.N_pilot_u = _integer(N_pilot_u, "N_pilot_u", 0)
        self.N_eval_u = _integer(N_eval_u, "N_eval_u", 1)
        self.N_pilot_lam = _integer(N_pilot_lam, "N_pilot_lam", 0)
        self.N_eval_lam = _integer(N_eval_lam, "N_eval_lam", 1)
        self.cost_ratios = np.asarray(spline_cost_ratio, dtype=float)
        if self.cost_ratios.shape != (4,) or not np.isfinite(self.cost_ratios).all() or np.any(self.cost_ratios < 1):
            raise ValueError("Supply four finite lifted/base spline cost ratios of at least one")
        self.Q_surface = None if Q_surface is None else _integer(Q_surface, "Q_surface", 1)
        self.quadrature = None if self.Q_surface else surface_quadrature(
            self.vertices, self.faces, self.mesh, ell, order=quadrature_order, backend=backend,
        )

    def _volume(self, seed):
        if not self.voxel_indices.size:
            return 0.0, None, np.empty(0)

        def run(ids, walks, offset, spline):
            return vol_primal_walks(
                self.problem, self.mesh, ids, walks, voxel_res=self.voxel_res, spline=spline,
                field=self.u_field, seed=seed, stream=5, walk_offset=offset, backend=self.backend,
            )

        stats, beta = _gated_walks(
            run, self.voxel_indices, self.N_vol - self.N_pilot_vol,
            self.N_pilot_vol, self.u_tilde, self.cost_ratios[0],
        )
        mean = stats.mean(beta)
        loss = _cell_loss(mean, stats.variance(beta), stats.n, self.u_ref_vol, self.voxel_weights)
        source = np.zeros((self.voxel_res,) * 3, dtype=np.float32)
        source.ravel()[self.voxel_indices] = self.voxel_res**3 * self.voxel_weights * (mean - self.u_ref_vol)
        return loss, source, beta

    def _box(self, seed):
        if not self.w_box:
            return 0.0, None, np.empty(0)

        def run(ids, walks, offset, spline):
            return box_primal_walks(
                self.problem, self.mesh, walks, cell_indices=ids, spline=spline,
                field=self.u_field, seed=seed, stream=1, walk_offset=offset, backend=self.backend,
            )

        ids = np.arange(self.u_ref_faces.size, dtype=np.uint32)
        stats, beta = _gated_walks(
            run, ids, self.N_box - self.N_pilot_box, self.N_pilot_box,
            self.u_tilde, self.cost_ratios[1],
        )
        mean = stats.mean(beta).reshape(self.u_ref_faces.shape)
        var = stats.variance(beta).reshape(mean.shape)
        loss = self.w_box * _unbiased_loss(mean, var, stats.n, self.u_ref_faces)
        return loss, (self.w_box / 6) * (mean - self.u_ref_faces), beta.reshape(mean.shape)

    def _normal(self, q, seed, f_vol_grid, e_box, *, adjoint):
        if adjoint:
            mode, stream, trace = "adjoint", 2, 0
            spline, field, ratio = self.lam_tilde, self.lam_field, self.cost_ratios[3]
            n_pilot, n_eval = self.N_pilot_lam, self.N_eval_lam
        else:
            mode, stream, trace = "primal", 3, 1
            spline, field, ratio = self.u_tilde, self.u_field, self.cost_ratios[2]
            n_pilot, n_eval = self.N_pilot_u, self.N_eval_u

        def run(ids, walks, offset, lift):
            return surface_normal_deriv_walks(
                self.problem, self.mesh, q.points[ids], q.normals[ids], q.ell_eff[ids], walks,
                mode=mode, f_vol_grid=f_vol_grid, e_box_grid=e_box, spline=lift, field=field, seed=seed,
                stream=stream, walk_offset=offset, query_ids=ids, backend=self.backend,
            )

        ids = np.arange(len(q.points), dtype=np.uint32)
        stats, beta = _gated_walks(run, ids, n_eval, n_pilot, spline, ratio)
        ell = q.ell_eff.astype(np.float64)
        dn = (stats.mean(beta) - trace) / ell
        active = beta > 0
        if active.any():
            points, normals = q.points[active].astype(np.float32), q.normals[active].astype(np.float32)
            plus = points + q.ell_eff[active, None] * normals
            values = spline3d_eval(spline, np.vstack((points, plus)), backend=self.backend)[:, field]
            surface, offset = np.split(values.astype(np.float64), 2)
            dn_lift = np.einsum("ij,ij->i", surface[:, 1:4], q.normals[active])
            dn[active] += beta[active] * (dn_lift - (offset[:, 0] - surface[:, 0]) / ell[active])
        return dn, beta

    def estimate(self, *, seed=None):
        start = perf_counter()
        seed_obs, seed_lam, seed_u = _stream_seeds(self.seed if seed is None else seed)
        q = self.quadrature
        if self.Q_surface:
            q = _stratified_surface(
                self.vertices, self.faces, self.mesh, self.problem.ell,
                self.Q_surface, seed_u, self.backend,
            )
        after_surface = perf_counter()
        loss_vol, f_vol, beta_vol = self._volume(seed_obs)
        after_vol = perf_counter()
        loss_box, e_box, beta_box = self._box(seed_obs)
        after_box = perf_counter()
        dn_lam = beta_lam = dn_u = beta_u = np.zeros(len(q.points))
        if f_vol is not None or e_box is not None:
            dn_lam, beta_lam = self._normal(q, seed_lam, f_vol, e_box, adjoint=True)
        after_lam = perf_counter()
        if f_vol is not None or e_box is not None:
            dn_u, beta_u = self._normal(q, seed_u, None, None, adjoint=False)
        after_u = perf_counter()
        density = -self.problem.k * dn_u * dn_lam * q.weights
        contribution = (density[:, None, None] * q.barycentric[:, :, None]) * q.normals[:, None, :]
        gradient = np.zeros_like(self.vertices)
        np.add.at(gradient, self.faces[q.triangle_ids].ravel(), contribution.reshape(-1, 3))
        end = perf_counter()
        timings = dict(
            surface=after_surface - start, vol_primal=after_vol - after_surface,
            box_primal=after_box - after_vol, adjoint=after_lam - after_box,
            primal_normal=after_u - after_lam, assemble=end - after_u,
        )
        return VolumetricModeBResult(
            gradient, loss_vol + loss_box, e_box, dn_u, dn_lam, beta_box, beta_u, beta_lam,
            _gated_fraction(beta_u), _gated_fraction(beta_lam), end - start, f_vol, beta_vol,
            _gated_fraction(beta_vol), _gated_fraction(beta_box), q, timings,
        )


class VolumetricDiffWoSEstimator(_VolumetricObjective):
    """Vanilla DiffWoS for the same weighted voxel and face cell objective as Mode B."""

    def __init__(self, vertices, faces, u_ref_vol=None, u_ref_faces=None, *, voxel_indices=None,
                 voxel_mask=None, voxel_res=32, w_vol=None, w_box=None, k=1.0, sigma=10.0, h=6.0,
                 N_wos_vol=256, N_wos_box=256, ell=0.002, epsilon=2e-6,
                 flat_radius=0.032, max_steps=4096, seed=0, backend="metal"):
        super().__init__(
            vertices, faces, u_ref_vol, u_ref_faces, voxel_indices=voxel_indices, voxel_mask=voxel_mask,
            voxel_res=voxel_res, w_vol=w_vol, w_box=w_box, k=k, sigma=sigma, h=h, ell=ell,
            epsilon=epsilon, flat_radius=flat_radius, max_steps=max_steps, seed=seed, backend=backend,
        )
        self.N_wos_vol = _integer(N_wos_vol, "N_wos_vol", 2)
        self.N_wos_box = _integer(N_wos_box, "N_wos_box", 2)

    def estimate(self, *, seed=None):
        start = perf_counter()
        key = int(np.random.SeedSequence(self.seed if seed is None else seed).generate_state(1, dtype=np.uint64)[0])
        loss = 0.0
        gradient = np.zeros_like(self.vertices)
        if self.voxel_indices.size:
            counts, gradient = diffwos_vol_splat(
                self.problem, self.mesh, self.voxel_indices, self.voxel_weights,
                self.u_ref_vol, self.N_wos_vol, voxel_res=self.voxel_res,
                seed=key, stream=5, backend=self.backend,
            )
            loss += _bernoulli_loss(counts, self.N_wos_vol, self.u_ref_vol, self.voxel_weights)
        after_vol = perf_counter()
        if self.w_box:
            counts, box_gradient = diffwos_walk_splat(
                self.problem, self.mesh, self.u_ref_faces, self.N_wos_box,
                seed=key, stream=4, backend=self.backend,
            )
            gradient += self.w_box * box_gradient
            box_weights = np.full(counts.size, self.w_box / counts.size)
            loss += _bernoulli_loss(counts, self.N_wos_box, self.u_ref_faces, box_weights)
        end = perf_counter()
        return VolumetricDiffWoSResult(
            gradient, loss, end - start,
            dict(vol_splat=after_vol - start, box_splat=end - after_vol),
        )
