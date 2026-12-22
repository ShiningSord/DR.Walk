"""Neural cubic B-spline lifts and fixed-budget Mode-B surface estimator for p-scaling."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import torch

from .. import CHECKPOINTS_DIR
from .diff_sdf import diff_sdf
from .metal.backend import (
    BSpline3D,
    WalkStats,
    box_primal_walks,
    lbvh_query,
    spline3d_eval,
    surface_normal_deriv_walks,
)
from .metal.mode_b import (
    ModeBEstimator,
    ModeBResult,
    SurfaceQuadrature,
    _geometry,
    _stream_seeds,
    _unbiased_loss,
)
from .models import load_operator, resolve_pscaling_checkpoint
from .physics import problem


def triangle_geometry(vertices, faces):
    triangles = vertices[faces]
    cross = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    double_area = np.linalg.norm(cross, axis=1)
    return triangles, cross / double_area[:, None], double_area / 2


def fixed_surface(triangles, normals, areas, mesh, ell, count, seed, *, backend: str = "metal"):
    """One independent uniform area sample per equal-area CDF stratum."""
    rng = np.random.default_rng(seed)
    cumulative = np.cumsum(areas)
    ids = np.searchsorted(cumulative, (np.arange(count) + rng.random(count)) * (cumulative[-1] / count))
    a, b = rng.random((2, count))
    a = np.sqrt(a)
    bary = np.stack((1 - a, a * (1 - b), a * b), axis=1)
    world = np.einsum("qi,qij->qj", bary, triangles[ids])
    directions = normals[ids]
    hit = lbvh_query(mesh, world, mode="offset", directions=directions, ell=ell, triangle_ids=ids, backend=backend)
    return SurfaceQuadrature(
        world, directions, ids, bary, np.full(count, cumulative[-1] / count),
        hit["distance"], hit["point"],
    )


def _pooled_covariance(first, second, regions, cost):
    size = int(regions.max()) + 1

    def reduce(stats):
        return np.stack([
            np.bincount(regions, weights=arr, minlength=size)
            for arr in (stats.var_y, stats.var_c, stats.cov_yc)
        ])

    def slope(moments):
        var = moments[1]
        return np.divide(moments[2], var, out=np.zeros_like(var), where=var > 0).clip(0, 2)

    threshold = 1 - 1 / cost
    a, b = reduce(first), reduce(second)
    pooled = reduce(WalkStats(first.n + second.n, first.sums + second.sums))
    accepted = np.ones(size, dtype=bool)
    for train, test in ((a, b), (b, a)):
        beta = slope(train)
        gain = 2 * beta * test[2] - beta**2 * test[1]
        accepted &= gain > threshold * test[0]
    return (slope(pooled) * accepted)[regions]


def _timing_pair(base, lifted, walks, sites, *, repeats):
    base(9851)
    lifted(9851)
    times = {"base": [], "lifted": []}
    sample = None
    for i in range(repeats):
        methods = (("base", base), ("lifted", lifted))
        for name, run in methods if i % 2 == 0 else reversed(methods):
            start = perf_counter()
            stats = run(614590163 + i * 107)
            times[name].append(perf_counter() - start)
            if name == "lifted":
                sample = stats
    t0, t1 = median(times["base"]), median(times["lifted"])
    paired = np.asarray(times["lifted"]) / np.asarray(times["base"])
    return {
        "lifted_seconds_per_walk_over_base": t1 / t0,
        "lifted_walks_per_second_over_base": t0 / t1,
        "base_m_walks_per_s": walks * sites / t0 / 1e6,
        "lifted_m_walks_per_s": walks * sites / t1 / 1e6,
        "wall_s": times,
        "paired_cost_ratio_range": [float(paired.min()), float(paired.max())],
        "walks_per_start": walks,
        "starts": sites,
    }, sample


def cost_and_moments(material, mesh, quadrature, e_box, primal, adjoint, *,
                     walks: int = 256, repeats: int = 3, backend: str = "metal"):
    """Measure paired lifted vs. base walk wall-clock cost ratios for box, primal, and adjoint channels."""
    q = quadrature
    costs, stats = {}, {}
    for name, lift in (("box", primal), ("primal", primal), ("adjoint", adjoint)):
        if name == "box":
            def call(seed, spline):
                return box_primal_walks(material, mesh, walks, seed=seed, spline=spline, backend=backend)
            sites = 6 * material.resolution**2
        else:
            def call(seed, spline):
                return surface_normal_deriv_walks(
                    material, mesh, q.points, q.normals, q.ell_eff, walks,
                    mode=name, e_box_grid=e_box if name == "adjoint" else None,
                    seed=seed, spline=spline, backend=backend,
                )
            sites = len(q.points)
        costs[name], stats[name] = _timing_pair(
            lambda key: call(key, None),
            lambda key: call(key, lift),
            walks, sites, repeats=repeats,
        )
    return costs, stats


@dataclass(frozen=True)
class Budgets:
    box: int = 256
    primal: int = 512
    adjoint: int = 512
    pilot_box: int = 0
    pilot_primal: int = 0
    pilot_adjoint: int = 0


class NeuralLifts:
    """Frozen 3D U-Net primal & adjoint operators lifted into cubic B-splines."""

    def __init__(self, ckpt_dir: Path = CHECKPOINTS_DIR, *, device: str | None = None):
        if device is None:
            device = "mps" if torch.backends.mps.is_available() else "cpu"
        self.device = device
        self.ckpt_dir = Path(ckpt_dir)
        self.primal_path = resolve_pscaling_checkpoint("primal", self.ckpt_dir)
        self.adjoint_path = resolve_pscaling_checkpoint("adjoint", self.ckpt_dir)
        self.primal, self.primal_meta = load_operator("primal", device=device, ckpt_dir=self.ckpt_dir)
        self.adjoint, self.adjoint_meta = load_operator("adjoint", device=device, ckpt_dir=self.ckpt_dir)

    def _sync(self) -> None:
        if self.device == "mps":
            torch.mps.synchronize()

    @torch.inference_mode()
    def sdf(self, vertices, faces):
        tensor = torch.as_tensor(np.array(vertices, dtype=np.float32), device=self.device)
        return diff_sdf(tensor, faces)[None, None]

    @torch.inference_mode()
    def primal_lift(self, sdf):
        start = perf_counter()
        samples = self.primal(sdf)[0, 0].cpu().numpy()
        inference = perf_counter() - start
        spline = BSpline3D.from_samples(samples)
        return spline, samples, {
            "inference_ms": 1000 * inference,
            "lift_ms": 1000 * (perf_counter() - start - inference),
        }

    @torch.inference_mode()
    def adjoint_lift(self, sdf, e_box):
        start = perf_counter()
        flux = torch.as_tensor(np.ascontiguousarray(e_box[None], dtype=np.float32), device=self.device)
        samples = self.adjoint(sdf, flux)[0, 0].cpu().numpy()
        inference = perf_counter() - start
        spline = BSpline3D.from_samples(samples)
        return spline, samples, {
            "inference_ms": 1000 * inference,
            "lift_ms": 1000 * (perf_counter() - start - inference),
        }


class FixedSurfaceModeB(ModeBEstimator):
    """Box estimator with fixed-count area-stratified surface starts and triangle-constant proxy CV."""

    def __init__(self, vertices, faces, reference, *, budgets=Budgets(), count=1280, lifts=None,
                 cost_ratios=(1.7, 1.9, 1.8), ell=0.002, epsilon=2e-6,
                 surface_control=True, quadrature=None, backend: str = "metal"):
        self.vertices, self.faces, self.mesh = _geometry(vertices, faces)
        self.u_ref_faces = np.ascontiguousarray(reference, dtype=np.float32)
        self.problem = replace(problem(), ell=ell, epsilon=epsilon)
        self.backend = backend
        self.triangles, self.normals, self.areas = triangle_geometry(self.vertices, self.faces)
        self.count, self.given_quadrature = count, quadrature
        self.N_box = budgets.box
        self.N_pilot_box = budgets.pilot_box
        self.budgets = budgets
        self.cost_ratios = np.maximum(1, cost_ratios)
        self.lifts = lifts
        self.surface_control = surface_control
        self.u_field = self.lam_field = 0
        self.u_tilde = self.lam_tilde = None
        if self.N_box - self.N_pilot_box < 2 or min(budgets.primal, budgets.adjoint, count) < 1:
            raise ValueError("Use valid evaluation and pilot budgets")

    def _box(self, seed):
        if self.u_tilde is None or self.N_pilot_box < 4:
            return super()._box(seed)
        pilot = self.N_pilot_box
        half = pilot // 2
        common = dict(seed=seed, stream=1, backend=self.backend)
        first = box_primal_walks(self.problem, self.mesh, half, spline=self.u_tilde, **common)
        second = box_primal_walks(self.problem, self.mesh, pilot - half, spline=self.u_tilde, walk_offset=half, **common)
        regions = np.repeat(np.arange(6), self.problem.resolution**2)
        beta = _pooled_covariance(first, second, regions, self.cost_ratios[0])
        evaluations = self.N_box - pilot
        if np.all(beta == 0) or np.all(beta > 0):
            lift = self.u_tilde if beta[0] > 0 else None
            return box_primal_walks(self.problem, self.mesh, evaluations, walk_offset=pilot, spline=lift, **common), beta
        sums = np.empty((len(beta), 7))
        for mask, lift in ((beta == 0, None), (beta > 0, self.u_tilde)):
            ids = np.flatnonzero(mask)
            sums[ids] = box_primal_walks(
                self.problem, self.mesh, evaluations, walk_offset=pilot,
                spline=lift, cell_indices=ids, **common,
            ).sums
        return WalkStats(evaluations, sums), beta

    def _normal_channel(self, seed, e_box, adjoint):
        q = self.quadrature
        if adjoint:
            spline, ratio = self.lam_tilde, self.cost_ratios[2]
            n_pilot, n_eval = self.budgets.pilot_adjoint, self.budgets.adjoint
            mode, stream, trace = "adjoint", 2, 0
        else:
            spline, ratio = self.u_tilde, self.cost_ratios[1]
            n_pilot, n_eval = self.budgets.pilot_primal, self.budgets.primal
            mode, stream, trace = "primal", 3, 1
        n_pilot = n_pilot if spline is not None and n_pilot >= 4 else 0
        ids = np.arange(len(q.points), dtype=np.uint32)
        beta = np.zeros(len(q.points))
        common = dict(mode=mode, e_box_grid=e_box if adjoint else None, seed=seed, stream=stream, backend=self.backend)
        if n_pilot:
            regions = ((q.normals > 0) * np.array([1, 2, 4])).sum(axis=1)
            half = n_pilot // 2
            first = surface_normal_deriv_walks(
                self.problem, self.mesh, q.points, q.normals, q.ell_eff,
                half, spline=spline, query_ids=ids, **common,
            )
            second = surface_normal_deriv_walks(
                self.problem, self.mesh, q.points, q.normals, q.ell_eff,
                n_pilot - half, spline=spline, query_ids=ids, walk_offset=half, **common,
            )
            beta = _pooled_covariance(first, second, regions, ratio)
        derivatives = np.empty(len(q.points))
        for active, lift in ((beta == 0, None), (beta > 0, spline)):
            if active.any():
                sample = surface_normal_deriv_walks(
                    self.problem, self.mesh, q.points[active], q.normals[active],
                    q.ell_eff[active], n_eval, spline=lift, query_ids=ids[active],
                    walk_offset=n_pilot, **common,
                )
                derivatives[active] = (sample.mean(beta[active]) - trace) / q.ell_eff[active]
        return derivatives, beta

    def estimate(self, *, seed=0):
        start = perf_counter()
        seed_box, seed_adj, seed_primal = _stream_seeds(seed)
        seed_surface = np.random.SeedSequence(seed, spawn_key=(3,))
        if self.given_quadrature is None:
            self.quadrature = fixed_surface(
                self.triangles, self.normals, self.areas, self.mesh, self.problem.ell,
                self.count, seed_surface, backend=self.backend,
            )
        else:
            self.quadrature = self.given_quadrature
        details: dict[str, object] = {"quadrature_ms": 1000 * (perf_counter() - start)}
        if self.lifts is not None:
            t = perf_counter()
            sdf = self.lifts.sdf(self.vertices, self.faces)
            self.lifts._sync()
            details["sdf_ms"] = 1000 * (perf_counter() - t)
            self.u_tilde, _, details["primal"] = self.lifts.primal_lift(sdf)

        t = perf_counter()
        stats, beta_box = self._box(seed_box)
        mean = stats.mean(beta_box)
        reference = self.u_ref_faces.ravel().astype(np.float64)
        loss = _unbiased_loss(mean, stats.variance(beta_box), stats.n, reference)
        e_box = ((mean - reference) / 6).reshape(self.u_ref_faces.shape)
        details["box_ms"] = 1000 * (perf_counter() - t)
        if self.lifts is not None:
            self.lam_tilde, _, details["adjoint"] = self.lifts.adjoint_lift(sdf, e_box)
        t = perf_counter()
        dn_lam, beta_lam = self._normal_channel(seed_adj, e_box, True)
        details["adjoint_walk_ms"] = 1000 * (perf_counter() - t)
        t = perf_counter()
        dn_u, beta_u = self._normal_channel(seed_primal, e_box, False)
        details["primal_walk_ms"] = 1000 * (perf_counter() - t)
        t = perf_counter()
        q = self.quadrature
        density = -self.problem.k * dn_u * dn_lam
        gradient = np.zeros_like(self.vertices)
        if self.lifts is not None and self.surface_control:
            center = self.triangles.mean(axis=1)
            u = spline3d_eval(self.u_tilde, center, backend=self.backend)[:, 0, 1:4]
            adj = spline3d_eval(self.lam_tilde, center, backend=self.backend)[:, 0, 1:4]
            proxy = -self.problem.k * np.einsum("ij,ij->i", u, self.normals) * np.einsum("ij,ij->i", adj, self.normals)
            density -= proxy[q.triangle_ids]
            integral = (proxy * self.areas / 3)[:, None] * self.normals
            np.add.at(gradient, self.faces.ravel(), np.repeat(integral, 3, axis=0))
        contribution = (density * q.weights)[:, None, None] * q.barycentric[:, :, None] * q.normals[:, None, :]
        np.add.at(gradient, self.faces[q.triangle_ids].ravel(), contribution.reshape(-1, 3))
        details["assembly_ms"] = 1000 * (perf_counter() - t)
        self.timings = details
        return ModeBResult(
            gradient, loss, e_box, dn_u, dn_lam, beta_box.reshape(e_box.shape), beta_u, beta_lam,
            float(np.mean(beta_u == 0)), float(np.mean(beta_lam == 0)), perf_counter() - start,
        )
