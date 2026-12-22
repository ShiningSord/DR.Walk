"""Offline synthetic CEM labels and convolutional 2D EIT neural operator.

The finite-element label generator never opens the KTC measurement archives.
Array row zero is the bottom of the tank, matching the Metal CEM kernel.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from numpy.polynomial.legendre import leggauss
from scipy import linalg, sparse
from scipy.sparse.linalg import splu
from torch import nn
from torch.nn import functional as F

from .backend import MetalCEM, _edge_lookup, active_mask, grid_quadrature
from .ktc_data import (
    DEFAULT_DATA_DIR,
    ELECTRODES,
    HALF_WIDTH,
    RADIUS,
    DiskCEM,
    ground,
    solve_grounded,
    voltage_vector,
)

GRID = 16
TRAIN_SEED = 14153
TEST_SEED = 71987
TRAIN_COUNT = 512
TEST_COUNT = 64
CACHE_VERSION = 3
MODEL_CACHE = DEFAULT_DATA_DIR / "eit_surrogate_g16.pt"


def resolve_device(device: str = "auto") -> torch.device:
    """Resolve PyTorch device ('auto' prefers MPS on Apple Silicon, falling back to CPU)."""
    if device == "auto":
        return torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    return torch.device(device)


def _sync_device(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.synchronize()


def synthetic_patterns() -> tuple[np.ndarray, np.ndarray]:
    """Full 32-electrode current and differential-voltage bases fixed by geometry."""
    basis = linalg.helmert(ELECTRODES).T
    return basis, np.eye(ELECTRODES)[:, :-1] - np.eye(ELECTRODES)[:, 1:]


def grid_points(grid: int = GRID, *, nodes: bool = False) -> np.ndarray:
    edges = np.linspace(-1.0, 1.0, grid + 1)
    axis = edges if nodes else (edges[:-1] + edges[1:]) / 2
    return np.stack(np.meshgrid(axis, axis), axis=-1)


def circle_phantom(circles: tuple[tuple[float, float, float, float], ...]) -> np.ndarray:
    """Rasterize (x, y, radius, conductivity ratio) at active cell centers."""
    xy = grid_points()
    theta = np.zeros((GRID, GRID))
    for x, y, radius, ratio in circles:
        inside = np.sum((xy - (x, y)) ** 2, axis=-1) <= radius**2
        theta[inside & active_mask(GRID)] = np.log(ratio)
    return theta


def synthetic_circles(count: int, seed: int) -> np.ndarray:
    """Independent one/two-circle phantoms, one contrast regime per phantom."""
    rng = np.random.default_rng(seed)
    phantoms = []
    for _ in range(count):
        low, high = (0.22, 0.55) if rng.random() < 0.5 else (1.8, 4.5)
        n = rng.integers(1, 3)
        radii = rng.uniform(0.16, 0.34, n)
        while True:
            angle = rng.uniform(0, 2 * np.pi, n)
            xy = (0.56 * np.sqrt(rng.random(n)))[:, None] * np.column_stack((np.cos(angle), np.sin(angle)))
            if n == 1 or np.linalg.norm(xy[0] - xy[1]) > radii.sum() + 0.035:
                break
        ratios = np.exp(rng.uniform(np.log(low), np.log(high), n))
        phantoms.append(circle_phantom(tuple(np.column_stack((xy, radii, ratios)))))
    return np.stack(phantoms)


def dihedral_augment(theta: np.ndarray, fields: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Apply the eight disk symmetries to batched cells and electrode fields."""
    reflection = (-np.arange(ELECTRODES)) % ELECTRODES
    inputs, targets = [], []
    for x, v in ((theta, fields), (theta[:, :, ::-1], fields[:, :, ::-1, reflection])):
        for k in range(4):
            inputs.append(np.rot90(x, k, axes=(2, 1)))
            targets.append(np.roll(np.rot90(v, k, axes=(2, 1)), (ELECTRODES // 4) * k, axis=-1))
    return np.concatenate(inputs), np.concatenate(targets)


def _grid_elements(grid: int) -> np.ndarray:
    j, i = np.indices((grid, grid)).reshape(2, -1)
    return (j * (grid + 1) + i)[:, None] + [0, 1, grid + 1, grid + 2]


def _shape(grid: int, cells: np.ndarray, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Tensor Q1 values and physical gradients on the unit-disk coordinates."""
    x, y = ((points + 1) * (grid / 2) - np.column_stack((cells % grid, cells // grid))).T
    shape = np.stack(((1 - x) * (1 - y), x * (1 - y), (1 - x) * y, x * y), axis=-1)
    dx = np.stack((y - 1, 1 - y, -y, y), axis=-1)
    dy = np.stack((x - 1, -x, 1 - x, x), axis=-1)
    return shape, (grid / 2) * np.stack((dx, dy), axis=1)


def _contact_stiffness(grid: int, z: np.ndarray) -> np.ndarray:
    """Integrate v times the test function on exact circular electrode arcs."""
    lines = np.linspace(-1.0, 1.0, grid + 1)
    crossings = np.r_[np.arccos(lines), -np.arccos(lines), np.arcsin(lines), np.pi - np.arcsin(lines)]
    t, w = leggauss(6)
    mat = np.zeros((grid**2, 4, 4))
    for mid, impedance in zip(2 * np.pi * np.arange(ELECTRODES) / ELECTRODES, z):
        gaps = (crossings - mid + np.pi) % (2 * np.pi) - np.pi
        cuts = np.unique(np.round(np.r_[-HALF_WIDTH, gaps[np.abs(gaps) < HALF_WIDTH], HALF_WIDTH], 14))
        lo, hi = cuts[:-1, None], cuts[1:, None]
        angle = mid + (lo + hi) / 2 + (hi - lo) / 2 * t
        xy = np.stack((-np.sin(angle), np.cos(angle)), axis=-1).reshape(-1, 2)
        i, j = np.floor((xy + 1.0) * (grid / 2)).astype(int).clip(0, grid - 1).T
        cells = j * grid + i
        values, _ = _shape(grid, cells, xy)
        weights = (RADIUS / impedance) * ((hi - lo) / 2 * w).ravel()
        np.add.at(mat, cells, weights[:, None, None] * values[:, :, None] * values[:, None, :])
    return mat


def _symmetric_cell_matrices(matrix: np.ndarray, grid: int) -> np.ndarray:
    corners = [0, 2, 1, 3]
    transposed = matrix.reshape(grid, grid, 4, 4).swapaxes(0, 1)[..., corners, :][..., :, corners]
    return 0.5 * (matrix + transposed.reshape(-1, 4, 4))


class SyntheticCEM:
    """Interface-aligned, cut-cell Q1 FEM for the perturbation boundary-value problem."""

    def __init__(self, disk: DiskCEM | None = None, *, refinement: int = 2):
        self.disk = DiskCEM() if disk is None else disk
        self.refinement = refinement
        grid = self.grid = GRID * refinement
        q = grid_quadrature(np.ones((grid, grid), dtype=bool), 2, cut_order=6)
        self.elements = _grid_elements(grid)
        self.cells = np.unique(q.cells)
        self.nodes = np.unique(self.elements[self.cells])
        self.coarse_node_ids = np.arange((grid + 1) ** 2).reshape(grid + 1, grid + 1)[::refinement, ::refinement]
        self.inside_nodes = np.sum(grid_points(nodes=True) ** 2, axis=-1) <= 1
        self.parent = (np.arange(grid**2) // grid // refinement) * GRID + np.arange(grid**2) % grid // refinement
        local = np.searchsorted(self.nodes, self.elements[self.cells])
        self.row = np.broadcast_to(local[:, :, None], (len(local), 4, 4)).ravel()
        self.col = np.broadcast_to(local[:, None, :], (len(local), 4, 4)).ravel()
        _, shape_grad = _shape(grid, q.cells, q.points)
        bulk = np.zeros((grid**2, 4, 4))
        np.add.at(bulk, q.cells, np.einsum("qia,qib,q->qab", shape_grad, shape_grad, q.weights))
        self.bulk = _symmetric_cell_matrices(bulk, grid)
        self.contact = _contact_stiffness(grid, self.disk.z)
        if np.all(self.disk.z == self.disk.z[0]):
            self.contact = _symmetric_cell_matrices(self.contact, grid)
        change = active_mask(GRID).ravel()[self.parent[q.cells]]
        self.qcells = q.cells[change]
        self.weights = q.weights[change]
        self.shape_grad = shape_grad[change]
        self.g0 = self.disk.grad_psi0(q.points[change])
        self.force = np.zeros((grid**2, 4, ELECTRODES))
        np.add.at(self.force, self.qcells, -np.einsum("qia,qim,q->qam", self.shape_grad, self.g0, self.weights))
        self.source_cells = np.unique(self.qcells)
        self.source_nodes = self.elements[self.source_cells].ravel()

    def stiffness(self, sigma: np.ndarray) -> sparse.csc_matrix:
        local = sigma[self.cells, None, None] * self.bulk[self.cells] + self.contact[self.cells]
        n = len(self.nodes)
        return sparse.csc_matrix((local.ravel(), (self.row, self.col)), shape=(n, n))

    def solve(self, theta: np.ndarray, injections: np.ndarray, mpat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        sigma = self.disk.sigma * np.exp(np.asarray(theta).ravel()[self.parent])
        contrast = sigma - self.disk.sigma
        count = (self.grid + 1) ** 2
        rhs = np.zeros((count, ELECTRODES))
        cells = self.source_cells
        force = (self.force[cells] * contrast[cells, None, None]).reshape(-1, ELECTRODES)
        np.add.at(rhs, self.source_nodes, force)
        values = np.zeros_like(rhs)
        lu = splu(self.stiffness(sigma))
        values[self.nodes] = lu.solve(rhs[self.nodes])
        values -= values.mean(axis=1, keepdims=True)
        field = self.g0 + np.einsum("qia,qam->qim", self.shape_grad, values[self.elements[self.qcells]])
        w = self.weights * contrast[self.qcells]
        y = self.disk.Y0 + (self.g0 * w[:, None, None]).reshape(-1, ELECTRODES).T @ field.reshape(-1, ELECTRODES)
        d_u = voltage_vector(mpat.T @ solve_grounded(ground(y), injections)) - self.disk.measure(injections, mpat)
        nodal = values[self.coarse_node_ids] * self.inside_nodes[..., None]
        return nodal, d_u


def _conv_block(inputs: int, width: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(inputs, width, 3, padding=1),
        nn.GELU(),
        nn.Conv2d(width, width, 3, padding=1),
        nn.GELU(),
    )


class EITOperator(nn.Module):
    """Multiscale convolutional U-Net for the 32 nodal perturbation fields."""

    def __init__(self, width: int = 80):
        super().__init__()
        xy = grid_points(nodes=True)
        radius = np.linalg.norm(xy, axis=-1)
        domain = radius <= 1
        coords = np.dstack((xy, radius, domain)).transpose(2, 0, 1)
        self.register_buffer("coords", torch.tensor(coords[None], dtype=torch.float32), persistent=False)
        self.register_buffer("domain", torch.from_numpy(domain[None, ..., None]), persistent=False)
        self.enc1 = _conv_block(6, width)
        self.enc2 = _conv_block(width, width)
        self.enc3 = _conv_block(width, width)
        self.context = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(width, width, 1), nn.GELU())
        self.dec2 = _conv_block(2 * width, width)
        self.dec1 = _conv_block(2 * width, width)
        self.readout = nn.Conv2d(width, ELECTRODES, 1)

    def raw(self, theta: torch.Tensor) -> torch.Tensor:
        image = torch.stack((theta, torch.tanh(0.5 * theta)), dim=1)
        image = F.interpolate(image, size=(GRID + 1, GRID + 1), mode="bilinear", align_corners=False)
        a = self.enc1(torch.cat((image, self.coords.expand(len(theta), -1, -1, -1)), dim=1))
        b = self.enc2(F.avg_pool2d(a, 2, ceil_mode=True))
        c = self.enc3(F.avg_pool2d(b, 2, ceil_mode=True))
        up_b = F.interpolate(c + self.context(c), size=b.shape[-2:], mode="bilinear", align_corners=False)
        decoded = self.dec2(torch.cat((b, up_b), dim=1))
        up_a = F.interpolate(decoded, size=a.shape[-2:], mode="bilinear", align_corners=False)
        return self.readout(self.dec1(torch.cat((a, up_a), dim=1))).permute(0, 2, 3, 1) / 32

    def forward(self, theta: torch.Tensor) -> torch.Tensor:
        raw = self.raw(torch.cat((theta, torch.zeros_like(theta[:1]))))
        v = self.domain * (raw[:-1] - raw[-1:])
        return v - v.mean(dim=-1, keepdim=True)


class SurrogateCEM(nn.Module):
    """Current-driven CEM admittance and voltages from the frozen operator's v."""

    def __init__(
        self,
        operator: EITOperator,
        disk: DiskCEM,
        injections: np.ndarray,
        mpat: np.ndarray,
        *,
        order: int = 2,
    ):
        super().__init__()
        self.operator = operator
        self.sigma_bg = disk.sigma
        quad = grid_quadrature(active_mask(GRID), order)
        _, grad = _shape(GRID, quad.cells, quad.points)
        basis = linalg.helmert(ELECTRODES).T
        g0 = disk.grad_psi0(quad.points) @ basis
        y0 = basis.T @ disk.Y0 @ basis
        self.eigenvalue_floor = float(1e-3 * linalg.eigvalsh(y0)[0])
        for name, value in (
            ("quadrature", grad.reshape(-1, 2 * order**2, 4)),
            ("g0", g0),
            ("weights", quad.weights),
            ("basis", basis),
            ("y0", y0),
            ("identity", np.eye(len(y0))),
            ("currents", basis.T @ injections),
            ("measurements", mpat.T @ basis),
            ("reference", disk.measure(injections, mpat)),
        ):
            self.register_buffer(name, torch.tensor(value, dtype=torch.float32), persistent=False)
        self.register_buffer("cells", torch.tensor(quad.cells), persistent=False)
        self.register_buffer("nodes", torch.tensor(_grid_elements(GRID)[quad.cells[:: order**2]]), persistent=False)

    def admittance(self, theta: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        batch = len(theta)
        fields = v.reshape(batch, -1, ELECTRODES) @ self.basis
        corners = fields.index_select(1, self.nodes.flatten()).reshape(batch, -1, 4, ELECTRODES - 1)
        grad = (self.quadrature @ corners).reshape(batch, -1, 2, ELECTRODES - 1)
        contrast = self.sigma_bg * torch.expm1(theta.flatten(1).index_select(1, self.cells))
        weighted = self.g0 * (self.weights * contrast)[..., None, None]
        delta = weighted.flatten(1, 2).transpose(1, 2) @ (self.g0 + grad).flatten(1, 2)
        return self.y0 + (delta + delta.transpose(1, 2)) * 0.5

    def voltages(self, theta: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        y = self.admittance(theta, v)
        eigenvalues = torch.linalg.eigvalsh(y)
        minimum = eigenvalues[:, 0]
        roundoff = 32 * torch.finfo(y.dtype).eps * eigenvalues.abs().amax(dim=-1)
        floor = roundoff.clamp_min(self.eigenvalue_floor)
        shift = (floor - minimum).clamp_min(0)
        u = torch.linalg.solve_ex(
            y + shift[:, None, None] * self.identity,
            self.currents.expand(len(theta), -1, -1),
        ).result
        return (self.measurements @ u).transpose(1, 2).reshape(len(theta), -1)

    def forward(self, theta: torch.Tensor, alpha: torch.Tensor | float = 1.0) -> torch.Tensor:
        if isinstance(alpha, torch.Tensor) and alpha.ndim:
            alpha = alpha.reshape(-1, 1)
        return self.voltages(theta, self.operator(theta)) / alpha - self.reference


def variance_sanity(cem: MetalCEM, theta: np.ndarray, values: np.ndarray, *, seed: int = 98077) -> dict:
    """Matched walks with beta=1, measuring field and forward-voltage variance."""
    sigma = cem.disk.sigma * np.exp(theta)
    q = grid_quadrature(theta != 0.0, 2)
    rng = np.random.default_rng(seed)
    project = rng.choice((-1.0, 1.0), size=(len(q.points), 2, ELECTRODES)).astype(np.float32)
    est = cem.engine.grad_walks(
        q.points,
        sigma,
        cem.disk.mu,
        lookup=_edge_lookup(cem.disk, GRID, 0.94),
        control=values,
        projection=project,
        walks=4096,
        seed=seed,
    )
    raw = est.raw[0].astype(float)
    field_variance = np.var(raw[..., 0], axis=1, ddof=1).sum()
    control_variance = np.var(raw[..., 0] - raw[..., 1], axis=1, ddof=1).sum()
    estimates = [[], []]
    gpu_seconds = np.zeros(2)
    walk_count = np.zeros(2, dtype=int)
    for k in range(12):
        for i in (0, 1):
            forward = cem.forward(
                sigma,
                walks=512,
                streams=1,
                seed=seed + 1 + k,
                control=values if i else None,
                beta=float(i),
            )
            estimates[i].append(forward.dU)
            gpu_seconds[i] += forward.stats.gpu_seconds
            walk_count[i] += forward.stats.walks
    trace = np.var(estimates, axis=1, ddof=1).sum(axis=1)
    return {
        "walk_field_ratio": float(field_variance / control_variance),
        "forward_voltage_ratio": float(trace[0] / trace[1]),
        "forward_replicates": 12,
        "seed": seed,
        "matched_gpu_cost_ratio": float(gpu_seconds[1] / gpu_seconds[0]),
        "gpu_walks_per_second": dict(zip(("vanilla", "controlled"), (walk_count / gpu_seconds).tolist())),
    }


def r_squared(predicted: torch.Tensor, true: torch.Tensor) -> float:
    return float((1 - (predicted - true).square().sum() / (true - true.mean()).square().sum()).item())


def synthetic_ood_phantom() -> np.ndarray:
    """A high-contrast ellipse and trapezoid, independent of the KTC targets."""
    x, y = grid_points().transpose(2, 0, 1)
    resistive = ((x + 0.34) / 0.23) ** 2 + ((y - 0.17) / 0.42) ** 2 <= 1
    conductive = (y >= -0.47) & (y <= 0.25) & (x >= 0.10 + 0.18 * y) & (x <= 0.62 - 0.42 * y)
    return np.where(resistive, np.log(0.035), np.where(conductive, np.log(22.0), 0.0)) * active_mask(GRID)


@dataclass(frozen=True)
class TrainedSurrogate:
    operator: EITOperator
    disk: DiskCEM
    metrics: dict
    cached: bool
    device: torch.device


def train_surrogate(
    cache: Path = MODEL_CACHE,
    *,
    device: str = "auto",
    allow_untrained: bool = False,
) -> TrainedSurrogate:
    """Restore the verified frozen checkpoint, or train on independent synthetic circles."""
    dev = resolve_device(device)
    disk = DiskCEM()
    torch.manual_seed(TRAIN_SEED)
    model = EITOperator().to(dev)
    cache = Path(cache)
    if cache.is_file():
        checkpoint = torch.load(cache, map_location="cpu", weights_only=True)
        if checkpoint.get("version") == CACHE_VERSION:
            model.load_state_dict(checkpoint["state"])
            return TrainedSurrogate(
                model.eval().requires_grad_(False),
                disk,
                checkpoint["metrics"],
                True,
                dev,
            )

    if allow_untrained:
        metrics = {
            "device": str(dev),
            "cache_version": CACHE_VERSION,
            "parameters": int(sum(p.numel() for p in model.parameters())),
            "untrained_smoke_fallback": True,
        }
        return TrainedSurrogate(model.eval().requires_grad_(False), disk, metrics, False, dev)

    fine = SyntheticCEM(disk)
    injections, mpat = synthetic_patterns()
    metal = MetalCEM(injections=injections, mpat=mpat)
    sanity_theta = circle_phantom(((-0.30, 0.25, 0.24, 0.27), (0.24, -0.25, 0.28, 0.32)))
    target, _ = fine.solve(sanity_theta, injections, mpat)
    exact_variance = variance_sanity(metal, sanity_theta, target)
    print(f"Synthetic FEM control: {exact_variance['walk_field_ratio']:.2f}x projected walk variance reduction", flush=True)
    if exact_variance["walk_field_ratio"] <= 15:
        raise RuntimeError("Synthetic FEM labels failed the Metal coordinate/sign check")

    start = perf_counter()
    train = synthetic_circles(TRAIN_COUNT, TRAIN_SEED)
    test = synthetic_circles(TEST_COUNT, TEST_SEED)
    train_fields = np.stack([fine.solve(theta, injections, mpat)[0] for theta in train])
    test_fields, test_voltages = zip(*(fine.solve(theta, injections, mpat) for theta in test))
    orbit, orbit_fields = dihedral_augment(test[:1], np.array(test_fields[:1]))
    direct_fields = np.stack([fine.solve(theta, injections, mpat)[0] for theta in orbit])
    symmetry_error = float(np.max(np.abs(orbit_fields - direct_fields)))
    if symmetry_error >= 4e-9:
        raise RuntimeError(f"Synthetic D4 label symmetry error {symmetry_error:.3g}")
    train, train_fields = dihedral_augment(train, train_fields)
    if set(map(bytes, train)).intersection(map(bytes, test)):
        raise RuntimeError("Synthetic training and held-out fields overlap")
    target_seconds = perf_counter() - start

    def tensor(values):
        return torch.as_tensor(np.asarray(values), dtype=torch.float32, device=dev)

    train_x, test_x = tensor(train), tensor(test)
    train_v, test_v = tensor(train_fields), tensor(test_fields)
    test_u = tensor(test_voltages)
    field_scale = train_v.square().mean()
    gx_scale = train_v.diff(dim=2).square().mean()
    gy_scale = train_v.diff(dim=1).square().mean()
    _sync_device(dev)
    start = perf_counter()
    epochs, batch_size = 96, 64
    optimizer = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)
    decay = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=3e-5)
    rng = torch.Generator().manual_seed(TRAIN_SEED)
    history = []
    for epoch in range(epochs):
        losses = []
        for ids in torch.randperm(len(train_x), generator=rng).split(batch_size):
            ids = ids.to(dev)
            error = model(train_x.index_select(0, ids)) - train_v.index_select(0, ids)
            loss_f = error.square().mean() / field_scale
            loss_gx = error.diff(dim=2).square().mean() / gx_scale
            loss_gy = error.diff(dim=1).square().mean() / gy_scale
            loss = loss_f + loss_gx + loss_gy
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append(loss.detach())
        decay.step()
        history.append(float(torch.stack(losses).mean().item()))
        if (epoch + 1) % 16 == 0:
            print(f"Synthetic fit epoch {epoch + 1}/{epochs}: loss {history[-1]:.6f}", flush=True)
    _sync_device(dev)
    training_seconds = perf_counter() - start
    model.eval().requires_grad_(False)
    ood = synthetic_ood_phantom()
    ood_field, ood_voltage = fine.solve(ood, injections, mpat)
    with torch.inference_mode():
        predicted = model(test_x)
        field_r2 = r_squared(predicted, test_v)
        zerosum = float(predicted.sum(dim=-1).abs().max().item())
        sanity_control = model(tensor(sanity_theta[None]))[0].cpu().numpy()
        ood_x, ood_v, ood_u = tensor(ood[None]), tensor(ood_field[None]), tensor(ood_voltage[None])
        ood_prediction = model(ood_x)
        voltage_r2, ood_errors = {}, {}
        for order in (1, 2):
            cem = SurrogateCEM(model, disk, injections, mpat, order=order).to(dev)
            delta = cem.voltages(test_x, predicted) - cem.reference
            voltage_r2[str(order)] = r_squared(delta, test_u)
            delta_ood = cem.voltages(ood_x, ood_prediction) - cem.reference
            ood_errors[str(order)] = float(((delta_ood - ood_u).norm() / ood_u.norm()).item())
        ood_field_r2 = r_squared(ood_prediction, ood_v)
        inference_times = []
        for _ in range(64):
            start = perf_counter()
            model(ood_x)
            _sync_device(dev)
            inference_times.append(perf_counter() - start)
    print(f"Synthetic ID: R^2(v)={field_r2:.6f}, R^2(dU)={voltage_r2}, fit {training_seconds:.2f} s", flush=True)
    print(f"Synthetic OOD relative dU error: {ood_errors}", flush=True)
    if not all(score >= 0.99 for score in (field_r2, *voltage_r2.values())):
        raise RuntimeError(f"Held-out ID check failed: field R^2={field_r2:.6f}, voltage R^2={voltage_r2}")

    verification = [
        variance_sanity(metal, test[k], predicted[k].cpu().numpy(), seed=98100 + 32 * k)
        for k in range(3)
    ]
    predicted_variance = variance_sanity(metal, sanity_theta, sanity_control)
    typical_reduction = float(np.median([trial["walk_field_ratio"] for trial in verification]))
    if typical_reduction <= 10:
        raise RuntimeError(f"Neural control held-out median walk variance reduction was {typical_reduction:.2f}x")
    metrics = {
        "device": str(dev),
        "cache_version": CACHE_VERSION,
        "architecture": "2D convolutional U-Net (17x17 -> 9x9 -> 5x5 -> 9x9 -> 17x17) with global pooling",
        "parameters": int(sum(p.numel() for p in model.parameters())),
        "train_count": TRAIN_COUNT,
        "train_augmented_count": len(train_x),
        "train_augmentation": "D4 with electrode permutations",
        "dihedral_label_max_abs_error": symmetry_error,
        "test_count": TEST_COUNT,
        "train_seed": TRAIN_SEED,
        "test_seed": TEST_SEED,
        "electrodes": ELECTRODES,
        "phantoms": "synthetic 1-2 disjoint circles, single contrast regime per phantom",
        "radii": [0.16, 0.34],
        "maximum_center_radius": 0.56,
        "conductivity_ratios": [[0.22, 0.55], [1.8, 4.5]],
        "field_r2": field_r2,
        "voltage_r2": voltage_r2["2"],
        "voltage_r2_by_quadrature_order": voltage_r2,
        "synthetic_ood": {
            "phantom": "resistive ellipse and conductive trapezoid",
            "conductivity_ratios": [0.035, 22.0],
            "field_r2": ood_field_r2,
            "relative_voltage_error_by_quadrature_order": ood_errors,
        },
        "max_electrode_sum": zerosum,
        "inference_ms_median": float(1000 * np.median(inference_times)),
        "fem_refinement": fine.refinement,
        "target_seconds": target_seconds,
        "training_seconds": training_seconds,
        "epochs": epochs,
        "batch_size": batch_size,
        "training_loss": history,
        "fem_control_sanity": exact_variance,
        "surrogate_control_sanity": predicted_variance,
        "heldout_control_checks": verification,
        "heldout_median_walk_variance_reduction": typical_reduction,
    }
    cache.parent.mkdir(parents=True, exist_ok=True)
    temporary = cache.with_suffix(f".{os.getpid()}.tmp")
    try:
        torch.save({"version": CACHE_VERSION, "state": model.state_dict(), "metrics": metrics}, temporary)
        temporary.replace(cache)
    finally:
        temporary.unlink(missing_ok=True)
    return TrainedSurrogate(model, disk, metrics, False, dev)
