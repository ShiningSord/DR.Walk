"""Piecewise-exact mesh SDF with a Metal projection and its PyTorch adjoint."""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import torch

from .metal.backend import LBVH, _morton, lbvh_query
from .physics import G, HERE, grid_points


@lru_cache(maxsize=8)
def _grid(size, dtype):
    return grid_points(size, dtype=dtype)


@lru_cache(maxsize=8)
def _point_tensor(size, device, dtype):
    return torch.as_tensor(_grid(size, dtype), device=device)


@lru_cache(maxsize=1)
def _shader():
    if not torch.backends.mps.is_available() or not hasattr(torch.mps, "compile_shader"):
        raise RuntimeError(
            "MPS differentiable SDF shader requires Apple Silicon macOS with PyTorch MPS "
            "`torch.mps.compile_shader` (PyTorch >= 2.8). Pass CPU tensors for exact CPU projection fallback."
        )
    return torch.mps.compile_shader((HERE / "diff_sdf.metal").read_text(encoding="utf-8"))


def _bounds(triangles):
    """Build a balanced Morton hierarchy with four faces per leaf."""
    order = np.argsort(_morton(triangles.mean(axis=1)), kind="stable")
    triangles = triangles[order]
    count = len(triangles)
    leaves = 1 << max(0, ((count + 3) // 4 - 1).bit_length())
    bounds = np.zeros((2 * leaves, 2, 4), dtype=np.float32)
    lower, upper = bounds[:, 0, :3], bounds[:, 1, :3]
    blocks = np.arange(0, count, 4)
    lower[leaves:] = np.inf
    upper[leaves:] = -np.inf
    lower[leaves:leaves + len(blocks)] = np.minimum.reduceat(triangles.min(axis=1), blocks, axis=0)
    upper[leaves:leaves + len(blocks)] = np.maximum.reduceat(triangles.max(axis=1), blocks, axis=0)
    first = leaves
    while first > 1:
        lower[first // 2:first] = np.minimum(lower[first:2 * first:2], lower[first + 1:2 * first:2])
        upper[first // 2:first] = np.maximum(upper[first:2 * first:2], upper[first + 1:2 * first:2])
        first //= 2
    padded = np.zeros((count, 3, 4), dtype=np.float32)
    padded[:, :, :3] = triangles
    return order, padded, bounds, leaves


def _orientation(triangles):
    a, b, c = (triangles.astype(np.float64) - triangles[0, 0]).transpose(1, 0, 2)
    return -1.0 if np.einsum("ij,ij->", a, np.cross(b, c)) < 0 else 1.0


def _active(points, triangles):
    lo, hi = triangles.min(axis=(0, 1)), triangles.max(axis=(0, 1))
    return np.flatnonzero(np.all((lo <= points) & (points <= hi), axis=1)).astype(np.int32)


def _solid_angle_cpu(points, triangles, orientation):
    result = np.zeros(len(points), dtype=points.dtype)
    active = _active(points, triangles)
    for first in range(0, len(active), 64):
        ids = active[first:first + 64]
        a, b, c = (triangles[None] - points[ids, None, None]).transpose(2, 0, 1, 3)
        la, lb, lc = (np.linalg.norm(vec, axis=-1) for vec in (a, b, c))
        dot = lambda x, y: np.einsum("qfi,qfi->qf", x, y)
        numerator = dot(a, np.cross(b - a, c - a))
        denominator = la * lb * lc + dot(a, b) * lc + dot(b, c) * la + dot(c, a) * lb
        result[ids] = orientation * np.arctan2(numerator, denominator).sum(axis=-1) / (2 * np.pi)
    return result


def _mps_projection(vertices, faces, points, host_points):
    triangles = vertices.detach().cpu().numpy()[faces]
    area = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    if not np.isfinite(triangles).all() or np.any(np.einsum("ij,ij->i", area, area) == 0):
        raise ValueError("Triangles must be finite and nondegenerate")
    orientation = _orientation(triangles)
    active = _active(host_points, triangles)
    order, padded, bounds, leaves = _bounds(triangles)
    device = vertices.device
    triangles_gpu = torch.as_tensor(padded, device=device)
    bounds_gpu = torch.as_tensor(bounds, device=device)
    ids = torch.empty((len(points), 3), device=device, dtype=torch.int32)
    weights = torch.empty((len(points), 4), device=device, dtype=vertices.dtype)
    direction = torch.empty_like(weights)
    face_vertices = torch.as_tensor(faces[order], dtype=torch.int32, device=device)
    library = _shader()
    library.closest(
        points, triangles_gpu, bounds_gpu, ids, weights, direction,
        leaves, len(faces), orientation, face_vertices, threads=len(points),
    )
    if active.size:
        library.winding(
            points, triangles_gpu, torch.as_tensor(active, device=device), weights, len(faces), orientation,
            direction, threads=32 * len(active), group_size=128,
        )
    return weights[:, 3].contiguous(), ids, weights, direction


def _cpu_projection(vertices, faces, points):
    v = vertices.detach().numpy()
    p = points.detach().numpy()
    triangles = v[faces]
    hit = lbvh_query(LBVH.build(v, faces), p, backend="cpu")
    orientation = _orientation(triangles)
    omega = _solid_angle_cpu(p, triangles, orientation)
    sign = 1 - 2 * np.clip(omega, 0, 1)
    delta = p - hit["point"]
    distance = np.linalg.norm(delta, axis=1)
    normal = np.divide(delta, distance[:, None], out=np.zeros_like(delta), where=distance[:, None] > 0) * sign[:, None]
    normal[distance < 1e-8] = orientation * hit["normal"][distance < 1e-8]
    return (
        torch.as_tensor(hit["distance"] * sign),
        torch.as_tensor(faces[hit["triangle"]].copy()),
        torch.as_tensor(hit["barycentric"].copy()).to(vertices),
        torch.as_tensor(normal),
    )


class _SignedDistance(torch.autograd.Function):
    @staticmethod
    def forward(ctx, vertices, faces, points, host_points):
        if vertices.device.type == "mps":
            signed, ids, bary, normal = _mps_projection(vertices, faces, points, host_points)
        else:
            signed, ids, bary, normal = _cpu_projection(vertices, faces, points)
        ctx.save_for_backward(ids, bary, normal)
        ctx.vertex_count = len(vertices)
        return signed

    @staticmethod
    def backward(ctx, gradient):
        ids, bary, normal = ctx.saved_tensors
        result = gradient.new_zeros((ctx.vertex_count, 3))
        if gradient.device.type == "mps" and not torch.is_grad_enabled():
            needs_points = ctx.needs_input_grad[2]
            point_gradient = gradient.new_empty((len(gradient), 3) if needs_points else (1,))
            _shader().scatter_vertex_adjoint(
                gradient.contiguous(), ids, bary, normal, result, point_gradient,
                int(needs_points), threads=len(gradient),
            )
            return result, None, point_gradient if needs_points else None, None
        point_gradient = gradient[:, None] * normal[:, :3]
        contributions = -bary[:, :3, None] * point_gradient[:, None, :]
        result.index_add_(0, ids.reshape(-1), contributions.reshape(-1, 3))
        return result, None, point_gradient, None


def diff_sdf(vertices, faces, *, size=G, points=None):
    """Return signed Euclidean distance on the inclusive grid or custom query points."""
    if vertices.ndim != 2 or vertices.shape[1] != 3 or vertices.dtype != torch.float32:
        raise ValueError("Expected float32 vertices with shape (V, 3)")
    if vertices.device.type not in ("mps", "cpu"):
        raise ValueError("Use a CPU or Apple MPS tensor")
    if isinstance(faces, torch.Tensor):
        faces = faces.detach().cpu().numpy()
    faces = np.asarray(faces)
    if (
        faces.ndim != 2 or faces.shape[1] != 3 or not len(faces) or not np.issubdtype(faces.dtype, np.integer)
        or faces.min() < 0 or faces.max() >= len(vertices)
    ):
        raise ValueError("Expected valid triangle indices with shape (F, 3)")
    if points is None:
        host = _grid(size, np.float32)
        samples = _point_tensor(size, vertices.device, np.float32)
        return _SignedDistance.apply(vertices, faces, samples, host).reshape(size, size, size)
    samples = torch.as_tensor(points, dtype=vertices.dtype, device=vertices.device).contiguous()
    if samples.ndim != 2 or samples.shape[1] != 3 or not len(samples):
        raise ValueError("Expected query points with shape (N, 3)")
    return _SignedDistance.apply(vertices, faces, samples, samples.detach().cpu().numpy())
