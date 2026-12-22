"""Metal and single-thread CPU kernels for screened scalar 3D Mode-B BVPs.

Face grids use (x-, x+, y-, y+, z-, z+) and increasing world-coordinate
axes in the two tangential dimensions. Voxel grids use (z, y, x), and spline
samples use (field, z, y, x).
"""

from __future__ import annotations

from bisect import bisect_left
from ctypes import CDLL, POINTER, Structure, byref, c_char_p, c_float, c_int, c_uint32, c_void_p
from ctypes import create_string_buffer
from dataclasses import dataclass, field as dataclass_field, replace
from functools import lru_cache
from pathlib import Path
import subprocess

import numpy as np
from scipy.linalg import solve_banded


class MetalError(RuntimeError):
    """A native initialization, dispatch, or walk failure."""


class _Spline(Structure):
    _fields_ = [(name, c_uint32) for name in ("nx", "ny", "nz", "fields")]


class _Problem(Structure):
    _fields_ = [
        *((name, c_float) for name in (
            "k", "sigma", "h", "epsilon", "flat_radius", "ell",
            "inner_radius", "outer_radius", "inner_value", "outer_value",
            "frequency_y", "frequency_z",
        )),
        *((name, c_uint32) for name in ("resolution", "domain", "trace", "max_steps", "voxel_res")),
    ]


class _Batch(Structure):
    _fields_ = [(name, c_uint32) for name in (
        "queries", "walks", "walk_offset", "seed_lo", "seed_hi",
        "stream", "cell_offset", "nodes", "triangles", "tiles",
        "tile_walks", "field",
    )]


NODE_DTYPE = np.dtype([("lower", "<f4", 3), ("left", "<i4"), ("upper", "<f4", 3), ("right", "<i4")])
TRIANGLE_DTYPE = np.dtype([("a", "<f4", 3), ("b", "<f4", 3), ("c", "<f4", 3), ("vertices", "<u4", 3)])
POINT_DTYPE = np.dtype([("point", "<f4", 3), ("id", "<u4")])
MESH_QUERY_DTYPE = np.dtype([
    ("point", "<f4", 3), ("limit", "<f4"), ("direction", "<f4", 3),
    ("mode", "<u4"), ("triangle", "<i4"),
])
MESH_HIT_DTYPE = np.dtype([
    ("point", "<f4", 3), ("distance", "<f4"), ("normal", "<f4", 3),
    ("triangle", "<i4"), ("barycentric", "<f4", 3), ("ray_distance", "<f4"),
])
SAMPLE_DTYPE = np.dtype([("y", "<f4"), ("c", "<f4"), ("steps", "<u4"), ("failed", "<u4")])
_MAX_DISPATCH_WALKS = 4 * 1024**2
_UINT32_MAX = 2**32 - 1
_MAX_VOXEL_RES = 1625
_POINT_START, _FACE_START, _VOXEL_START = range(3)

_METAL_DIR = Path(__file__).resolve().parent
_LIB_PATH = _METAL_DIR / "libsculpt3d_metal.dylib"


def ensure_metal_built(*, rebuild: bool = False) -> Path:
    """Compile libsculpt3d_metal.dylib via make if missing or if rebuild=True."""
    if rebuild or not _LIB_PATH.is_file():
        cmd = ["make", "-C", str(_METAL_DIR), "clean", "all"] if rebuild else ["make", "-C", str(_METAL_DIR), "all"]
        subprocess.run(cmd, check=True)
    if not _LIB_PATH.is_file():
        raise MetalError(f"Expected compiled Metal library at {_LIB_PATH}")
    return _LIB_PATH


@lru_cache(maxsize=1)
def _library():
    path = ensure_metal_built()
    try:
        library = CDLL(str(path))
    except OSError as exc:
        raise MetalError(f"Could not load {path}. Build it with `make -C {_METAL_DIR} all`.") from exc
    u32, ptr = c_uint32, c_void_p
    library.sculpt3d_last_error.restype = c_char_p
    library.sculpt3d_device_info.argtypes = [ptr, u32]
    library.sculpt3d_philox.argtypes = [ptr, u32, ptr, c_int]
    library.sculpt3d_lbvh.argtypes = [ptr, u32, ptr, u32, ptr, u32, ptr, c_int]
    library.sculpt3d_contains.argtypes = [ptr, u32, ptr, u32, ptr, u32, ptr, c_int]
    library.sculpt3d_spline.argtypes = [POINTER(_Spline), ptr, u32, ptr, u32, ptr, c_int]
    library.sculpt3d_walks.argtypes = [
        POINTER(_Problem), POINTER(_Batch), ptr, ptr, ptr, ptr, ptr,
        POINTER(_Spline), ptr, u32, ptr, ptr, u32, c_int, c_int,
    ]
    library.sculpt3d_diffwos.argtypes = [POINTER(_Problem), POINTER(_Batch), ptr, ptr, ptr, u32, ptr, ptr, c_int]
    library.sculpt3d_diffwos_vol.argtypes = [
        POINTER(_Problem), POINTER(_Batch), ptr, ptr, ptr, ptr, ptr,
        u32, ptr, ptr, c_int,
    ]
    return library


def _check(status):
    if status:
        raise MetalError(_library().sculpt3d_last_error().decode())


def _cpu(backend):
    if backend not in ("metal", "cpu"):
        raise ValueError("backend must be 'metal' or 'cpu'")
    return int(backend == "cpu")


def _ptr(array):
    return None if array is None else array.ctypes.data


def _integer(value, name, minimum, maximum=_UINT32_MAX):
    if not isinstance(value, (int, np.integer)) or not minimum <= int(value) <= maximum:
        raise ValueError(f"{name} must be an integer in [{minimum}, {maximum}]")
    return int(value)


def metal_device_info():
    """Return the name of the active Metal device after runtime compilation."""
    output = create_string_buffer(256)
    _check(_library().sculpt3d_device_info(output, len(output)))
    return output.value.decode()


def philox_test(counters, keys=(0, 0), *, backend="metal"):
    """Evaluate Philox4x32-10 with the supplied four-word counters and two-word keys."""
    counters = np.atleast_2d(np.asarray(counters, dtype=np.uint32))
    if counters.ndim != 2 or counters.shape[1] != 4 or not len(counters):
        raise ValueError("Expected nonempty Philox counters with shape (N, 4)")
    queries = np.empty((len(counters), 6), dtype=np.uint32)
    queries[:, :4], queries[:, 4:] = counters, keys
    output = np.empty_like(counters, order="C")
    _check(_library().sculpt3d_philox(_ptr(queries), len(queries), _ptr(output), _cpu(backend)))
    return output


def _spread(value):
    value = (value | (value << 16)) & 0x030000FF
    value = (value | (value << 8)) & 0x0300F00F
    value = (value | (value << 4)) & 0x030C30C3
    return (value | (value << 2)) & 0x09249249


def _morton(centers):
    extent = np.ptp(centers, axis=0)
    q = (centers - centers.min(axis=0)) * (1024 / np.where(extent > 0, extent, 1))
    x, y, z = _spread(np.minimum(q, 1023).astype(np.uint32)).T
    return (x << 2) | (y << 1) | z


def _points(points):
    array = np.atleast_2d(np.asarray(points, dtype=np.float32))
    if array.ndim != 2 or array.shape[1] != 3 or not len(array) or not np.isfinite(array).all():
        raise ValueError("Expected nonempty finite points with shape (N, 3)")
    return array


@dataclass(frozen=True)
class LBVH:
    """Linear Morton radix tree with original triangle IDs and vertex indices."""

    nodes: np.ndarray
    triangles: np.ndarray
    vertex_count: int

    @classmethod
    def build(cls, vertices, faces):
        vertices = _points(vertices)
        faces = np.asarray(faces)
        if (
            faces.ndim != 2 or faces.shape[1] != 3 or not len(faces)
            or not np.issubdtype(faces.dtype, np.integer) or faces.min() < 0 or faces.max() >= len(vertices)
        ):
            raise ValueError("Expected indexed triangles with shape (F, 3)")
        _integer(len(vertices), "vertex count", 3, _UINT32_MAX // 3)
        count = _integer(len(faces), "triangle count", 1, 2**30)
        positions = vertices[faces]
        ab, ac = positions[:, 1] - positions[:, 0], positions[:, 2] - positions[:, 0]
        area = np.cross(ab, ac)
        if np.any(np.einsum("ij,ij->i", area, area) <= 0):
            raise ValueError("A mesh triangle is degenerate at FP32 precision")
        triangles = np.empty(count, TRIANGLE_DTYPE)
        triangles["a"], triangles["b"], triangles["c"] = positions.transpose(1, 0, 2)
        triangles["vertices"] = faces
        bits = max(1, (count - 1).bit_length())
        keys = _morton(positions.astype(np.float64).mean(axis=1)).astype(np.uint64) << bits
        keys |= np.arange(count, dtype=np.uint64)
        order = np.argsort(keys)
        sorted_keys = keys[order].tolist()
        lower, upper = positions.min(axis=1), positions.max(axis=1)
        nodes = np.empty(2 * count - 1, NODE_DTYPE)
        next_node = 0

        def build_range(first, last):
            nonlocal next_node
            index = next_node
            next_node += 1
            if first == last:
                triangle = order[first]
                nodes[index] = (lower[triangle], -1 - triangle, upper[triangle], -1)
                return index
            bit = 1 << ((sorted_keys[first] ^ sorted_keys[last]).bit_length() - 1)
            split = bisect_left(sorted_keys, (sorted_keys[last] & -bit), first + 1, last + 1)
            left, right = build_range(first, split - 1), build_range(split, last)
            lo = np.minimum(nodes[left]["lower"], nodes[right]["lower"])
            hi = np.maximum(nodes[left]["upper"], nodes[right]["upper"])
            nodes[index] = (lo, left, hi, right)
            return index

        build_range(0, count - 1)
        nodes.flags.writeable = triangles.flags.writeable = False
        return cls(nodes, triangles, len(vertices))


def lbvh_query(mesh, points, *, mode="closest", directions=None, t_max=np.inf, ell=0.002,
               triangle_ids=-1, backend="metal"):
    """Query closest points, parametric ray hits, or outward-normal ray-clamped offsets."""
    modes = {"closest": 0, "ray": 1, "offset": 2, 0: 0, 1: 1, 2: 2}
    if not isinstance(mesh, LBVH) or mode not in modes:
        raise ValueError("Expected an LBVH and mode 'closest', 'ray' or 'offset'")
    points = _points(points)
    query = np.zeros(len(points), MESH_QUERY_DTYPE)
    query["point"], query["mode"], query["triangle"] = points, modes[mode], -1
    if modes[mode]:
        direction = _points(directions)
        length = np.linalg.norm(direction.astype(np.float64), axis=1)
        if (length == 0).any():
            raise ValueError("Ray directions must be nonzero")
        query["direction"] = direction
    if modes[mode] == 1:
        query["limit"] = t_max
        if np.isnan(query["limit"]).any() or (query["limit"] < 0).any():
            raise ValueError("Ray limits must be nonnegative")
    elif modes[mode] == 2:
        query["limit"], query["triangle"] = ell, triangle_ids
        if (
            not np.isfinite(query["limit"]).all() or (query["limit"] <= 0).any()
            or (np.abs(points) >= 0.5).any() or (query["triangle"] < -1).any()
            or (query["triangle"] >= len(mesh.triangles)).any()
        ):
            raise ValueError("Offsets require interior points, positive lengths and valid triangle IDs")
        query["direction"] = direction / length[:, None]
    output = np.empty(len(query), MESH_HIT_DTYPE)
    _check(_library().sculpt3d_lbvh(
        _ptr(mesh.nodes), len(mesh.nodes), _ptr(mesh.triangles), len(mesh.triangles),
        _ptr(query), len(query), _ptr(output), _cpu(backend),
    ))
    for field in ("distance", "ray_distance"):
        output[field][output[field] == np.finfo(np.float32).max] = np.inf
    return output


def _prefilter(values, axis):
    """Solve the cardinal cubic interpolation system with not-a-knot ends."""
    samples = np.moveaxis(values, axis, 0)
    n = samples.shape[0]
    coeff = np.empty((n + 2, *samples.shape[1:]), dtype=np.float64)
    coeff[2] = (8 * samples[1] - samples[0] - samples[2]) / 6
    coeff[-3] = (8 * samples[-2] - samples[-1] - samples[-3]) / 6
    if n > 4:
        band = np.ones((3, n - 4))
        band[1] = 4
        rhs = np.asfortranarray(6 * samples[2:-2].reshape(n - 4, -1))
        rhs[0] -= coeff[2].ravel()
        rhs[-1] -= coeff[-3].ravel()
        coeff[3:-3] = solve_banded((1, 1), band, rhs, overwrite_b=True, check_finite=False).reshape(coeff[3:-3].shape)
    for c, v in ((coeff, samples), (coeff[::-1], samples[::-1])):
        c[1] = 6 * v[1] - 4 * c[2] - c[3]
        c[0] = 6 * v[0] - 4 * c[1] - c[2]
    return np.moveaxis(coeff, 0, axis)


@dataclass(frozen=True)
class BSpline3D:
    """Planar FP32 tensor-product cubic B-spline lift on [-0.5, 0.5]^3."""

    sample_shape: tuple[int, int, int]
    fields: int
    coefficients: np.ndarray

    @classmethod
    def from_samples(cls, values):
        values = np.asarray(values, dtype=np.float64)
        if values.ndim == 3:
            values = values[None]
        if (
            values.ndim != 4 or values.shape[0] not in (1, 2) or min(values.shape[1:]) < 4
            or max(values.shape[1:]) > 2048 or not np.isfinite(values).all()
        ):
            raise ValueError("Expected finite samples with shape (z, y, x) or (fields, z, y, x)")
        level = values[:, *(n // 2 for n in values.shape[1:])]
        coefficients = values - level[:, None, None, None]
        for axis in (3, 2, 1):
            coefficients = _prefilter(coefficients, axis)
        packed = np.empty(coefficients.size + len(values), dtype=np.float32)
        packed[:-len(values)], packed[-len(values):] = coefficients.ravel(), level
        if not np.isfinite(packed).all():
            raise ValueError("Spline coefficients must be representable in FP32")
        packed.flags.writeable = False
        return cls(values.shape[1:], len(values), packed)

    def _native(self):
        nz, ny, nx = self.sample_shape
        return _Spline(nx, ny, nz, self.fields)


def _point_buffer(points, query_ids=None):
    points = _points(points)
    if query_ids is None:
        query_ids = np.arange(len(points), dtype=np.uint32)
    else:
        query_ids = np.asarray(query_ids)
        if (
            query_ids.shape != (len(points),) or not np.issubdtype(query_ids.dtype, np.integer)
            or query_ids.min() < 0 or query_ids.max() > _UINT32_MAX or np.unique(query_ids).size != len(points)
        ):
            raise ValueError("Query IDs must be distinct uint32 integers")
    output = np.empty(len(points), POINT_DTYPE)
    output["point"], output["id"] = points, query_ids
    return output


def mesh_contains(mesh, points, *, backend="metal"):
    """Classify points against a watertight LBVH mesh with an all-hit parity ray."""
    if not isinstance(mesh, LBVH):
        raise TypeError("mesh must be an LBVH")
    points = _point_buffer(points)
    output = np.empty(len(points), dtype=np.uint32)
    _check(_library().sculpt3d_contains(
        _ptr(mesh.nodes), len(mesh.nodes), _ptr(mesh.triangles), len(mesh.triangles),
        _ptr(points), len(points), _ptr(output), _cpu(backend),
    ))
    return output.astype(bool)


def spline3d_eval(spline, points, *, backend="metal"):
    """Return (point, field, [value, dx, dy, dz, Laplacian])."""
    points = _point_buffer(points)
    if np.abs(points["point"]).max() > 0.5:
        raise ValueError("Spline evaluation points must lie in the box")
    output = np.empty((len(points), spline.fields, 5), dtype=np.float32)
    _check(_library().sculpt3d_spline(
        byref(spline._native()), _ptr(spline.coefficients), spline.coefficients.size,
        _ptr(points), len(points), _ptr(output), _cpu(backend),
    ))
    return output


@dataclass(frozen=True)
class WalkProblem:
    """Uniform screened PDE, with a Robin box or a concentric Dirichlet sphere."""

    k: float = 1.0
    sigma: float = 10.0
    h: float = 6.0
    resolution: int = 24
    epsilon: float = 2e-6
    flat_radius: float = 0.032
    ell: float = 0.002
    max_steps: int = 4096
    domain: str = "box"
    inner_radius: float = 0.22
    outer_radius: float = 0.50
    inner_value: float = 1.0
    outer_value: float = 0.0
    trace: str = "constant"
    frequency_y: float = 0.6
    frequency_z: float = 0.8
    f_vol_grid: np.ndarray | None = dataclass_field(default=None, repr=False, compare=False)

    def _native(self, *, voxel_res=0):
        d = {"box": 0, "sphere": 1}
        t = {"constant": 0, "radial": 1, "exponential": 2}
        values = [getattr(self, name) for name, _ in _Problem._fields_[:12]]
        if (
            self.domain not in d or self.trace not in t or not np.isfinite(np.float32(values)).all()
            or not (self.k > 0 and self.sigma >= 0 and self.h > 0 and self.ell > 0
                    and 0 < self.epsilon < self.flat_radius <= 1)
            or (self.domain == "sphere" and not 0 < self.inner_radius < self.outer_radius <= 0.5)
        ):
            raise ValueError("Invalid material, domain, boundary trace or walk parameters")
        return _Problem(
            *values, _integer(self.resolution, "face resolution", 1, 8192), d[self.domain],
            t[self.trace], _integer(self.max_steps, "max_steps", 1, _UINT32_MAX // 256 - 1),
            _integer(voxel_res, "voxel resolution", 0, _MAX_VOXEL_RES),
        )


@dataclass(frozen=True)
class WalkStats:
    """Per-query sufficient statistics for fitting and evaluating a control variate."""

    n: int
    sums: np.ndarray

    @property
    def mean_y(self):
        return self.sums[:, 0] / self.n

    @property
    def mean_c(self):
        return self.sums[:, 1] / self.n

    @property
    def var_y(self):
        return np.maximum(0, self.sums[:, 2] - self.n * self.mean_y**2) / max(1, self.n - 1)

    @property
    def var_c(self):
        return np.maximum(0, self.sums[:, 3] - self.n * self.mean_c**2) / max(1, self.n - 1)

    @property
    def cov_yc(self):
        return (self.sums[:, 4] - self.n * self.mean_y * self.mean_c) / max(1, self.n - 1)

    def mean(self, beta=0):
        return self.mean_y - beta * self.mean_c

    def variance(self, beta=0):
        return np.maximum(0, self.var_y + beta**2 * self.var_c - 2 * beta * self.cov_yc)


def _batch(mesh, queries, walks, seed, stream, walk_offset, cell_offset, field):
    seed = _integer(seed, "seed", 0, 2**64 - 1)
    return _Batch(
        queries, walks, walk_offset, seed & _UINT32_MAX, seed >> 32,
        _integer(stream, "stream", 0, _UINT32_MAX // 8), cell_offset,
        0 if mesh is None else len(mesh.nodes), 0 if mesh is None else len(mesh.triangles), 0, 0, field,
    )


def _face_grid(grid, resolution=None):
    grid = np.ascontiguousarray(grid, dtype=np.float32)
    if (
        grid.ndim != 3 or grid.shape[0] != 6 or grid.shape[1] != grid.shape[2] or grid.shape[1] < 1
        or (resolution is not None and grid.shape[1] != resolution) or not np.isfinite(grid).all()
    ):
        raise ValueError("Expected a finite face grid with shape (6, M, M) matching the problem resolution")
    return grid


def _volume_grid(grid):
    grid = np.ascontiguousarray(grid, dtype=np.float32)
    if (
        grid.ndim != 3 or len(set(grid.shape)) != 1 or not 1 <= grid.shape[0] <= _MAX_VOXEL_RES
        or not np.isfinite(grid).all()
    ):
        raise ValueError("Expected a finite volume source grid with shape (G, G, G)")
    return grid


def _voxel_ids(indices, resolution):
    ids = np.asarray(indices)
    if not np.issubdtype(ids.dtype, np.integer) or not ids.size:
        raise ValueError("Supply nonempty integer voxel indices")
    if ids.ndim == 2 and ids.shape[1] == 3 and ids.min() >= 0 and ids.max() < resolution:
        iz, iy, ix = ids.astype(np.uint32, copy=False).T
        ids = (iz * resolution + iy) * resolution + ix
    if ids.ndim != 1 or ids.min() < 0 or ids.max() >= resolution**3 or np.unique(ids).size != len(ids):
        raise ValueError("Voxel indices must be distinct valid (z, y, x) coordinates or flat IDs")
    return np.ascontiguousarray(ids, dtype=np.uint32)


def _voxel_values(values, ids, resolution, name, *, dtype=np.float32):
    values = np.asarray(values, dtype=dtype)
    if values.shape == (resolution,) * 3:
        values = values.reshape(-1)[ids]
    if values.shape != (len(ids),) or not np.isfinite(values).all():
        raise ValueError(f"{name} must supply finite values per selected voxel or on a (G, G, G) grid")
    return np.ascontiguousarray(values)


def _walks(problem, mesh, points, grid, spline, field, walks, seed, stream, walk_offset, weighted, raw, backend,
           *, start_mode=_POINT_START, cell_offset=0, cell_count=None, voxel_res=0, f_vol_grid=None):
    if f_vol_grid is not None:
        if problem.domain != "box":
            raise ValueError("Volume source grids require the box domain")
        f_vol_grid = _volume_grid(f_vol_grid)
        voxel_res = f_vol_grid.shape[0]
    p = problem._native(voxel_res=voxel_res)
    walks = _integer(walks, "walks", 1, _MAX_DISPATCH_WALKS)
    walk_offset = _integer(walk_offset, "walk_offset", 0, _UINT32_MAX - walks + 1)
    cpu = _cpu(backend)
    if mesh is None:
        if problem.domain == "box":
            raise ValueError("The Robin box requires a Dirichlet mesh")
        nodes = triangles = None
    elif isinstance(mesh, LBVH):
        nodes, triangles = mesh.nodes, mesh.triangles
    else:
        raise TypeError("mesh must be an LBVH")
    if grid is not None:
        if problem.domain != "box":
            raise ValueError("Robin face grids require the box domain")
        grid = _face_grid(grid, problem.resolution)
    if spline is None:
        s = coeff = None
        field = 0
    else:
        s, coeff = spline._native(), spline.coefficients
        field = _integer(field, "spline field", 0, spline.fields - 1)
    total = 6 * problem.resolution**2
    if points is None:
        cell_offset = _integer(cell_offset, "cell_offset", 0, total - 1)
        queries = total - cell_offset if cell_count is None else _integer(cell_count, "cell_count", 1, total - cell_offset)
    else:
        queries = len(points)
    output = np.empty((queries, walks), SAMPLE_DTYPE) if raw else np.empty((queries, 7), np.float64)
    chunk = max(1, _MAX_DISPATCH_WALKS // walks)
    for first in range(0, queries, chunk):
        last = min(queries, first + chunk)
        batch = _batch(mesh, last - first, walks, seed, stream, walk_offset, cell_offset + first, field)
        query = None if points is None else points[first:last]
        dest = _ptr(output[first:last])
        _check(_library().sculpt3d_walks(
            byref(p), byref(batch), _ptr(query), _ptr(nodes), _ptr(triangles), _ptr(grid),
            _ptr(f_vol_grid), None if s is None else byref(s), _ptr(coeff),
            0 if coeff is None else coeff.size, None if raw else dest, dest if raw else None,
            start_mode, weighted, cpu,
        ))
    failures = int(output["failed"].sum()) if raw else int(output[:, 6].sum())
    if failures:
        raise MetalError(f"{failures} walks exceeded max_steps={problem.max_steps} or encountered an invalid step")
    finite = np.isfinite(output["y"]).all() and np.isfinite(output["c"]).all() if raw else np.isfinite(output).all()
    if not finite:
        raise MetalError("Walk values or their moments exceed the FP32 range")
    return output if raw else WalkStats(walks, output)


def box_primal_walks(problem, mesh, walks, *, seed=0, stream=1, walk_offset=0, spline=None, field=0,
                     robin_grid=None, weighted=False, raw=False, backend="metal", cell_offset=0,
                     cell_count=None, cell_indices=None):
    """Sample all or a selected subset of jittered, exact-area box-face cells."""
    query = None
    if cell_indices is not None:
        ids = np.asarray(cell_indices)
        if (
            cell_offset or cell_count is not None or ids.ndim != 1 or not len(ids)
            or not np.issubdtype(ids.dtype, np.integer)
            or ids.min() < 0 or ids.max() >= 6 * problem.resolution**2
        ):
            raise ValueError("Select a contiguous range or explicit valid box cell IDs")
        query = _point_buffer(np.zeros((len(ids), 3), dtype=np.float32), ids)
    return _walks(
        problem, mesh, query, robin_grid, spline, field, walks, seed, stream, walk_offset, weighted,
        raw, backend, start_mode=_FACE_START, cell_offset=cell_offset, cell_count=cell_count,
    )


def vol_primal_walks(problem, mesh, voxel_indices, N_walks, *, voxel_res=32, spline=None, field=0, seed=0,
                     stream=1, walk_offset=0, raw=False, backend="metal"):
    """Sample uniform starts in selected voxels and extend the primal by one inside the solid."""
    if problem.domain != "box" or problem.trace != "constant" or problem.inner_value != 1:
        raise ValueError("Voxel primal walks require a box and the mesh trace u=1")
    voxel_res = _integer(voxel_res, "voxel resolution", 1, _MAX_VOXEL_RES)
    ids = _voxel_ids(voxel_indices, voxel_res)
    query = np.zeros(len(ids), POINT_DTYPE)
    query["id"] = ids
    return _walks(
        problem, mesh, query, None, spline, field, N_walks, seed, stream, walk_offset, False,
        raw, backend, start_mode=_VOXEL_START, voxel_res=voxel_res,
    )


def walk_points(problem, points, walks, *, mesh=None, robin_grid=None, spline=None, field=0, seed=0,
                stream=0, walk_offset=0, query_ids=None, weighted=False, raw=False, backend="metal",
                f_vol_grid=None):
    """Evaluate fixed starts, including analytical sphere and manufactured traces."""
    query = _point_buffer(points, query_ids)
    if problem.domain == "sphere":
        r = np.linalg.norm(query["point"], axis=1)
        if np.any(r > problem.outer_radius + problem.epsilon) or (mesh is None and np.any(r < problem.inner_radius - problem.epsilon)):
            raise ValueError("Sphere starts must be in the shell")
        if mesh is not None and max(np.linalg.norm(mesh.triangles[v], axis=1).max() for v in ("a", "b", "c")) >= problem.outer_radius:
            raise ValueError("A sphere test mesh must be strictly inside the outer sphere")
    elif np.abs(query["point"]).max() > 0.5:
        raise ValueError("Walk starts must be in the box")
    source = problem.f_vol_grid if f_vol_grid is None else f_vol_grid
    return _walks(
        problem, mesh, query, robin_grid, spline, field, walks, seed, stream, walk_offset,
        weighted, raw, backend, f_vol_grid=source,
    )


def surface_normal_deriv_walks(problem, mesh, points, normals, ell_eff, walks, *, mode="primal", e_box_grid=None,
                               spline=None, field=0, seed=0, stream=None, walk_offset=0, query_ids=None,
                               weighted=False, raw=False, backend="metal", f_vol_grid=None):
    """Return walk pairs or moments at s + ell_eff n for the selected channel."""
    adjoint = mode == "adjoint"
    source = problem.f_vol_grid if f_vol_grid is None else f_vol_grid
    if mode not in ("primal", "adjoint") or (adjoint and e_box_grid is None and source is None):
        raise ValueError("Select primal, or supply a box or volume source for the adjoint channel")
    points, normal = _points(points), _points(normals)
    length = np.asarray(ell_eff, dtype=np.float32)
    if (
        normal.shape != points.shape or length.shape not in ((), (len(points),))
        or not np.isfinite(length).all() or np.any(length <= 0)
    ):
        raise ValueError("Supply matching points, normals and finite positive offsets")
    plus = points + length[..., None] * normal
    return walk_points(
        replace(problem, inner_value=0.0 if adjoint else 1.0, f_vol_grid=None), plus, walks, mesh=mesh,
        robin_grid=e_box_grid if adjoint else None, spline=spline, field=field, seed=seed,
        stream=(2 if adjoint else 3) if stream is None else stream, walk_offset=walk_offset,
        query_ids=query_ids, weighted=weighted, raw=raw, backend=backend,
        f_vol_grid=source if adjoint else None,
    )


def diffwos_walk_splat(problem, mesh, reference, walks, *, seed=0, stream=4, backend="metal"):
    """Return per-cell hit counts and the leave-one-out gradient from native splats."""
    reference = _face_grid(reference, problem.resolution)
    counts, gradient = _diffwos_splat(problem._native(), mesh, reference.ravel(), walks, seed, stream, backend)
    return counts.reshape(reference.shape), gradient


def diffwos_vol_splat(problem, mesh, voxel_indices, w_vol, u_ref_vol, N_wos_vol, *, voxel_res=32,
                      seed=0, stream=5, backend="metal"):
    """Return sums of voxel primal payoffs and the weighted leave-one-out vertex gradient."""
    voxel_res = _integer(voxel_res, "voxel resolution", 1, _MAX_VOXEL_RES)
    ids = _voxel_ids(voxel_indices, voxel_res)
    reference = _voxel_values(u_ref_vol, ids, voxel_res, "u_ref_vol")
    weights = _voxel_values(w_vol, ids, voxel_res, "w_vol")
    if np.any(weights < 0):
        raise ValueError("Voxel weights must be nonnegative")
    return _diffwos_splat(
        problem._native(voxel_res=voxel_res), mesh, reference, N_wos_vol,
        seed, stream, backend, ids=ids, weights=weights,
    )


def _diffwos_splat(problem, mesh, reference, walks, seed, stream, backend, *, ids=None, weights=None):
    cpu = _cpu(backend)
    walks = _integer(walks, "walks", 2, _MAX_DISPATCH_WALKS)
    if not isinstance(mesh, LBVH):
        raise TypeError("mesh must be an LBVH")
    counts = np.empty(reference.size, np.uint32)
    gradient = np.zeros((mesh.vertex_count, 3), np.float64)
    partial = np.empty_like(gradient)
    chunk = max(1, _MAX_DISPATCH_WALKS // walks)
    for first in range(0, len(counts), chunk):
        last = min(len(counts), first + chunk)
        batch = _batch(mesh, last - first, walks, seed, stream, 0, first, 0)
        start = (byref(problem), byref(batch), _ptr(mesh.nodes), _ptr(mesh.triangles))
        end = (_ptr(reference[first:last]), mesh.vertex_count, _ptr(counts[first:last]), _ptr(partial), cpu)
        if ids is None:
            _check(_library().sculpt3d_diffwos(*start, *end))
        else:
            _check(_library().sculpt3d_diffwos_vol(*start, _ptr(ids[first:last]), _ptr(weights[first:last]), *end))
        gradient += partial
    return counts, gradient
