"""Python ctypes wrapper and LBVH builder for the 3D Moving-Robin Metal engine."""

from __future__ import annotations

from bisect import bisect_left
from ctypes import (
    CDLL,
    POINTER,
    Structure,
    byref,
    c_char_p,
    c_float,
    c_int,
    c_uint32,
    c_void_p,
    create_string_buffer,
    sizeof,
)
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path
import subprocess
import time

import numpy as np
from scipy.linalg import solve_banded

from ..scene import RobinCowScene


class MetalError(RuntimeError):
    """A native initialization, Metal runtime compilation, or dispatch error."""


R3_DOMAIN_BOX = 0
R3_DOMAIN_SPHERE = 1
R3_START_POINTS = 0
R3_START_BOX_FACES = 1

_UINT32_MAX = 2**32 - 1


class _Problem(Structure):
    _fields_ = [
        ("box_lo", c_float * 3),
        ("box_hi", c_float * 3),
        ("z_int", c_float),
        ("k1", c_float),
        ("k2", c_float),
        ("sigma_tilde", c_float),
        ("cyl_cx", c_float),
        ("cyl_cy", c_float),
        ("cyl_r", c_float),
        ("cyl_z_lo", c_float),
        ("cyl_z_hi", c_float),
        ("q_cyl", c_float),
        ("h_cow", c_float),
        ("u_cow", c_float),
        ("beta_box", c_float),
        ("outer_value", c_float),
        ("inner_radius", c_float),
        ("outer_radius", c_float),
        ("eps_box", c_float),
        ("eps_int", c_float),
        ("eps_inner", c_float),
        ("flat_radius_box", c_float),
        ("flat_radius_cow", c_float),
        ("rr_threshold", c_float),
        ("domain", c_uint32),
        ("has_interface", c_uint32),
        ("has_inner_sphere", c_uint32),
        ("max_steps", c_uint32),
        ("face_res_u", c_uint32),
        ("face_res_v", c_uint32),
    ]


class _Batch(Structure):
    _fields_ = [
        (name, c_uint32)
        for name in (
            "queries",
            "walks",
            "walk_offset",
            "seed_lo",
            "seed_hi",
            "stream",
            "cell_offset",
            "nodes",
            "triangles",
            "tiles",
            "tile_walks",
            "start_mode",
        )
    ]


class _Spline2(Structure):
    _fields_ = [
        ("x_lo", c_float),
        ("x_hi", c_float),
        ("y_lo", c_float),
        ("y_hi", c_float),
        ("z_lo", c_float * 2),
        ("z_hi", c_float * 2),
        ("nx", c_uint32),
        ("ny", c_uint32),
        ("nz", c_uint32 * 2),
        ("offset", c_uint32 * 2),
        ("level", c_float),
        ("pad", c_uint32),
    ]


NODE_DTYPE = np.dtype(
    [("lower", "<f4", 3), ("left", "<i4"), ("upper", "<f4", 3), ("right", "<i4")]
)
TRIANGLE_DTYPE = np.dtype(
    [
        ("a", "<f4", 3),
        ("b", "<f4", 3),
        ("c", "<f4", 3),
        ("n", "<f4", 3),
        ("adjacent", "<i4", 3),
        ("pad", "<u4"),
    ]
)
POINT_DTYPE = np.dtype([("point", "<f4", 3), ("id", "<u4")])
STENCIL_DTYPE = np.dtype(
    [("points", "<f4", (4, 3)), ("weights", "<f4", 4), ("count", "<u4"), ("id", "<u4")]
)
RAY_QUERY_DTYPE = np.dtype(
    [("origin", "<f4", 3), ("limit", "<f4"), ("direction", "<f4", 3), ("ignore_tri", "<i4")]
)

assert sizeof(_Problem) == 136, f"Unexpected _Problem size: {sizeof(_Problem)}"
assert sizeof(_Batch) == 48, f"Unexpected _Batch size: {sizeof(_Batch)}"
assert sizeof(_Spline2) == 64, f"Unexpected _Spline2 size: {sizeof(_Spline2)}"
assert NODE_DTYPE.itemsize == 32
assert TRIANGLE_DTYPE.itemsize == 64
assert POINT_DTYPE.itemsize == 16
assert STENCIL_DTYPE.itemsize == 72
assert RAY_QUERY_DTYPE.itemsize == 32


def ensure_metal_built() -> Path:
    """Ensure librobin3d_metal.dylib is built, compiling via make if absent."""
    path = Path(__file__).with_name("librobin3d_metal.dylib")
    if not path.exists():
        subprocess.run(["make", "-C", str(path.parent), "all"], check=True)
    return path


@lru_cache(maxsize=1)
def _library() -> CDLL:
    path = ensure_metal_built()
    try:
        lib = CDLL(str(path))
    except OSError as exc:
        raise MetalError(f"Could not load {path}. Build it with make -C {path.parent}.") from exc
    u32, ptr = c_uint32, c_void_p
    lib.robin3d_last_error.restype = c_char_p
    lib.robin3d_device_info.argtypes = [ptr, u32]
    lib.robin3d_philox.argtypes = [ptr, u32, ptr, c_int]
    lib.robin3d_contains.argtypes = [ptr, u32, ptr, u32, ptr, u32, ptr, c_int]
    lib.robin3d_ray_dist.argtypes = [ptr, u32, ptr, u32, ptr, u32, ptr, c_int]
    lib.robin3d_walks.argtypes = [
        POINTER(_Problem),
        POINTER(_Batch),
        ptr,
        ptr,
        ptr,
        ptr,
        ptr,
        c_int,
    ]
    lib.robin3d_stencil_walks.argtypes = [
        POINTER(_Problem),
        POINTER(_Batch),
        ptr,
        ptr,
        ptr,
        ptr,
        ptr,
        c_int,
    ]
    lib.robin3d_spline_eval.argtypes = [POINTER(_Spline2), ptr, u32, ptr, ptr, u32, ptr, c_int]
    lib.robin3d_signed_dist.argtypes = [ptr, u32, ptr, u32, ptr, u32, ptr, c_int]
    lib.robin3d_cv_walks.argtypes = [
        POINTER(_Problem),
        POINTER(_Batch),
        ptr,
        ptr,
        ptr,
        ptr,
        POINTER(_Spline2),
        ptr,
        u32,
        ptr,
        c_int,
    ]
    lib.robin3d_cv_stencil_walks.argtypes = [
        POINTER(_Problem),
        POINTER(_Batch),
        ptr,
        ptr,
        ptr,
        ptr,
        POINTER(_Spline2),
        ptr,
        u32,
        ptr,
        c_int,
    ]
    return lib


def _check(status: int) -> None:
    if status:
        err = _library().robin3d_last_error()
        raise MetalError(err.decode("utf-8") if err else "Unknown Metal error")


def _cpu_flag(backend: str) -> int:
    if backend not in ("metal", "cpu"):
        raise ValueError("backend must be 'metal' or 'cpu'")
    return 1 if backend == "cpu" else 0


def _ptr(arr: np.ndarray | None) -> int | None:
    return None if arr is None else arr.ctypes.data


def _points(points: np.ndarray) -> np.ndarray:
    arr = np.atleast_2d(np.ascontiguousarray(points, dtype=np.float32))
    if arr.ndim != 2 or arr.shape[1] != 3 or not len(arr) or not np.isfinite(arr).all():
        raise ValueError("Expected nonempty finite points with shape (N, 3)")
    return arr


def _point_buffer(points: np.ndarray, query_ids: np.ndarray | None = None) -> np.ndarray:
    pts = _points(points)
    if query_ids is None:
        ids = np.arange(len(pts), dtype=np.uint32)
    else:
        ids = np.asarray(query_ids)
        if (
            ids.shape != (len(pts),)
            or not np.issubdtype(ids.dtype, np.integer)
            or ids.min() < 0
            or ids.max() > _UINT32_MAX
        ):
            raise ValueError("query_ids must be uint32 integers matching points length")
        ids = ids.astype(np.uint32, copy=False)
    buf = np.empty(len(pts), dtype=POINT_DTYPE)
    buf["point"] = pts
    buf["id"] = ids
    return buf


def metal_device_info() -> str:
    """Return the active Metal GPU device name after runtime MSL compilation."""
    out = create_string_buffer(256)
    _check(_library().robin3d_device_info(out, len(out)))
    return out.value.decode("utf-8")


def philox_test(counters: np.ndarray, keys: tuple[int, int] = (0, 0), *, backend: str = "metal") -> np.ndarray:
    """Evaluate Philox4x32-10 for (N, 4) uint32 counters and a 2-word key."""
    c = np.atleast_2d(np.asarray(counters, dtype=np.uint32))
    if c.ndim != 2 or c.shape[1] != 4 or not len(c):
        raise ValueError("Expected nonempty Philox counters with shape (N, 4)")
    queries = np.empty((len(c), 6), dtype=np.uint32)
    queries[:, :4] = c
    queries[:, 4] = np.uint32(keys[0])
    queries[:, 5] = np.uint32(keys[1])
    output = np.empty_like(c, order="C")
    _check(_library().robin3d_philox(_ptr(queries), len(queries), _ptr(output), _cpu_flag(backend)))
    return output


def _spread_bits(v: np.ndarray) -> np.ndarray:
    v = (v | (v << 16)) & np.uint32(0x030000FF)
    v = (v | (v << 8)) & np.uint32(0x0300F00F)
    v = (v | (v << 4)) & np.uint32(0x030C30C3)
    return (v | (v << 2)) & np.uint32(0x09249249)


def _morton_codes(centers: np.ndarray) -> np.ndarray:
    extent = np.ptp(centers, axis=0)
    q = (centers - centers.min(axis=0)) * (1024.0 / np.where(extent > 0.0, extent, 1.0))
    x, y, z = _spread_bits(np.minimum(q, 1023.0).astype(np.uint32)).T
    return (x << np.uint32(2)) | (y << np.uint32(1)) | z


@dataclass(frozen=True)
class LBVH:
    """Morton-sorted binary BVH with 64-byte aligned precomputed-normal + adjacent triangles."""

    nodes: np.ndarray
    triangles: np.ndarray
    vertex_count: int
    n_boundary_edges: int

    @classmethod
    def build(cls, vertices: np.ndarray, faces: np.ndarray) -> "LBVH":
        verts = _points(vertices)
        f = np.asarray(faces)
        if (
            f.ndim != 2
            or f.shape[1] != 3
            or not len(f)
            or not np.issubdtype(f.dtype, np.integer)
            or f.min() < 0
            or f.max() >= len(verts)
        ):
            raise ValueError("Expected indexed triangles with shape (F, 3)")
        f = f.astype(np.int64, copy=False)
        count = int(len(f))

        positions = verts[f]  # (F, 3, 3) float32
        p64 = positions.astype(np.float64)
        ab = p64[:, 1] - p64[:, 0]
        ac = p64[:, 2] - p64[:, 0]
        cross_prod = np.cross(ab, ac)
        norm_len = np.linalg.norm(cross_prod, axis=1)
        if np.any(~(norm_len > 0.0)):
            raise ValueError("Mesh contains degenerate triangles at FP32 precision")
        normals = (cross_prod / norm_len[:, None]).astype(np.float32)

        # Build half-edge adjacency map for edges (a,b), (b,c), (c,a).
        half_edge_to_tri: dict[tuple[int, int], int] = {}
        f_list = f.tolist()
        for tid, (va, vb, vc) in enumerate(f_list):
            half_edge_to_tri[(va, vb)] = tid
            half_edge_to_tri[(vb, vc)] = tid
            half_edge_to_tri[(vc, va)] = tid

        adjacent = np.full((count, 3), -1, dtype=np.int32)
        boundary_edges = 0
        for tid, (va, vb, vc) in enumerate(f_list):
            for e, (u, w) in enumerate(((va, vb), (vb, vc), (vc, va))):
                adj = half_edge_to_tri.get((w, u), -1)
                adjacent[tid, e] = adj
                if adj < 0:
                    boundary_edges += 1

        triangles = np.empty(count, dtype=TRIANGLE_DTYPE)
        triangles["a"] = positions[:, 0]
        triangles["b"] = positions[:, 1]
        triangles["c"] = positions[:, 2]
        triangles["n"] = normals
        triangles["adjacent"] = adjacent
        triangles["pad"] = 0

        bits = max(1, (count - 1).bit_length())
        keys = _morton_codes(p64.mean(axis=1)).astype(np.uint64) << np.uint64(bits)
        keys |= np.arange(count, dtype=np.uint64)
        order = np.argsort(keys)
        sorted_keys = keys[order].tolist()

        lower = positions.min(axis=1)
        upper = positions.max(axis=1)
        nodes = np.empty(2 * count - 1, dtype=NODE_DTYPE)
        next_node = 0

        def build_range(first: int, last: int) -> int:
            nonlocal next_node
            index = next_node
            next_node += 1
            if first == last:
                tri_id = int(order[first])
                nodes[index] = (lower[tri_id], -1 - tri_id, upper[tri_id], -1)
                return index
            bit = 1 << ((sorted_keys[first] ^ sorted_keys[last]).bit_length() - 1)
            split = bisect_left(sorted_keys, sorted_keys[last] & -bit, first + 1, last + 1)
            left = build_range(first, split - 1)
            right = build_range(split, last)
            lo = np.minimum(nodes[left]["lower"], nodes[right]["lower"])
            hi = np.maximum(nodes[left]["upper"], nodes[right]["upper"])
            nodes[index] = (lo, left, hi, right)
            return index

        build_range(0, count - 1)
        nodes.flags.writeable = False
        triangles.flags.writeable = False
        return cls(nodes=nodes, triangles=triangles, vertex_count=len(verts), n_boundary_edges=boundary_edges)


def mesh_contains(mesh: LBVH, points: np.ndarray, *, backend: str = "metal") -> np.ndarray:
    """Watertight 3-direction parity inside/outside test against an LBVH mesh."""
    if not isinstance(mesh, LBVH):
        raise TypeError("mesh must be an LBVH")
    buf = _point_buffer(points)
    out = np.empty(len(buf), dtype=np.uint32)
    _check(
        _library().robin3d_contains(
            _ptr(mesh.nodes),
            len(mesh.nodes),
            _ptr(mesh.triangles),
            len(mesh.triangles),
            _ptr(buf),
            len(buf),
            _ptr(out),
            _cpu_flag(backend),
        )
    )
    return out.astype(bool)


def lbvh_ray_dist(
    mesh: LBVH,
    origins: np.ndarray,
    directions: np.ndarray,
    limit: float | np.ndarray = np.inf,
    *,
    ignore_tri: int | np.ndarray = -1,
    backend: str = "metal",
) -> np.ndarray:
    """Watertight all-face nearest ray-triangle intersection distance (inf if no hit)."""
    if not isinstance(mesh, LBVH):
        raise TypeError("mesh must be an LBVH")
    orig = _points(origins)
    dirs = _points(directions)
    if dirs.shape != orig.shape:
        raise ValueError("directions must have the same shape (N, 3) as origins")
    fmax = float(np.finfo(np.float32).max)
    lim = np.broadcast_to(np.asarray(limit, dtype=np.float64), (len(orig),))
    if np.isnan(lim).any() or (lim < 0.0).any():
        raise ValueError("limit must be nonnegative and not NaN")
    lim32 = np.minimum(lim, fmax).astype(np.float32)
    ign = np.broadcast_to(np.asarray(ignore_tri, dtype=np.int32), (len(orig),))
    if (ign < -1).any() or (ign >= len(mesh.triangles)).any():
        raise ValueError("ignore_tri must be -1 or a valid triangle index")
    qbuf = np.empty(len(orig), dtype=RAY_QUERY_DTYPE)
    qbuf["origin"] = orig
    qbuf["limit"] = lim32
    qbuf["direction"] = dirs
    qbuf["ignore_tri"] = ign
    out = np.empty(len(orig), dtype=np.float32)
    _check(
        _library().robin3d_ray_dist(
            _ptr(mesh.nodes),
            len(mesh.nodes),
            _ptr(mesh.triangles),
            len(mesh.triangles),
            _ptr(qbuf),
            len(qbuf),
            _ptr(out),
            _cpu_flag(backend),
        )
    )
    out[out >= np.float32(fmax)] = np.inf
    return out


@dataclass(frozen=True)
class RobinProblem:
    """Configuration for the 3D Moving-Robin forward walk solver."""

    box_lo: tuple[float, float, float] = (-0.48, -0.31, -0.56)
    box_hi: tuple[float, float, float] = (0.48, 0.31, 0.56)

    z_int: float = -0.30
    k1: float = 20.0
    k2: float = 1.0
    sigma_tilde: float = 1.5

    cyl_cx: float = -0.09
    cyl_cy: float = 0.0
    cyl_r: float = 0.28
    cyl_z_lo: float = -0.56
    cyl_z_hi: float = -0.30
    q_cyl: float = 0.0

    h_cow: float = 20.0
    u_cow: float = 1.0
    beta_box: float = 10.0
    outer_value: float = 0.0

    inner_radius: float = 0.25
    outer_radius: float = 0.50

    eps_box: float = 2e-6
    eps_int: float = 2e-5
    eps_inner: float = 1e-6
    flat_radius_box: float = 0.025
    flat_radius_cow: float = 0.008
    rr_threshold: float = 0.25

    domain: str = "box"
    has_interface: bool = True
    has_inner_sphere: bool = False
    max_steps: int = 4096
    face_res_u: int = 16
    face_res_v: int = 16

    @classmethod
    def from_scene(
        cls,
        scene: RobinCowScene,
        *,
        h_cow: float | None = None,
        beta_box: float | None = None,
        q_cyl: float | None = None,
        has_interface: bool = True,
        face_res: int = 16,
        max_steps: int = 4096,
        flat_radius_box: float = 0.025,
        flat_radius_cow: float = 0.008,
        rr_threshold: float = 0.25,
    ) -> "RobinProblem":
        return cls(
            box_lo=scene.box_lo,
            box_hi=scene.box_hi,
            z_int=scene.z_int,
            k1=scene.k1,
            k2=scene.k2,
            sigma_tilde=scene.sigma_tilde,
            cyl_cx=scene.cyl_cx,
            cyl_cy=scene.cyl_cy,
            cyl_r=scene.cyl_r,
            cyl_z_lo=scene.cyl_z_lo,
            cyl_z_hi=scene.cyl_z_hi,
            q_cyl=scene.q_cyl if q_cyl is None else q_cyl,
            h_cow=scene.h_cow if h_cow is None else h_cow,
            u_cow=scene.u_cow,
            beta_box=scene.beta_box if beta_box is None else beta_box,
            outer_value=scene.outer_value,
            domain="box",
            has_interface=has_interface,
            has_inner_sphere=False,
            max_steps=max_steps,
            face_res_u=face_res,
            face_res_v=face_res,
            flat_radius_box=flat_radius_box,
            flat_radius_cow=flat_radius_cow,
            rr_threshold=rr_threshold,
        )

    @classmethod
    def adjoint_from_scene(
        cls,
        scene: RobinCowScene,
        *,
        h_cow: float | None = None,
        beta_box: float | None = None,
        has_interface: bool = True,
        face_res: int = 16,
        face_res_u: int | None = None,
        face_res_v: int | None = None,
        max_steps: int = 4096,
        flat_radius_box: float = 0.025,
        flat_radius_cow: float = 0.008,
        rr_threshold: float = 0.25,
    ) -> "RobinProblem":
        """Build the shared source-free adjoint problem (q_cyl=0, u_cow=0, outer_value=0)."""
        ru = int(face_res if face_res_u is None else face_res_u)
        rv = int(face_res if face_res_v is None else face_res_v)
        return cls(
            box_lo=scene.box_lo,
            box_hi=scene.box_hi,
            z_int=scene.z_int,
            k1=scene.k1,
            k2=scene.k2,
            sigma_tilde=scene.sigma_tilde,
            cyl_cx=scene.cyl_cx,
            cyl_cy=scene.cyl_cy,
            cyl_r=scene.cyl_r,
            cyl_z_lo=scene.cyl_z_lo,
            cyl_z_hi=scene.cyl_z_hi,
            q_cyl=0.0,
            h_cow=scene.h_cow if h_cow is None else h_cow,
            u_cow=0.0,
            beta_box=scene.beta_box if beta_box is None else beta_box,
            outer_value=0.0,
            domain="box",
            has_interface=has_interface,
            has_inner_sphere=False,
            max_steps=max_steps,
            face_res_u=ru,
            face_res_v=rv,
            flat_radius_box=flat_radius_box,
            flat_radius_cow=flat_radius_cow,
            rr_threshold=rr_threshold,
        )

    def _native(self) -> _Problem:
        dom_map = {"box": R3_DOMAIN_BOX, "sphere": R3_DOMAIN_SPHERE}
        if self.domain not in dom_map:
            raise ValueError(f"Unsupported domain {self.domain!r}")
        return _Problem(
            box_lo=(c_float * 3)(*self.box_lo),
            box_hi=(c_float * 3)(*self.box_hi),
            z_int=float(self.z_int),
            k1=float(self.k1),
            k2=float(self.k2),
            sigma_tilde=float(self.sigma_tilde),
            cyl_cx=float(self.cyl_cx),
            cyl_cy=float(self.cyl_cy),
            cyl_r=float(self.cyl_r),
            cyl_z_lo=float(self.cyl_z_lo),
            cyl_z_hi=float(self.cyl_z_hi),
            q_cyl=float(self.q_cyl),
            h_cow=float(self.h_cow),
            u_cow=float(self.u_cow),
            beta_box=float(self.beta_box),
            outer_value=float(self.outer_value),
            inner_radius=float(self.inner_radius),
            outer_radius=float(self.outer_radius),
            eps_box=float(self.eps_box),
            eps_int=float(self.eps_int),
            eps_inner=float(self.eps_inner),
            flat_radius_box=float(self.flat_radius_box),
            flat_radius_cow=float(self.flat_radius_cow),
            rr_threshold=float(self.rr_threshold),
            domain=dom_map[self.domain],
            has_interface=1 if self.has_interface else 0,
            has_inner_sphere=1 if self.has_inner_sphere else 0,
            max_steps=int(self.max_steps),
            face_res_u=int(self.face_res_u),
            face_res_v=int(self.face_res_v),
        )


@dataclass(frozen=True)
class WalkTelemetry:
    """Per-query estimates and aggregate telemetry from a forward walk dispatch."""

    walks: int
    moments: np.ndarray  # shape (..., 5): [sum_y, sum_yy, total_steps, truncations, bad_weights]
    elapsed_s: float

    @property
    def mean(self) -> np.ndarray:
        return self.moments[..., 0] / self.walks

    @property
    def variance(self) -> np.ndarray:
        m = self.mean
        return np.maximum(0.0, self.moments[..., 1] - self.walks * m * m) / max(1, self.walks - 1)

    @property
    def stderr(self) -> np.ndarray:
        return np.sqrt(self.variance / self.walks)

    @property
    def total_walks(self) -> int:
        return int(np.prod(self.moments.shape[:-1])) * self.walks

    @property
    def mean_steps(self) -> float:
        return float(self.moments[..., 2].sum()) / max(1, self.total_walks)

    @property
    def truncations(self) -> int:
        return int(round(float(self.moments[..., 3].sum())))

    @property
    def truncation_pct(self) -> float:
        return 100.0 * self.truncations / max(1, self.total_walks)

    @property
    def bad_weights(self) -> int:
        return int(round(float(self.moments[..., 4].sum())))

    @property
    def walks_per_sec(self) -> float:
        return self.total_walks / max(1e-9, self.elapsed_s)


def _validate_robin_grid(robin_grid: np.ndarray | None, problem: RobinProblem) -> np.ndarray | None:
    if robin_grid is None:
        return None
    if problem.domain != "box":
        raise ValueError("robin_grid requires domain='box'")
    grid = np.ascontiguousarray(robin_grid, dtype=np.float32)
    expected = (6, int(problem.face_res_u), int(problem.face_res_v))
    if grid.shape != expected or not np.isfinite(grid).all():
        raise ValueError(f"Expected finite robin_grid of shape {expected}, got {grid.shape}")
    return grid


def _run_walks(
    problem: RobinProblem,
    walks: int,
    *,
    mesh: LBVH | None,
    points: np.ndarray | None,
    robin_grid: np.ndarray | None = None,
    start_mode: int,
    queries: int,
    cell_offset: int = 0,
    seed: int = 0,
    stream: int = 0,
    walk_offset: int = 0,
    backend: str = "metal",
) -> WalkTelemetry:
    if mesh is not None and not isinstance(mesh, LBVH):
        raise TypeError("mesh must be an LBVH or None")
    if walks < 1 or walks > _UINT32_MAX:
        raise ValueError("walks must be a positive uint32 integer")
    grid = _validate_robin_grid(robin_grid, problem)
    seed_int = int(seed) & ((1 << 64) - 1)
    p_native = problem._native()
    batch = _Batch(
        queries=int(queries),
        walks=int(walks),
        walk_offset=int(walk_offset),
        seed_lo=seed_int & _UINT32_MAX,
        seed_hi=(seed_int >> 32) & _UINT32_MAX,
        stream=int(stream),
        cell_offset=int(cell_offset),
        nodes=0 if mesh is None else len(mesh.nodes),
        triangles=0 if mesh is None else len(mesh.triangles),
        tiles=0,
        tile_walks=0,
        start_mode=int(start_mode),
    )
    moments = np.empty((queries, 5), dtype=np.float64)
    nodes = None if mesh is None else mesh.nodes
    triangles = None if mesh is None else mesh.triangles

    t0 = time.perf_counter()
    _check(
        _library().robin3d_walks(
            byref(p_native),
            byref(batch),
            _ptr(points),
            _ptr(nodes),
            _ptr(triangles),
            _ptr(grid),
            _ptr(moments),
            _cpu_flag(backend),
        )
    )
    elapsed = time.perf_counter() - t0
    if not np.isfinite(moments).all():
        raise MetalError("Non-finite moments encountered in robin3d_walks")
    return WalkTelemetry(walks=int(walks), moments=moments, elapsed_s=elapsed)


def eval_points(
    problem: RobinProblem,
    points: np.ndarray,
    walks: int,
    *,
    mesh: LBVH | None = None,
    robin_grid: np.ndarray | None = None,
    query_ids: np.ndarray | None = None,
    seed: int = 0,
    stream: int = 0,
    walk_offset: int = 0,
    backend: str = "metal",
) -> WalkTelemetry:
    """Evaluate u(x) (or adjoint lambda(x) with robin_grid) at arbitrary 3D points."""
    pt_buf = _point_buffer(points, query_ids=query_ids)
    return _run_walks(
        problem,
        walks,
        mesh=mesh,
        points=pt_buf,
        robin_grid=robin_grid,
        start_mode=R3_START_POINTS,
        queries=len(pt_buf),
        seed=seed,
        stream=stream,
        walk_offset=walk_offset,
        backend=backend,
    )


def eval_stencil(
    problem: RobinProblem,
    points: np.ndarray,
    weights: np.ndarray,
    walks: int,
    *,
    mesh: LBVH | None = None,
    robin_grid: np.ndarray | None = None,
    query_ids: np.ndarray | None = None,
    seed: int = 0,
    stream: int = 0,
    walk_offset: int = 0,
    backend: str = "metal",
) -> WalkTelemetry:
    """Evaluate CRN-paired linear combinations sum_{j=0}^{K-1} weights[q, j] * f(points[q, j]).

    Supports 1 <= K <= 4 stencil points per query sharing a single Philox stream per walk.
    """
    if mesh is not None and not isinstance(mesh, LBVH):
        raise TypeError("mesh must be an LBVH or None")
    if walks < 1 or walks > _UINT32_MAX:
        raise ValueError("walks must be a positive uint32 integer")
    pts = np.asarray(points, dtype=np.float32)
    if pts.ndim != 3 or pts.shape[2] != 3 or pts.shape[0] < 1 or not (1 <= pts.shape[1] <= 4):
        raise ValueError("Expected stencil points with shape (Q, K, 3), 1 <= K <= 4")
    if not np.isfinite(pts).all():
        raise ValueError("Stencil points must be finite")
    q_count, k_pts, _ = pts.shape
    wts = np.broadcast_to(np.asarray(weights, dtype=np.float32), (q_count, k_pts))
    if not np.isfinite(wts).all():
        raise ValueError("Stencil weights must be finite")
    if query_ids is None:
        ids = np.arange(q_count, dtype=np.uint32)
    else:
        ids = np.asarray(query_ids)
        if (
            ids.shape != (q_count,)
            or not np.issubdtype(ids.dtype, np.integer)
            or ids.min() < 0
            or ids.max() > _UINT32_MAX
        ):
            raise ValueError("query_ids must be uint32 integers matching stencil count")
        ids = ids.astype(np.uint32, copy=False)

    grid = _validate_robin_grid(robin_grid, problem)
    st_buf = np.zeros(q_count, dtype=STENCIL_DTYPE)
    st_buf["points"][:, :k_pts, :] = pts
    st_buf["weights"][:, :k_pts] = wts
    st_buf["count"] = k_pts
    st_buf["id"] = ids

    seed_int = int(seed) & ((1 << 64) - 1)
    p_native = problem._native()
    batch = _Batch(
        queries=int(q_count),
        walks=int(walks),
        walk_offset=int(walk_offset),
        seed_lo=seed_int & _UINT32_MAX,
        seed_hi=(seed_int >> 32) & _UINT32_MAX,
        stream=int(stream),
        cell_offset=0,
        nodes=0 if mesh is None else len(mesh.nodes),
        triangles=0 if mesh is None else len(mesh.triangles),
        tiles=0,
        tile_walks=0,
        start_mode=R3_START_POINTS,
    )
    moments = np.empty((q_count, 5), dtype=np.float64)
    nodes = None if mesh is None else mesh.nodes
    triangles = None if mesh is None else mesh.triangles

    t0 = time.perf_counter()
    _check(
        _library().robin3d_stencil_walks(
            byref(p_native),
            byref(batch),
            _ptr(st_buf),
            _ptr(nodes),
            _ptr(triangles),
            _ptr(grid),
            _ptr(moments),
            _cpu_flag(backend),
        )
    )
    elapsed = time.perf_counter() - t0
    if not np.isfinite(moments).all():
        raise MetalError("Non-finite moments encountered in robin3d_stencil_walks")
    return WalkTelemetry(walks=int(walks), moments=moments, elapsed_s=elapsed)


def eval_box_faces(
    problem: RobinProblem,
    walks: int,
    *,
    mesh: LBVH | None = None,
    robin_grid: np.ndarray | None = None,
    face_res_u: int | None = None,
    face_res_v: int | None = None,
    seed: int = 0,
    stream: int = 1,
    walk_offset: int = 0,
    backend: str = "metal",
) -> WalkTelemetry:
    """Evaluate jittered cell-averaged u on all 6 outer box faces, shaped (6, res_u, res_v)."""
    if problem.domain != "box":
        raise ValueError("eval_box_faces requires domain='box'")
    ru = problem.face_res_u if face_res_u is None else int(face_res_u)
    rv = problem.face_res_v if face_res_v is None else int(face_res_v)
    if ru != problem.face_res_u or rv != problem.face_res_v:
        problem = replace(problem, face_res_u=ru, face_res_v=rv)
    total_cells = 6 * ru * rv
    tel = _run_walks(
        problem,
        walks,
        mesh=mesh,
        points=None,
        robin_grid=robin_grid,
        start_mode=R3_START_BOX_FACES,
        queries=total_cells,
        cell_offset=0,
        seed=seed,
        stream=stream,
        walk_offset=walk_offset,
        backend=backend,
    )
    return WalkTelemetry(
        walks=tel.walks,
        moments=tel.moments.reshape(6, ru, rv, 5),
        elapsed_s=tel.elapsed_s,
    )


def eval_slice(
    problem: RobinProblem,
    *,
    axis: str = "y",
    coord: float = 0.0,
    res_u: int = 64,
    res_v: int = 64,
    walks: int = 1024,
    mesh: LBVH | None = None,
    robin_grid: np.ndarray | None = None,
    inside_value: float = np.nan,
    seed: int = 0,
    stream: int = 2,
    backend: str = "metal",
) -> dict[str, object]:
    """Evaluate u on a 2D axis-aligned cross-section slice of the box domain."""
    if problem.domain != "box":
        raise ValueError("eval_slice requires domain='box'")
    axis_map = {"x": 0, "y": 1, "z": 2}
    if axis not in axis_map:
        raise ValueError("axis must be 'x', 'y', or 'z'")
    ax = axis_map[axis]
    t0 = 1 if ax == 0 else 0
    t1 = 1 if ax == 2 else 2

    u_grid = np.linspace(problem.box_lo[t0], problem.box_hi[t0], res_u, dtype=np.float32)
    v_grid = np.linspace(problem.box_lo[t1], problem.box_hi[t1], res_v, dtype=np.float32)
    uu, vv = np.meshgrid(u_grid, v_grid, indexing="ij")
    pts = np.empty((res_u * res_v, 3), dtype=np.float32)
    pts[:, ax] = np.float32(coord)
    pts[:, t0] = uu.ravel()
    pts[:, t1] = vv.ravel()

    inside = mesh_contains(mesh, pts, backend=backend) if mesh is not None else np.zeros(len(pts), dtype=bool)
    ext_idx = np.flatnonzero(~inside)

    values = np.full(len(pts), inside_value, dtype=np.float64)
    stderr = np.zeros(len(pts), dtype=np.float64)
    telemetry = None
    if len(ext_idx) > 0:
        telemetry = eval_points(
            problem,
            pts[ext_idx],
            walks,
            mesh=mesh,
            robin_grid=robin_grid,
            query_ids=ext_idx.astype(np.uint32),
            seed=seed,
            stream=stream,
            backend=backend,
        )
        values[ext_idx] = telemetry.mean
        stderr[ext_idx] = telemetry.stderr

    return {
        "u_coords": u_grid,
        "v_coords": v_grid,
        "values": values.reshape(res_u, res_v),
        "stderr": stderr.reshape(res_u, res_v),
        "inside_mask": inside.reshape(res_u, res_v),
        "telemetry": telemetry,
    }


def _prefilter_cubic(values: np.ndarray, axis: int) -> np.ndarray:
    """Solve the cardinal cubic B-spline interpolation system with not-a-knot end conditions."""
    samples = np.moveaxis(values, axis, 0)
    n = samples.shape[0]
    coeff = np.empty((n + 2, *samples.shape[1:]), dtype=np.float64)
    coeff[2] = (8.0 * samples[1] - samples[0] - samples[2]) / 6.0
    coeff[-3] = (8.0 * samples[-2] - samples[-1] - samples[-3]) / 6.0
    if n > 4:
        band = np.ones((3, n - 4), dtype=np.float64)
        band[1] = 4.0
        rhs = np.asfortranarray((6.0 * samples[2:-2]).reshape(n - 4, -1))
        rhs[0] -= coeff[2].ravel()
        rhs[-1] -= coeff[-3].ravel()
        coeff[3:-3] = solve_banded(
            (1, 1), band, rhs, overwrite_b=True, check_finite=False
        ).reshape(coeff[3:-3].shape)
    for c, v in ((coeff, samples), (coeff[::-1], samples[::-1])):
        c[1] = 6.0 * v[1] - 4.0 * c[2] - c[3]
        c[0] = 6.0 * v[0] - 4.0 * c[1] - c[2]
    return np.moveaxis(coeff, 0, axis)


@dataclass(frozen=True)
class BSpline2Layer:
    """Two-layer interface-continuous FP32 tensor-product cardinal cubic B-spline."""

    box_lo: tuple[float, float, float]
    box_hi: tuple[float, float, float]
    z_lo: tuple[float, float]
    z_hi: tuple[float, float]
    nx: int
    ny: int
    nz: tuple[int, int]
    offset: tuple[int, int]
    level: float
    coefficients: np.ndarray

    @classmethod
    def from_samples(
        cls,
        u0: np.ndarray,
        u1: np.ndarray,
        scene: RobinCowScene,
        *,
        z_lo: tuple[float, float] | None = None,
        z_hi: tuple[float, float] | None = None,
        atol_continuity: float = 1e-12,
    ) -> "BSpline2Layer":
        """Build 2-layer cubic B-spline from inclusive equispaced (nz_m, ny, nx) layer grids."""
        a0 = np.asarray(u0, dtype=np.float64)
        a1 = np.asarray(u1, dtype=np.float64)
        if a0.ndim != 3 or a1.ndim != 3 or a0.shape[1:] != a1.shape[1:]:
            raise ValueError(f"Expected 3D (nz, ny, nx) arrays sharing (ny, nx), got {a0.shape} and {a1.shape}")
        nz0, ny, nx = a0.shape
        nz1 = a1.shape[0]
        if min(nz0, nz1, ny, nx) < 4 or max(nz0, nz1, ny, nx) > 2048:
            raise ValueError(f"Spline node dimensions must be in [4, 2048], got {(nz0, nz1, ny, nx)}")
        if not (np.isfinite(a0).all() and np.isfinite(a1).all()):
            raise ValueError("Spline sample grids must be finite")
        zl = (float(scene.box_lo[2]), float(scene.z_int)) if z_lo is None else (float(z_lo[0]), float(z_lo[1]))
        zh = (float(scene.z_int), float(scene.box_hi[2])) if z_hi is None else (float(z_hi[0]), float(z_hi[1]))
        if abs(zh[0] - zl[1]) <= 1e-12 and atol_continuity is not None:
            max_jump = float(np.max(np.abs(a0[-1] - a1[0])))
            if max_jump > atol_continuity:
                raise ValueError(
                    f"Interface trace mismatch between u0[-1] and u1[0]: max|jump|={max_jump:.3e} > {atol_continuity:.3e}"
                )
        # Single shared DC level across both layers preserves exact FP32 trace continuity at z_int.
        level = float(a0[-1, ny // 2, nx // 2])
        c0 = a0 - level
        c1 = a1 - level
        for axis in (2, 1, 0):
            c0 = _prefilter_cubic(c0, axis)
            c1 = _prefilter_cubic(c1, axis)
        packed = np.empty(c0.size + c1.size, dtype=np.float32)
        packed[: c0.size] = c0.ravel()
        packed[c0.size :] = c1.ravel()
        if not np.isfinite(packed).all():
            raise ValueError("Prefiltered spline coefficients overflowed FP32")
        packed.flags.writeable = False
        return cls(
            box_lo=tuple(float(v) for v in scene.box_lo),
            box_hi=tuple(float(v) for v in scene.box_hi),
            z_lo=zl,
            z_hi=zh,
            nx=int(nx),
            ny=int(ny),
            nz=(int(nz0), int(nz1)),
            offset=(0, int(c0.size)),
            level=float(np.float32(level)),
            coefficients=packed,
        )

    def _native(self) -> _Spline2:
        return _Spline2(
            x_lo=self.box_lo[0],
            x_hi=self.box_hi[0],
            y_lo=self.box_lo[1],
            y_hi=self.box_hi[1],
            z_lo=(c_float * 2)(*self.z_lo),
            z_hi=(c_float * 2)(*self.z_hi),
            nx=self.nx,
            ny=self.ny,
            nz=(c_uint32 * 2)(*self.nz),
            offset=(c_uint32 * 2)(*self.offset),
            level=self.level,
            pad=0,
        )


@dataclass(frozen=True)
class CVWalkTelemetry:
    """FP64 accumulated per-query paired control-variate walk moments (..., 8)."""

    walks: int
    moments: np.ndarray
    elapsed_s: float

    @property
    def mean_y(self) -> np.ndarray:
        return self.moments[..., 0] / self.walks

    @property
    def mean_c(self) -> np.ndarray:
        return self.moments[..., 1] / self.walks

    @property
    def var_y(self) -> np.ndarray:
        my = self.mean_y
        return np.maximum(0.0, self.moments[..., 2] - self.walks * my * my) / max(1, self.walks - 1)

    @property
    def var_c(self) -> np.ndarray:
        mc = self.mean_c
        return np.maximum(0.0, self.moments[..., 3] - self.walks * mc * mc) / max(1, self.walks - 1)

    @property
    def cov_yc(self) -> np.ndarray:
        return (self.moments[..., 4] - self.walks * self.mean_y * self.mean_c) / max(1, self.walks - 1)

    @property
    def var_diff(self) -> np.ndarray:
        md = self.mean_y - self.mean_c
        sum_dd = self.moments[..., 2] + self.moments[..., 3] - 2.0 * self.moments[..., 4]
        return np.maximum(0.0, sum_dd - self.walks * md * md) / max(1, self.walks - 1)

    @property
    def stderr_y(self) -> np.ndarray:
        return np.sqrt(self.var_y / self.walks)

    @property
    def stderr_c(self) -> np.ndarray:
        return np.sqrt(self.var_c / self.walks)

    @property
    def total_walks(self) -> int:
        return int(np.prod(self.moments.shape[:-1])) * self.walks

    @property
    def mean_steps(self) -> float:
        return float(self.moments[..., 5].sum()) / max(1, self.total_walks)

    @property
    def truncations(self) -> int:
        return int(round(float(self.moments[..., 6].sum())))

    @property
    def bad_weights(self) -> int:
        return int(round(float(self.moments[..., 7].sum())))

    @property
    def walks_per_sec(self) -> float:
        return self.total_walks / max(1e-9, self.elapsed_s)


def eval_spline2(
    spline: BSpline2Layer,
    points: np.ndarray,
    layers: np.ndarray | int,
    *,
    backend: str = "metal",
) -> np.ndarray:
    """Evaluate 2-layer cubic B-spline returning (N, 5) float32 [val, dx, dy, dz, lap]."""
    pts = _points(points)
    if np.ndim(layers) == 0:
        lay = np.full(len(pts), int(layers), dtype=np.uint32)
    else:
        lay = np.ascontiguousarray(layers, dtype=np.uint32)
        if lay.shape != (len(pts),):
            raise ValueError(f"Expected layers shape {(len(pts),)}, got {lay.shape}")
    sp_native = spline._native()
    out = np.empty((len(pts), 5), dtype=np.float32)
    _check(
        _library().robin3d_spline_eval(
            byref(sp_native),
            _ptr(spline.coefficients),
            len(spline.coefficients),
            _ptr(pts),
            _ptr(lay),
            len(pts),
            _ptr(out),
            _cpu_flag(backend),
        )
    )
    return out


def mesh_signed_distance(
    mesh: LBVH,
    points: np.ndarray,
    *,
    backend: str = "metal",
) -> np.ndarray:
    """Exact signed Euclidean distance to a closed triangle mesh (< 0 inside, > 0 outside)."""
    pts = _points(points)
    out = np.empty(len(pts), dtype=np.float32)
    _check(
        _library().robin3d_signed_dist(
            _ptr(mesh.nodes),
            len(mesh.nodes),
            _ptr(mesh.triangles),
            len(mesh.triangles),
            _ptr(pts),
            len(pts),
            _ptr(out),
            _cpu_flag(backend),
        )
    )
    return out


def _run_cv_walks(
    problem: RobinProblem,
    walks: int,
    *,
    mesh: LBVH | None,
    points: np.ndarray | None,
    robin_grid: np.ndarray | None,
    spline: BSpline2Layer | None,
    start_mode: int,
    queries: int,
    cell_offset: int = 0,
    seed: int = 0,
    stream: int = 0,
    walk_offset: int = 0,
    backend: str = "metal",
) -> CVWalkTelemetry:
    if mesh is not None and not isinstance(mesh, LBVH):
        raise TypeError("mesh must be an LBVH or None")
    if spline is not None and not isinstance(spline, BSpline2Layer):
        raise TypeError("spline must be a BSpline2Layer or None")
    if walks < 1 or walks > _UINT32_MAX:
        raise ValueError("walks must be a positive uint32")
    grid = _validate_robin_grid(robin_grid, problem)
    seed_int = int(seed) & ((1 << 64) - 1)
    p_native = problem._native()
    batch = _Batch(
        queries=int(queries),
        walks=int(walks),
        walk_offset=int(walk_offset),
        seed_lo=seed_int & _UINT32_MAX,
        seed_hi=(seed_int >> 32) & _UINT32_MAX,
        stream=int(stream),
        cell_offset=int(cell_offset),
        nodes=0 if mesh is None else len(mesh.nodes),
        triangles=0 if mesh is None else len(mesh.triangles),
        tiles=0,
        tile_walks=0,
        start_mode=int(start_mode),
    )
    moments = np.empty((queries, 8), dtype=np.float64)
    nodes = None if mesh is None else mesh.nodes
    triangles = None if mesh is None else mesh.triangles
    sp_native = None if spline is None else spline._native()
    sp_ref = None if sp_native is None else byref(sp_native)
    sp_coeff = None if spline is None else spline.coefficients
    coeff_count = 0 if spline is None else len(spline.coefficients)

    t0 = time.perf_counter()
    _check(
        _library().robin3d_cv_walks(
            byref(p_native),
            byref(batch),
            _ptr(points),
            _ptr(nodes),
            _ptr(triangles),
            _ptr(grid),
            sp_ref,
            _ptr(sp_coeff),
            coeff_count,
            _ptr(moments),
            _cpu_flag(backend),
        )
    )
    elapsed = time.perf_counter() - t0
    if not np.isfinite(moments).all():
        raise MetalError("Non-finite moments encountered in robin3d_cv_walks")
    return CVWalkTelemetry(walks=int(walks), moments=moments, elapsed_s=elapsed)


def eval_points_cv(
    problem: RobinProblem,
    points: np.ndarray,
    walks: int,
    *,
    mesh: LBVH | None = None,
    robin_grid: np.ndarray | None = None,
    spline: BSpline2Layer | None = None,
    query_ids: np.ndarray | None = None,
    seed: int = 0,
    stream: int = 0,
    walk_offset: int = 0,
    backend: str = "metal",
) -> CVWalkTelemetry:
    """Evaluate paired control-variate walks at explicit 3D query points (N, 3)."""
    buf = _point_buffer(points, query_ids)
    return _run_cv_walks(
        problem,
        walks,
        mesh=mesh,
        points=buf,
        robin_grid=robin_grid,
        spline=spline,
        start_mode=R3_START_POINTS,
        queries=len(buf),
        seed=seed,
        stream=stream,
        walk_offset=walk_offset,
        backend=backend,
    )


def eval_box_faces_cv(
    problem: RobinProblem,
    walks: int,
    *,
    mesh: LBVH | None = None,
    robin_grid: np.ndarray | None = None,
    spline: BSpline2Layer | None = None,
    face_res_u: int | None = None,
    face_res_v: int | None = None,
    seed: int = 0,
    stream: int = 1,
    walk_offset: int = 0,
    backend: str = "metal",
) -> CVWalkTelemetry:
    """Evaluate jittered cell-averaged CV walks on all 6 outer box faces, shaped (6, ru, rv)."""
    if problem.domain != "box":
        raise ValueError("eval_box_faces_cv requires domain='box'")
    ru = problem.face_res_u if face_res_u is None else int(face_res_u)
    rv = problem.face_res_v if face_res_v is None else int(face_res_v)
    if ru != problem.face_res_u or rv != problem.face_res_v:
        problem = replace(problem, face_res_u=ru, face_res_v=rv)
    tel = _run_cv_walks(
        problem,
        walks,
        mesh=mesh,
        points=None,
        robin_grid=robin_grid,
        spline=spline,
        start_mode=R3_START_BOX_FACES,
        queries=6 * ru * rv,
        cell_offset=0,
        seed=seed,
        stream=stream,
        walk_offset=walk_offset,
        backend=backend,
    )
    return CVWalkTelemetry(
        walks=tel.walks,
        moments=tel.moments.reshape(6, ru, rv, 8),
        elapsed_s=tel.elapsed_s,
    )


def eval_stencil_cv(
    problem: RobinProblem,
    points: np.ndarray,
    weights: np.ndarray,
    walks: int,
    *,
    mesh: LBVH | None = None,
    robin_grid: np.ndarray | None = None,
    spline: BSpline2Layer | None = None,
    query_ids: np.ndarray | None = None,
    seed: int = 0,
    stream: int = 0,
    walk_offset: int = 0,
    backend: str = "metal",
) -> CVWalkTelemetry:
    """Evaluate paired CRN stencil CV walks for points (Q, K, 3) and weights (Q, K) or (K,)."""
    if mesh is not None and not isinstance(mesh, LBVH):
        raise TypeError("mesh must be an LBVH or None")
    if spline is not None and not isinstance(spline, BSpline2Layer):
        raise TypeError("spline must be a BSpline2Layer or None")
    if walks < 1 or walks > _UINT32_MAX:
        raise ValueError("walks must be a positive uint32")
    pts = np.ascontiguousarray(points, dtype=np.float32)
    if pts.ndim != 3 or pts.shape[2] != 3 or not (1 <= pts.shape[1] <= 4) or not len(pts) or not np.isfinite(pts).all():
        raise ValueError("Expected nonempty finite stencil points with shape (Q, K, 3), 1 <= K <= 4")
    q_count, k_pts, _ = pts.shape
    wts = np.asarray(weights, dtype=np.float32)
    if wts.ndim == 1:
        wts = np.broadcast_to(wts[None, :], (q_count, k_pts))
    wts = np.ascontiguousarray(wts, dtype=np.float32)
    if wts.shape != (q_count, k_pts) or not np.isfinite(wts).all():
        raise ValueError(f"Expected finite stencil weights of shape {(q_count, k_pts)}, got {wts.shape}")
    if query_ids is None:
        ids = np.arange(q_count, dtype=np.uint32)
    else:
        ids = np.asarray(query_ids, dtype=np.uint32)
        if ids.shape != (q_count,):
            raise ValueError("query_ids must match stencil count Q")

    grid = _validate_robin_grid(robin_grid, problem)
    st_buf = np.zeros(q_count, dtype=STENCIL_DTYPE)
    st_buf["points"][:, :k_pts, :] = pts
    st_buf["weights"][:, :k_pts] = wts
    st_buf["count"] = k_pts
    st_buf["id"] = ids

    seed_int = int(seed) & ((1 << 64) - 1)
    p_native = problem._native()
    batch = _Batch(
        queries=int(q_count),
        walks=int(walks),
        walk_offset=int(walk_offset),
        seed_lo=seed_int & _UINT32_MAX,
        seed_hi=(seed_int >> 32) & _UINT32_MAX,
        stream=int(stream),
        cell_offset=0,
        nodes=0 if mesh is None else len(mesh.nodes),
        triangles=0 if mesh is None else len(mesh.triangles),
        tiles=0,
        tile_walks=0,
        start_mode=R3_START_POINTS,
    )
    moments = np.empty((q_count, 8), dtype=np.float64)
    nodes = None if mesh is None else mesh.nodes
    triangles = None if mesh is None else mesh.triangles
    sp_native = None if spline is None else spline._native()
    sp_ref = None if sp_native is None else byref(sp_native)
    sp_coeff = None if spline is None else spline.coefficients
    coeff_count = 0 if spline is None else len(spline.coefficients)

    t0 = time.perf_counter()
    _check(
        _library().robin3d_cv_stencil_walks(
            byref(p_native),
            byref(batch),
            _ptr(st_buf),
            _ptr(nodes),
            _ptr(triangles),
            _ptr(grid),
            sp_ref,
            _ptr(sp_coeff),
            coeff_count,
            _ptr(moments),
            _cpu_flag(backend),
        )
    )
    elapsed = time.perf_counter() - t0
    if not np.isfinite(moments).all():
        raise MetalError("Non-finite moments encountered in robin3d_cv_stencil_walks")
    return CVWalkTelemetry(walks=int(walks), moments=moments, elapsed_s=elapsed)


def cross_fit_cv(
    tel: CVWalkTelemetry,
    *,
    beta_max: float = 1.25,
    fixed_beta: float | None = None,
) -> dict[str, object]:
    """Strictly unbiased interleaved 2-fold cross-fitted control-variate combination."""
    shape = tel.mean_y.shape
    my = tel.mean_y.ravel()
    mc = tel.mean_c.ravel()
    vy = tel.var_y.ravel()
    vc = tel.var_c.ravel()
    cyc = tel.cov_yc.ravel()
    vd = tel.var_diff.ravel()
    n = len(my)
    betas = np.empty(n, dtype=np.float64)
    if fixed_beta is not None:
        b_even = float(fixed_beta)
        b_odd = float(fixed_beta)
        betas[:] = float(fixed_beta)
    elif n < 2:
        b_even = 0.0
        b_odd = 0.0
        betas[:] = 0.0
    else:
        odd_vc = float(np.sum(vc[1::2]))
        even_vc = float(np.sum(vc[0::2]))
        b_even = float(np.clip(np.sum(cyc[1::2]) / max(odd_vc, 1e-30), 0.0, beta_max))
        b_odd = float(np.clip(np.sum(cyc[0::2]) / max(even_vc, 1e-30), 0.0, beta_max))
        betas[0::2] = b_even
        betas[1::2] = b_odd

    est = my - betas * mc
    # Algebraically identical to vy + b^2 * vc - 2 * b * cyc without cancellation near b = 1.
    var_cv = np.maximum(0.0, betas * vd + (1.0 - betas) * vy + betas * (betas - 1.0) * vc)
    stderr = np.sqrt(var_cv / tel.walks)
    mean_vy = float(np.mean(vy))
    mean_vcv = float(np.mean(var_cv))
    vr_walk = mean_vy / mean_vcv if mean_vcv > 0.0 else (np.inf if mean_vy > 0.0 else 1.0)
    return {
        "estimate": est.reshape(shape),
        "stderr": stderr.reshape(shape),
        "var_cv": var_cv.reshape(shape),
        "beta_even": b_even,
        "beta_odd": b_odd,
        "beta_mean": 0.5 * (b_even + b_odd),
        "vr_walk": float(vr_walk),
    }
