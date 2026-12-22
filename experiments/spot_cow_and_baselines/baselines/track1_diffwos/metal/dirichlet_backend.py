"""Apple Metal & CPU reference backend for Track 1 (Anisotropic-Box Moving Dirichlet & DiffWoS)."""

from __future__ import annotations

from bisect import bisect_left
from ctypes import (
    CDLL,
    POINTER,
    Structure,
    byref,
    c_char_p,
    c_double,
    c_float,
    c_int,
    c_uint32,
    c_void_p,
    create_string_buffer,
)
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import subprocess
import time

import numpy as np
from scipy.linalg import solve_banded


SD_CLOSEST = 0
SD_RAY = 1
SD_OFFSET = 2
SD_POINT_START = 0
SD_FACE_START = 1


class DirichletMetalError(RuntimeError):
    """Native Metal/CPU Track 1 engine failure."""


class _SDSpline(Structure):
    _fields_ = [
        ("box_half", c_float * 3),
        ("nx", c_uint32),
        ("ny", c_uint32),
        ("nz", c_uint32),
        ("fields", c_uint32),
        ("pad", c_uint32),
    ]


class _SDProblem(Structure):
    _fields_ = [
        ("box_half", c_float * 3),
        ("k", c_float),
        ("sigma", c_float),
        ("h", c_float),
        ("epsilon", c_float),
        ("flat_radius", c_float),
        ("ell", c_float),
        ("inner_value", c_float),
        ("resolution", c_uint32),
        ("max_steps", c_uint32),
    ]


class _SDBatch(Structure):
    _fields_ = [
        ("queries", c_uint32),
        ("walks", c_uint32),
        ("walk_offset", c_uint32),
        ("seed_lo", c_uint32),
        ("seed_hi", c_uint32),
        ("stream", c_uint32),
        ("cell_offset", c_uint32),
        ("nodes", c_uint32),
        ("triangles", c_uint32),
        ("tiles", c_uint32),
        ("tile_walks", c_uint32),
        ("field", c_uint32),
    ]


SD_NODE_DTYPE = np.dtype([
    ("lower", "<f4", 3),
    ("left", "<i4"),
    ("upper", "<f4", 3),
    ("right", "<i4"),
], align=True)

SD_TRI_DTYPE = np.dtype([
    ("a", "<f4", 3),
    ("b", "<f4", 3),
    ("c", "<f4", 3),
    ("vertices", "<u4", 3),
], align=True)

SD_QUERY_DTYPE = np.dtype([
    ("point", "<f4", 3),
    ("limit", "<f4"),
    ("direction", "<f4", 3),
    ("mode", "<u4"),
    ("triangle", "<i4"),
], align=True)

SD_HIT_DTYPE = np.dtype([
    ("point", "<f4", 3),
    ("distance", "<f4"),
    ("normal", "<f4", 3),
    ("triangle", "<i4"),
    ("barycentric", "<f4", 3),
    ("ray_distance", "<f4"),
], align=True)

SD_POINT_DTYPE = np.dtype([("point", "<f4", 3), ("id", "<u4")], align=True)


def _spread(v: np.ndarray) -> np.ndarray:
    v = (v | (v << 16)) & 0x030000FF
    v = (v | (v << 8)) & 0x0300F00F
    v = (v | (v << 4)) & 0x030C30C3
    return (v | (v << 2)) & 0x09249249


def _morton(centers: np.ndarray) -> np.ndarray:
    lo = centers.min(axis=0)
    span = np.ptp(centers, axis=0)
    q = (centers - lo) * (1024.0 / np.where(span > 0.0, span, 1.0))
    x, y, z = _spread(np.minimum(q, 1023.0).astype(np.uint32)).T
    return (x << 2) | (y << 1) | z


def _build_lbvh_nodes(lower: np.ndarray, upper: np.ndarray, centers: np.ndarray) -> np.ndarray:
    count = len(centers)
    bits = max(1, (count - 1).bit_length())
    keys = _morton(centers.astype(np.float64)).astype(np.uint64) << bits
    keys |= np.arange(count, dtype=np.uint64)
    order = np.argsort(keys)
    sorted_keys = keys[order].tolist()
    nodes = np.empty(2 * count - 1, dtype=SD_NODE_DTYPE)
    next_node = 0

    def build_range(first: int, last: int) -> int:
        nonlocal next_node
        idx = next_node
        next_node += 1
        if first == last:
            prim = int(order[first])
            nodes[idx] = (lower[prim], -1 - prim, upper[prim], -1)
            return idx
        bit = 1 << ((sorted_keys[first] ^ sorted_keys[last]).bit_length() - 1)
        split = bisect_left(sorted_keys, (sorted_keys[last] & -bit), first + 1, last + 1)
        left = build_range(first, split - 1)
        right = build_range(split, last)
        nodes[idx] = (
            np.minimum(nodes[left]["lower"], nodes[right]["lower"]),
            left,
            np.maximum(nodes[left]["upper"], nodes[right]["upper"]),
            right,
        )
        return idx

    build_range(0, count - 1)
    nodes.flags.writeable = False
    return nodes


def _prefilter_1d(values: np.ndarray, axis: int) -> np.ndarray:
    samples = np.moveaxis(values, axis, 0)
    n = samples.shape[0]
    coeff = np.empty((n + 2, *samples.shape[1:]), dtype=np.float64)
    coeff[2] = (8.0 * samples[1] - samples[0] - samples[2]) / 6.0
    coeff[-3] = (8.0 * samples[-2] - samples[-1] - samples[-3]) / 6.0
    if n > 4:
        band = np.ones((3, n - 4), dtype=np.float64)
        band[1] = 4.0
        rhs = np.asfortranarray(6.0 * samples[2:-2].reshape(n - 4, -1))
        rhs[0] -= coeff[2].ravel()
        rhs[-1] -= coeff[-3].ravel()
        coeff[3:-3] = solve_banded((1, 1), band, rhs, overwrite_b=True, check_finite=False).reshape(coeff[3:-3].shape)
    for c, v in ((coeff, samples), (coeff[::-1], samples[::-1])):
        c[1] = 6.0 * v[1] - 4.0 * c[2] - c[3]
        c[0] = 6.0 * v[0] - 4.0 * c[1] - c[2]
    return np.moveaxis(coeff, 0, axis)


def ensure_metal_built() -> Path:
    """Ensure libspot_dirichlet_metal.dylib is built, compiling via make if absent."""
    path = Path(__file__).with_name("libspot_dirichlet_metal.dylib")
    if not path.exists():
        subprocess.run(["make", "-C", str(path.parent), "all"], check=True)
    return path


@lru_cache(maxsize=1)
def _sd_lib() -> CDLL:
    path = ensure_metal_built()
    lib = CDLL(str(path))
    lib.sd_last_error.restype = c_char_p
    lib.sd_device_info.argtypes = [c_void_p, c_uint32]
    lib.sd_device_info.restype = c_int
    lib.sd_lbvh.argtypes = [
        POINTER(_SDProblem), c_void_p, c_uint32, c_void_p, c_uint32,
        c_void_p, c_uint32, c_void_p, c_int,
    ]
    lib.sd_lbvh.restype = c_int
    lib.sd_contains.argtypes = [
        c_void_p, c_uint32, c_void_p, c_uint32, c_void_p, c_uint32, c_void_p, c_int,
    ]
    lib.sd_contains.restype = c_int
    lib.sd_spline.argtypes = [
        POINTER(_SDSpline), c_void_p, c_uint32, c_void_p, c_uint32, c_void_p, c_int,
    ]
    lib.sd_spline.restype = c_int
    lib.sd_walks.argtypes = [
        POINTER(_SDProblem), POINTER(_SDBatch), c_void_p, c_void_p, c_void_p,
        c_void_p, POINTER(_SDSpline), c_void_p, c_uint32,
        POINTER(c_double), c_uint32, c_int, c_int,
    ]
    lib.sd_walks.restype = c_int
    lib.sd_diffwos.argtypes = [
        POINTER(_SDProblem), POINTER(_SDBatch), c_void_p, c_void_p,
        c_void_p, c_uint32, c_void_p, POINTER(c_double), c_int,
    ]
    lib.sd_diffwos.restype = c_int
    return lib


def _sd_check(rc: int) -> None:
    if rc != 0:
        msg = _sd_lib().sd_last_error()
        raise DirichletMetalError(msg.decode("utf-8", errors="replace") if msg else f"status {rc}")


def _sd_cpu(backend: str) -> int:
    if backend == "metal":
        return 0
    if backend == "cpu":
        return 1
    raise ValueError(f"Unknown backend {backend!r}")


def _sd_ptr(arr: np.ndarray | None):
    return None if arr is None else arr.ctypes.data


def sd_device_info() -> str:
    buf = create_string_buffer(256)
    _sd_check(_sd_lib().sd_device_info(buf, len(buf)))
    return buf.value.decode("utf-8")


@dataclass(frozen=True)
class AnisoDirichletProblem:
    box_half: tuple[float, float, float] = (0.325, 0.195, 0.320)
    k: float = 1.0
    sigma: float = 4.0
    h: float = 4.0
    epsilon: float = 2e-6
    flat_radius: float = 0.04
    ell: float = 0.002
    inner_value: float = 1.0
    resolution: int = 24
    max_steps: int = 4096

    @property
    def total_cells(self) -> int:
        return 6 * self.resolution * self.resolution

    @property
    def face_areas(self) -> np.ndarray:
        hx, hy, hz = self.box_half
        return np.array([
            4.0 * hy * hz, 4.0 * hy * hz,
            4.0 * hx * hz, 4.0 * hx * hz,
            4.0 * hx * hy, 4.0 * hx * hy,
        ], dtype=np.float64)

    @property
    def total_box_area(self) -> float:
        return float(np.sum(self.face_areas))

    @property
    def cell_weights(self) -> np.ndarray:
        m = self.resolution
        fa = self.face_areas / (self.total_box_area * float(m * m))
        return np.repeat(fa, m * m)

    def _native(self) -> _SDProblem:
        hx, hy, hz = self.box_half
        return _SDProblem(
            (c_float * 3)(float(hx), float(hy), float(hz)),
            float(self.k), float(self.sigma), float(self.h), float(self.epsilon),
            float(self.flat_radius), float(self.ell), float(self.inner_value),
            int(self.resolution), int(self.max_steps),
        )


@dataclass
class DirichletLBVH:
    vertices: np.ndarray
    faces: np.ndarray
    nodes: np.ndarray
    triangles: np.ndarray

    @classmethod
    def build(cls, vertices: np.ndarray, faces: np.ndarray) -> "DirichletLBVH":
        v = np.ascontiguousarray(vertices, dtype=np.float32)
        f = np.ascontiguousarray(faces, dtype=np.int32)
        tri_pts = v[f]
        lower = np.min(tri_pts, axis=1)
        upper = np.max(tri_pts, axis=1)
        centers = 0.5 * (lower + upper)
        nodes = _build_lbvh_nodes(lower, upper, centers)
        tris = np.empty(len(f), dtype=SD_TRI_DTYPE)
        tris["a"] = tri_pts[:, 0]
        tris["b"] = tri_pts[:, 1]
        tris["c"] = tri_pts[:, 2]
        tris["vertices"] = f.astype(np.uint32)
        return cls(v, f, np.ascontiguousarray(nodes), np.ascontiguousarray(tris))


@dataclass
class AnisoBSpline3D:
    """Anisotropic 3D cardinal cubic B-spline matching SDSpline layout."""

    box_half: tuple[float, float, float]
    nx: int
    ny: int
    nz: int
    fields: int
    coefficients: np.ndarray

    @classmethod
    def from_nodal(cls, nodal_zyx: np.ndarray, box_half: tuple[float, float, float]) -> "AnisoBSpline3D":
        arr = np.asarray(nodal_zyx, dtype=np.float64)
        if arr.ndim == 3:
            arr = arr[None, ...]
        fields, nz, ny, nx = arr.shape
        levels = np.empty(fields, dtype=np.float32)
        blocks = []
        for fi in range(fields):
            val = arr[fi]
            lvl = float(np.mean(val))
            levels[fi] = np.float32(lvl)
            c = _prefilter_1d(val - lvl, axis=0)
            c = _prefilter_1d(c, axis=1)
            c = _prefilter_1d(c, axis=2)
            blocks.append(c.astype(np.float32, copy=False).ravel())
        flat = np.ascontiguousarray(np.concatenate(blocks + [levels]).astype(np.float32))
        return cls(
            box_half=(float(box_half[0]), float(box_half[1]), float(box_half[2])),
            nx=int(nx), ny=int(ny), nz=int(nz), fields=int(fields),
            coefficients=flat,
        )

    def _native(self) -> _SDSpline:
        hx, hy, hz = self.box_half
        return _SDSpline(
            (c_float * 3)(hx, hy, hz),
            self.nx, self.ny, self.nz, self.fields, 0,
        )


@dataclass(frozen=True)
class DirichletWalkStats:
    walks: int
    sums: np.ndarray
    elapsed_s: float

    @property
    def mean_y(self) -> np.ndarray:
        return self.sums[:, 0] / float(self.walks)

    @property
    def var_y(self) -> np.ndarray:
        m = self.mean_y
        return np.maximum(0.0, self.sums[:, 2] / float(self.walks) - m * m)

    @property
    def failures(self) -> int:
        return int(np.sum(self.sums[:, 6]))


def cross_fit_dirichlet_cv(
    fold_a: DirichletWalkStats,
    fold_b: DirichletWalkStats,
    *,
    beta_max: float = 1.25,
) -> dict[str, object]:
    """Strictly unbiased pooled 2-fold cross-fitted control variate for Track 1."""
    def _stats(st: DirichletWalkStats):
        n = float(st.walks)
        my = st.sums[:, 0] / n
        mc = st.sums[:, 1] / n
        vy = np.maximum(0.0, st.sums[:, 2] / n - my * my)
        vc = np.maximum(0.0, st.sums[:, 3] / n - mc * mc)
        cov = st.sums[:, 4] / n - my * mc
        return my, mc, vy, vc, cov

    my_a, mc_a, vy_a, vc_a, cov_a = _stats(fold_a)
    my_b, mc_b, vy_b, vc_b, cov_b = _stats(fold_b)

    denom_a = float(np.sum(vc_a))
    denom_b = float(np.sum(vc_b))
    beta_from_a = float(np.clip(np.sum(cov_a) / denom_a, 0.0, beta_max)) if denom_a > 1e-24 else 0.0
    beta_from_b = float(np.clip(np.sum(cov_b) / denom_b, 0.0, beta_max)) if denom_b > 1e-24 else 0.0

    est = 0.5 * ((my_a - beta_from_b * mc_a) + (my_b - beta_from_a * mc_b))
    va = np.maximum(0.0, vy_a + beta_from_b * beta_from_b * vc_a - 2.0 * beta_from_b * cov_a)
    vb = np.maximum(0.0, vy_b + beta_from_a * beta_from_a * vc_b - 2.0 * beta_from_a * cov_b)
    n_tot = float(fold_a.walks + fold_b.walks)
    var_est = 0.25 * (va / float(fold_a.walks) + vb / float(fold_b.walks))
    se = np.sqrt(np.maximum(0.0, var_est))
    raw_var_sum = float(np.sum(0.5 * (vy_a + vy_b)))
    cv_var_sum = float(np.sum(0.5 * (va + vb)))
    vr = raw_var_sum / max(cv_var_sum, 1e-30) if raw_var_sum > 0.0 else 1.0
    return {
        "estimate": est,
        "stderr": se,
        "var_per_walk": 0.5 * (va + vb),
        "var_mean": var_est,
        "beta_mean": 0.5 * (beta_from_a + beta_from_b),
        "vr_walk": float(vr),
        "walks": int(n_tot),
    }


def _sd_batch(mesh: DirichletLBVH, queries: int, walks: int, *, seed: int, stream: int,
              walk_offset: int = 0, cell_offset: int = 0, field: int = 0) -> _SDBatch:
    s = int(seed) & ((1 << 64) - 1)
    return _SDBatch(
        int(queries), int(walks), int(walk_offset),
        s & 0xFFFFFFFF, (s >> 32) & 0xFFFFFFFF, int(stream),
        int(cell_offset), len(mesh.nodes), len(mesh.triangles), 0, 0, int(field),
    )


def sd_lbvh_offset(
    problem: AnisoDirichletProblem,
    mesh: DirichletLBVH,
    points: np.ndarray,
    normals: np.ndarray,
    triangle_ids: np.ndarray,
    ell: float,
    *,
    backend: str = "metal",
) -> tuple[np.ndarray, np.ndarray]:
    """Clamp surface normal offsets away from both the anisotropic box and opposite mesh faces."""
    pts = np.asarray(points, dtype=np.float32).reshape(-1, 3)
    nrm = np.asarray(normals, dtype=np.float32).reshape(-1, 3)
    tids = np.asarray(triangle_ids, dtype=np.int32).reshape(-1)
    q = np.empty(len(pts), dtype=SD_QUERY_DTYPE)
    q["point"] = pts
    q["limit"] = np.float32(ell)
    q["direction"] = nrm
    q["mode"] = SD_OFFSET
    q["triangle"] = tids
    hits = np.empty(len(pts), dtype=SD_HIT_DTYPE)
    p = problem._native()
    _sd_check(_sd_lib().sd_lbvh(
        byref(p), _sd_ptr(mesh.nodes), len(mesh.nodes),
        _sd_ptr(mesh.triangles), len(mesh.triangles),
        _sd_ptr(q), len(q), _sd_ptr(hits), _sd_cpu(backend),
    ))
    return hits["point"].astype(np.float64), hits["distance"].astype(np.float64)


def sd_spline_eval(spline: AnisoBSpline3D, points: np.ndarray, *, backend: str = "metal") -> np.ndarray:
    pts = np.asarray(points, dtype=np.float32).reshape(-1, 3)
    p_arr = np.empty(len(pts), dtype=SD_POINT_DTYPE)
    p_arr["point"] = pts
    p_arr["id"] = np.arange(len(pts), dtype=np.uint32)
    out = np.empty((len(pts), spline.fields, 5), dtype=np.float32)
    sp = spline._native()
    _sd_check(_sd_lib().sd_spline(
        byref(sp), _sd_ptr(spline.coefficients), spline.coefficients.size,
        _sd_ptr(p_arr), len(p_arr), _sd_ptr(out), _sd_cpu(backend),
    ))
    return out


def sd_box_primal_walks(
    problem: AnisoDirichletProblem,
    mesh: DirichletLBVH,
    walks: int,
    *,
    spline: AnisoBSpline3D | None = None,
    seed: int = 0,
    stream: int = 1,
    walk_offset: int = 0,
    weighted: bool = False,
    backend: str = "metal",
) -> DirichletWalkStats:
    t0 = time.perf_counter()
    n_cells = problem.total_cells
    p = problem._native()
    b = _sd_batch(mesh, n_cells, walks, seed=seed, stream=stream, walk_offset=walk_offset)
    sp = spline._native() if spline is not None else None
    out = np.empty((n_cells, 7), dtype=np.float64)
    _sd_check(_sd_lib().sd_walks(
        byref(p), byref(b), None, _sd_ptr(mesh.nodes), _sd_ptr(mesh.triangles),
        None, byref(sp) if sp is not None else None,
        _sd_ptr(spline.coefficients) if spline is not None else None,
        spline.coefficients.size if spline is not None else 0,
        out.ctypes.data_as(POINTER(c_double)), SD_FACE_START, int(weighted), _sd_cpu(backend),
    ))
    return DirichletWalkStats(int(walks), out, time.perf_counter() - t0)


def sd_box_primal_cv(
    problem: AnisoDirichletProblem,
    mesh: DirichletLBVH,
    walks: int,
    spline: AnisoBSpline3D,
    *,
    seed: int = 0,
    stream: int = 1,
    backend: str = "metal",
) -> tuple[DirichletWalkStats, DirichletWalkStats]:
    half = max(2, walks // 2)
    rem = max(2, walks - half)
    fa = sd_box_primal_walks(problem, mesh, half, spline=spline, seed=seed, stream=stream, walk_offset=0, backend=backend)
    fb = sd_box_primal_walks(problem, mesh, rem, spline=spline, seed=seed, stream=stream, walk_offset=half, backend=backend)
    return fa, fb


def sd_surface_nd_walks(
    problem: AnisoDirichletProblem,
    mesh: DirichletLBVH,
    offset_points: np.ndarray,
    walks: int,
    *,
    mode: str = "primal",
    e_box_grid: np.ndarray | None = None,
    spline: AnisoBSpline3D | None = None,
    query_ids: np.ndarray | None = None,
    seed: int = 0,
    stream: int = 2,
    walk_offset: int = 0,
    backend: str = "metal",
) -> DirichletWalkStats:
    t0 = time.perf_counter()
    pts = np.asarray(offset_points, dtype=np.float32).reshape(-1, 3)
    nq = len(pts)
    p_arr = np.empty(nq, dtype=SD_POINT_DTYPE)
    p_arr["point"] = pts
    p_arr["id"] = np.arange(nq, dtype=np.uint32) if query_ids is None else np.asarray(query_ids, dtype=np.uint32)

    if mode == "adjoint":
        if e_box_grid is None:
            raise ValueError("Adjoint walks require e_box_grid")
        grid = np.ascontiguousarray(e_box_grid, dtype=np.float32).ravel()
        prob = AnisoDirichletProblem(
            box_half=problem.box_half, k=problem.k, sigma=problem.sigma, h=problem.h,
            epsilon=problem.epsilon, flat_radius=problem.flat_radius, ell=problem.ell,
            inner_value=0.0, resolution=problem.resolution, max_steps=problem.max_steps,
        )
        weighted = 1
    else:
        grid = None
        prob = problem
        weighted = 0

    p = prob._native()
    b = _sd_batch(mesh, nq, walks, seed=seed, stream=stream, walk_offset=walk_offset)
    sp = spline._native() if spline is not None else None
    out = np.empty((nq, 7), dtype=np.float64)
    _sd_check(_sd_lib().sd_walks(
        byref(p), byref(b), _sd_ptr(p_arr), _sd_ptr(mesh.nodes), _sd_ptr(mesh.triangles),
        _sd_ptr(grid), byref(sp) if sp is not None else None,
        _sd_ptr(spline.coefficients) if spline is not None else None,
        spline.coefficients.size if spline is not None else 0,
        out.ctypes.data_as(POINTER(c_double)), SD_POINT_START, weighted, _sd_cpu(backend),
    ))
    return DirichletWalkStats(int(walks), out, time.perf_counter() - t0)


def sd_surface_nd_cv(
    problem: AnisoDirichletProblem,
    mesh: DirichletLBVH,
    offset_points: np.ndarray,
    walks: int,
    spline: AnisoBSpline3D,
    *,
    mode: str = "primal",
    e_box_grid: np.ndarray | None = None,
    query_ids: np.ndarray | None = None,
    seed: int = 0,
    stream: int = 2,
    backend: str = "metal",
) -> tuple[DirichletWalkStats, DirichletWalkStats]:
    half = max(2, walks // 2)
    rem = max(2, walks - half)
    fa = sd_surface_nd_walks(
        problem, mesh, offset_points, half, mode=mode, e_box_grid=e_box_grid,
        spline=spline, query_ids=query_ids, seed=seed, stream=stream, walk_offset=0, backend=backend,
    )
    fb = sd_surface_nd_walks(
        problem, mesh, offset_points, rem, mode=mode, e_box_grid=e_box_grid,
        spline=spline, query_ids=query_ids, seed=seed, stream=stream, walk_offset=half, backend=backend,
    )
    return fa, fb


def sd_diffwos_splat(
    problem: AnisoDirichletProblem,
    mesh: DirichletLBVH,
    u_ref_faces: np.ndarray,
    N_wos: int,
    *,
    seed: int = 0,
    stream: int = 1,
    backend: str = "metal",
) -> tuple[np.ndarray, np.ndarray, float]:
    """Faithful anisotropic-box DiffWoS (Miller et al., 2024): Eq. 13 + Eq. 20 U-stat splat."""
    t0 = time.perf_counter()
    ref = np.ascontiguousarray(u_ref_faces, dtype=np.float32).ravel()
    n_cells = problem.total_cells
    n_verts = len(mesh.vertices)
    counts = np.zeros(n_cells, dtype=np.uint32)
    grad = np.zeros((n_verts, 3), dtype=np.float64)
    p = problem._native()
    b = _sd_batch(mesh, n_cells, N_wos, seed=seed, stream=stream)
    _sd_check(_sd_lib().sd_diffwos(
        byref(p), byref(b), _sd_ptr(mesh.nodes), _sd_ptr(mesh.triangles),
        _sd_ptr(ref), n_verts, _sd_ptr(counts),
        grad.ctypes.data_as(POINTER(c_double)), _sd_cpu(backend),
    ))
    return grad, counts, time.perf_counter() - t0
