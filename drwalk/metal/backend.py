"""Python ctypes wrapper, auto-builder, and unified multi-BC LBVH builder for the 3D Metal engine."""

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
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import subprocess
import time
from typing import Any

import numpy as np
from scipy.linalg import solve_banded


class MetalError(RuntimeError):
    """Native initialization, Metal runtime compilation, or dispatch error."""


I3_START_POINTS = 0
I3_START_BOX_FACES = 1

I3_BC_ROBIN = 0
I3_BC_NEUMANN = 1
I3_BC_DIRICHLET = 2

_UINT32_MAX = 2**32 - 1
_METAL_DIR = Path(__file__).resolve().parent


def ensure_metal_built(target: str = "all") -> Path:
    """Build native Metal and C++ remeshing shared libraries in-place if missing."""
    lib_name = "libmesh_remesh.dylib" if target == "remesh" else "libicml3d_metal.dylib"
    lib_path = _METAL_DIR / lib_name
    if lib_path.is_file():
        return lib_path
    proc = subprocess.run(
        ["make", "-C", str(_METAL_DIR), target],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0 or not lib_path.is_file():
        raise MetalError(
            f"Failed to build {lib_path} via `make -C {_METAL_DIR} {target}`:\n"
            f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
        )
    return lib_path


class _Problem(Structure):
    _fields_ = [
        ("box_lo", c_float * 3),
        ("box_hi", c_float * 3),
        ("sigma", c_float),
        ("q_I", c_float),
        ("h_C", c_float),
        ("u_C", c_float),
        ("g_N", c_float),
        ("g_D", c_float),
        ("beta_box", c_float),
        ("outer_value", c_float),
        ("eps_box", c_float),
        ("eps_dir", c_float),
        ("flat_radius_box", c_float),
        ("flat_radius_obj", c_float),
        ("rr_threshold", c_float),
        ("max_steps", c_uint32),
        ("face_ru", c_uint32 * 6),
        ("face_rv", c_uint32 * 6),
        ("face_offset", c_uint32 * 6),
        ("total_cells", c_uint32),
        ("control_flags", c_uint32),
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
            "solid_nodes",
            "solid_triangles",
            "src_nodes",
            "src_triangles",
            "tiles",
            "tile_walks",
            "start_mode",
        )
    ]


class _Spline(Structure):
    _fields_ = [
        ("x_lo", c_float),
        ("x_hi", c_float),
        ("y_lo", c_float),
        ("y_hi", c_float),
        ("z_lo", c_float),
        ("z_hi", c_float),
        ("nx", c_uint32),
        ("ny", c_uint32),
        ("nz", c_uint32),
        ("level", c_float),
        ("pad0", c_uint32),
        ("pad1", c_uint32),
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
        ("bc_type", "<u4"),
    ]
)
POINT_DTYPE = np.dtype([("point", "<f4", 3), ("id", "<u4")])
STENCIL_DTYPE = np.dtype(
    [("points", "<f4", (4, 3)), ("weights", "<f4", 4), ("count", "<u4"), ("id", "<u4")]
)
RAY_QUERY_DTYPE = np.dtype(
    [("origin", "<f4", 3), ("limit", "<f4"), ("direction", "<f4", 3), ("ignore_tri", "<i4")]
)

assert sizeof(_Problem) == 160, f"Unexpected _Problem size: {sizeof(_Problem)}"
assert sizeof(_Batch) == 56, f"Unexpected _Batch size: {sizeof(_Batch)}"
assert sizeof(_Spline) == 48, f"Unexpected _Spline size: {sizeof(_Spline)}"
assert NODE_DTYPE.itemsize == 32
assert TRIANGLE_DTYPE.itemsize == 64
assert POINT_DTYPE.itemsize == 16
assert STENCIL_DTYPE.itemsize == 72
assert RAY_QUERY_DTYPE.itemsize == 32


@lru_cache(maxsize=1)
def _library() -> CDLL:
    path = ensure_metal_built(target="all")
    try:
        lib = CDLL(str(path))
    except OSError as exc:
        raise MetalError(f"Could not load {path}. Build it with `make -C {path.parent}`.") from exc
    u32, ptr = c_uint32, c_void_p
    lib.icml3d_last_error.restype = c_char_p
    lib.icml3d_device_info.argtypes = [ptr, u32]
    lib.icml3d_philox.argtypes = [ptr, u32, ptr, c_int]
    lib.icml3d_contains.argtypes = [ptr, u32, ptr, u32, ptr, u32, ptr, c_int]
    lib.icml3d_ray_dist.argtypes = [ptr, u32, ptr, u32, ptr, u32, ptr, c_int]
    lib.icml3d_signed_dist.argtypes = [ptr, u32, ptr, u32, ptr, u32, ptr, c_int]
    lib.icml3d_spline_eval.argtypes = [POINTER(_Spline), ptr, u32, ptr, u32, ptr, c_int]
    lib.icml3d_walks.argtypes = [
        POINTER(_Problem),
        POINTER(_Batch),
        ptr,
        ptr,
        ptr,
        ptr,
        ptr,
        ptr,
        ptr,
        c_int,
    ]
    lib.icml3d_stencil_walks.argtypes = [
        POINTER(_Problem),
        POINTER(_Batch),
        ptr,
        ptr,
        ptr,
        ptr,
        ptr,
        ptr,
        ptr,
        c_int,
    ]
    lib.icml3d_cv_walks.argtypes = [
        POINTER(_Problem),
        POINTER(_Batch),
        ptr,
        ptr,
        ptr,
        ptr,
        ptr,
        ptr,
        POINTER(_Spline),
        ptr,
        u32,
        ptr,
        c_int,
    ]
    lib.icml3d_cv_stencil_walks.argtypes = [
        POINTER(_Problem),
        POINTER(_Batch),
        ptr,
        ptr,
        ptr,
        ptr,
        ptr,
        ptr,
        POINTER(_Spline),
        ptr,
        u32,
        ptr,
        c_int,
    ]
    return lib


def _check(status: int) -> None:
    if status:
        err = _library().icml3d_last_error()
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
    _check(_library().icml3d_device_info(out, len(out)))
    return out.value.decode("utf-8")


def philox_test(
    counters: np.ndarray,
    keys: tuple[int, int] = (0, 0),
    *,
    backend: str = "metal",
) -> np.ndarray:
    """Evaluate Philox4x32-10 for (N, 4) uint32 counters and a 2-word key."""
    c = np.atleast_2d(np.asarray(counters, dtype=np.uint32))
    if c.ndim != 2 or c.shape[1] != 4 or not len(c):
        raise ValueError("Expected nonempty Philox counters with shape (N, 4)")
    queries = np.empty((len(c), 6), dtype=np.uint32)
    queries[:, :4] = c
    queries[:, 4] = np.uint32(keys[0])
    queries[:, 5] = np.uint32(keys[1])
    output = np.empty_like(c, order="C")
    _check(_library().icml3d_philox(_ptr(queries), len(queries), _ptr(output), _cpu_flag(backend)))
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
    """Morton-sorted binary BVH with 64-byte aligned precomputed-normal, adjacent, & BC-tagged tris."""

    nodes: np.ndarray
    triangles: np.ndarray
    vertex_count: int
    n_boundary_edges: int
    part_offsets: tuple[int, ...] = (0,)
    part_counts: tuple[int, ...] = (0,)

    @classmethod
    def build(cls, vertices: np.ndarray, faces: np.ndarray, *, bc_type: int = I3_BC_ROBIN) -> "LBVH":
        return cls.build_scene([(vertices, faces, int(bc_type))])

    @classmethod
    def build_scene(cls, parts: list[tuple[np.ndarray, np.ndarray, int]]) -> "LBVH":
        """Build one unified LBVH from multiple watertight meshes, each with its own BC tag."""
        if not parts:
            raise ValueError("parts must be nonempty")

        tri_chunks: list[np.ndarray] = []
        pos_chunks: list[np.ndarray] = []
        p64_chunks: list[np.ndarray] = []
        part_offsets: list[int] = []
        part_counts: list[int] = []
        total_verts = 0
        total_boundary = 0
        tri_offset = 0

        for vertices, faces, bc_type in parts:
            if int(bc_type) not in (I3_BC_ROBIN, I3_BC_NEUMANN, I3_BC_DIRICHLET):
                raise ValueError(f"Unsupported bc_type {bc_type}")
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

            positions = verts[f]
            p64 = positions.astype(np.float64)
            ab = p64[:, 1] - p64[:, 0]
            ac = p64[:, 2] - p64[:, 0]
            cross_prod = np.cross(ab, ac)
            norm_len = np.linalg.norm(cross_prod, axis=1)
            if np.any(~(norm_len > 0.0)):
                raise ValueError("Mesh contains degenerate triangles at FP32 precision")
            normals = (cross_prod / norm_len[:, None]).astype(np.float32)

            half_edge_to_tri: dict[tuple[int, int], int] = {}
            f_list = f.tolist()
            for tid, (va, vb, vc) in enumerate(f_list):
                half_edge_to_tri[(va, vb)] = tid
                half_edge_to_tri[(vb, vc)] = tid
                half_edge_to_tri[(vc, va)] = tid

            adjacent = np.full((count, 3), -1, dtype=np.int32)
            for tid, (va, vb, vc) in enumerate(f_list):
                for e, (u, w) in enumerate(((va, vb), (vb, vc), (vc, va))):
                    adj = half_edge_to_tri.get((w, u), -1)
                    if adj >= 0:
                        adjacent[tid, e] = adj + tri_offset
                    else:
                        total_boundary += 1

            tris = np.empty(count, dtype=TRIANGLE_DTYPE)
            tris["a"] = positions[:, 0]
            tris["b"] = positions[:, 1]
            tris["c"] = positions[:, 2]
            tris["n"] = normals
            tris["adjacent"] = adjacent
            tris["bc_type"] = np.uint32(bc_type)

            tri_chunks.append(tris)
            pos_chunks.append(positions)
            p64_chunks.append(p64)
            part_offsets.append(tri_offset)
            part_counts.append(count)
            tri_offset += count
            total_verts += len(verts)

        triangles = np.ascontiguousarray(np.concatenate(tri_chunks, axis=0))
        positions_all = np.concatenate(pos_chunks, axis=0)
        p64_all = np.concatenate(p64_chunks, axis=0)
        total_tris = len(triangles)

        bits = max(1, (total_tris - 1).bit_length())
        keys = _morton_codes(p64_all.mean(axis=1)).astype(np.uint64) << np.uint64(bits)
        keys |= np.arange(total_tris, dtype=np.uint64)
        order = np.argsort(keys)
        sorted_keys = keys[order].tolist()

        lower = positions_all.min(axis=1)
        upper = positions_all.max(axis=1)
        nodes = np.empty(2 * total_tris - 1, dtype=NODE_DTYPE)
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

        build_range(0, total_tris - 1)
        nodes.flags.writeable = False
        triangles.flags.writeable = False
        return cls(
            nodes=nodes,
            triangles=triangles,
            vertex_count=total_verts,
            n_boundary_edges=total_boundary,
            part_offsets=tuple(part_offsets),
            part_counts=tuple(part_counts),
        )


_PHYSICS_TO_BC_TYPE: dict[str, int] = {
    "source": I3_BC_ROBIN,
    "robin": I3_BC_ROBIN,
    "neumann": I3_BC_NEUMANN,
    "dirichlet": I3_BC_DIRICHLET,
}


def build_scene_lbvhs(
    scene: Any,
    meshes: dict[str, tuple[np.ndarray, np.ndarray]],
) -> tuple[LBVH, LBVH, dict[str, LBVH]]:
    """Build (solid_lv, src_lv, per_object_lvs) routed via scene.letter_for / scene.physics_of.

    ``solid_lv.part_offsets`` is canonically ``(off_robin, off_neumann, off_dirichlet)``.
    """
    l_src = scene.letter_for("source")
    l_rob = scene.letter_for("robin")
    l_neu = scene.letter_for("neumann")
    l_dir = scene.letter_for("dirichlet")
    keys = tuple(scene.physics_map.keys())
    lvs = {
        key: LBVH.build(*meshes[key], bc_type=_PHYSICS_TO_BC_TYPE[scene.physics_of(key)])
        for key in keys
    }
    src_lv = lvs[l_src]
    solid_lv = LBVH.build_scene([
        (*meshes[l_rob], I3_BC_ROBIN),
        (*meshes[l_neu], I3_BC_NEUMANN),
        (*meshes[l_dir], I3_BC_DIRICHLET),
    ])
    return solid_lv, src_lv, lvs


def mesh_contains(mesh: LBVH, points: np.ndarray, *, backend: str = "metal") -> np.ndarray:
    """Watertight 3-direction parity inside/outside test against an LBVH mesh."""
    if not isinstance(mesh, LBVH):
        raise TypeError("mesh must be an LBVH")
    buf = _point_buffer(points)
    out = np.empty(len(buf), dtype=np.uint32)
    _check(
        _library().icml3d_contains(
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
        _library().icml3d_ray_dist(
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


def mesh_signed_distance(mesh: LBVH, points: np.ndarray, *, backend: str = "metal") -> np.ndarray:
    """Exact signed Euclidean distance to a closed triangle mesh (< 0 inside, > 0 outside)."""
    if not isinstance(mesh, LBVH):
        raise TypeError("mesh must be an LBVH")
    pts = _points(points)
    out = np.empty(len(pts), dtype=np.float32)
    _check(
        _library().icml3d_signed_dist(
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


@dataclass(frozen=True)
class ICMLProblem:
    """Configuration for the unified homogeneous four-physics forward/adjoint walk solver."""

    box_lo: tuple[float, float, float] = (-0.72, -0.080, -0.230)
    box_hi: tuple[float, float, float] = (0.72, 0.080, 0.230)

    sigma: float = 36.0
    q_I: float = 1470.0
    h_C: float = 40.0
    u_C: float = 2.70
    g_N: float = 32.2
    g_D: float = 1.70
    beta_box: float = 25.0
    outer_value: float = 0.0

    eps_box: float = 2e-6
    eps_dir: float = 2e-6
    flat_radius_box: float = 0.025
    flat_radius_obj: float = 0.008
    rr_threshold: float = 0.25
    max_steps: int = 8192

    face_res: tuple[tuple[int, int], ...] = (
        (10, 24),
        (10, 24),
        (72, 24),
        (72, 24),
        (72, 10),
        (72, 10),
    )
    source_x_range: tuple[float, float] = (-0.72, -0.36)
    center_shell: bool = True
    analytic_neumann: bool = True

    @property
    def face_offsets(self) -> tuple[int, ...]:
        offs = []
        acc = 0
        for ru, rv in self.face_res:
            offs.append(acc)
            acc += int(ru) * int(rv)
        return tuple(offs)

    @property
    def total_cells(self) -> int:
        return sum(int(ru) * int(rv) for ru, rv in self.face_res)

    @classmethod
    def from_scene(
        cls,
        scene: Any,
        *,
        q_I: float | None = None,
        h_C: float | None = None,
        u_C: float | None = None,
        g_N: float | None = None,
        g_D: float | None = None,
        beta_box: float | None = None,
        eps_dir: float = 2e-6,
        center_shell: bool = True,
        analytic_neumann: bool = True,
        flat_radius_box: float = 0.025,
        flat_radius_obj: float = 0.008,
        rr_threshold: float = 0.25,
        max_steps: int = 8192,
    ) -> "ICMLProblem":
        return cls(
            box_lo=scene.box_lo,
            box_hi=scene.box_hi,
            sigma=scene.sigma,
            q_I=scene.q_I if q_I is None else float(q_I),
            h_C=scene.h_C if h_C is None else float(h_C),
            u_C=scene.u_C if u_C is None else float(u_C),
            g_N=scene.g_N if g_N is None else float(g_N),
            g_D=scene.g_D if g_D is None else float(g_D),
            beta_box=scene.beta_box if beta_box is None else float(beta_box),
            outer_value=scene.outer_value,
            eps_dir=float(eps_dir),
            center_shell=bool(center_shell),
            analytic_neumann=bool(analytic_neumann),
            flat_radius_box=float(flat_radius_box),
            flat_radius_obj=float(flat_radius_obj),
            rr_threshold=float(rr_threshold),
            max_steps=int(max_steps),
            face_res=scene.face_res,
            source_x_range=scene.source_slot_x_range,
        )

    @classmethod
    def adjoint_from_scene(
        cls,
        scene: Any,
        *,
        h_C: float | None = None,
        beta_box: float | None = None,
        eps_dir: float = 2e-6,
        center_shell: bool = True,
        analytic_neumann: bool = True,
        flat_radius_box: float = 0.025,
        flat_radius_obj: float = 0.008,
        rr_threshold: float = 0.25,
        max_steps: int = 8192,
    ) -> "ICMLProblem":
        """Shared source-free adjoint problem (q_I=0, u_C=0, g_N=0, g_D=0, outer_value=0)."""
        return cls(
            box_lo=scene.box_lo,
            box_hi=scene.box_hi,
            sigma=scene.sigma,
            q_I=0.0,
            h_C=scene.h_C if h_C is None else float(h_C),
            u_C=0.0,
            g_N=0.0,
            g_D=0.0,
            beta_box=scene.beta_box if beta_box is None else float(beta_box),
            outer_value=0.0,
            eps_dir=float(eps_dir),
            center_shell=bool(center_shell),
            analytic_neumann=bool(analytic_neumann),
            flat_radius_box=float(flat_radius_box),
            flat_radius_obj=float(flat_radius_obj),
            rr_threshold=float(rr_threshold),
            max_steps=int(max_steps),
            face_res=scene.face_res,
            source_x_range=scene.source_slot_x_range,
        )

    def _native(self) -> _Problem:
        if len(self.face_res) != 6:
            raise ValueError(f"Expected 6 face resolutions, got {len(self.face_res)}")
        ru = [int(r[0]) for r in self.face_res]
        rv = [int(r[1]) for r in self.face_res]
        offs = list(self.face_offsets)
        tot = self.total_cells
        return _Problem(
            box_lo=(c_float * 3)(*self.box_lo),
            box_hi=(c_float * 3)(*self.box_hi),
            sigma=float(self.sigma),
            q_I=float(self.q_I),
            h_C=float(self.h_C),
            u_C=float(self.u_C),
            g_N=float(self.g_N),
            g_D=float(self.g_D),
            beta_box=float(self.beta_box),
            outer_value=float(self.outer_value),
            eps_box=float(self.eps_box),
            eps_dir=float(self.eps_dir),
            flat_radius_box=float(self.flat_radius_box),
            flat_radius_obj=float(self.flat_radius_obj),
            rr_threshold=float(self.rr_threshold),
            max_steps=int(self.max_steps),
            face_ru=(c_uint32 * 6)(*ru),
            face_rv=(c_uint32 * 6)(*rv),
            face_offset=(c_uint32 * 6)(*offs),
            total_cells=int(tot),
            control_flags=int(bool(self.center_shell)) | (int(bool(self.analytic_neumann)) << 1),
        )


def _validate_robin_grid(
    robin_grid: np.ndarray | list[np.ndarray] | None,
    problem: ICMLProblem,
) -> np.ndarray | None:
    if robin_grid is None:
        return None
    if isinstance(robin_grid, (list, tuple)):
        if len(robin_grid) != 6:
            raise ValueError(f"Expected 6 face grids, got {len(robin_grid)}")
        chunks = []
        for f_idx, (arr, (ru, rv)) in enumerate(zip(robin_grid, problem.face_res)):
            a = np.asarray(arr, dtype=np.float32)
            if a.shape != (int(ru), int(rv)):
                raise ValueError(f"Face {f_idx} expected shape {(ru, rv)}, got {a.shape}")
            chunks.append(a.ravel())
        grid = np.ascontiguousarray(np.concatenate(chunks), dtype=np.float32)
    else:
        grid = np.ascontiguousarray(robin_grid, dtype=np.float32).ravel()
    if len(grid) != problem.total_cells or not np.isfinite(grid).all():
        raise ValueError(f"Expected finite flat robin_grid of length {problem.total_cells}, got {grid.shape}")
    return grid


@dataclass(frozen=True)
class WalkTelemetry:
    """Per-query estimates and aggregate telemetry from a forward walk dispatch."""

    walks: int
    moments: np.ndarray  # shape (..., 5): [sum_y, sum_yy, total_steps, truncations, bad_weights]
    elapsed_s: float
    walks_per_query: np.ndarray | None = None

    @property
    def _n_walks(self) -> np.ndarray | float:
        if self.walks_per_query is None:
            return float(self.walks)
        return np.asarray(self.walks_per_query, dtype=np.float64)

    @property
    def mean(self) -> np.ndarray:
        return self.moments[..., 0] / self._n_walks

    @property
    def variance(self) -> np.ndarray:
        n = self._n_walks
        m = self.mean
        return np.maximum(0.0, self.moments[..., 1] - n * m * m) / np.maximum(1.0, n - 1.0)

    @property
    def stderr(self) -> np.ndarray:
        return np.sqrt(self.variance / self._n_walks)

    @property
    def total_walks(self) -> int:
        if self.walks_per_query is not None:
            return int(np.sum(self.walks_per_query))
        return int(np.prod(self.moments.shape[:-1])) * self.walks

    @property
    def mean_steps(self) -> float:
        return float(self.moments[..., 2].sum()) / max(1, self.total_walks)

    @property
    def truncations(self) -> int:
        return int(round(float(self.moments[..., 3].sum())))

    @property
    def bad_weights(self) -> int:
        return int(round(float(self.moments[..., 4].sum())))

    @property
    def walks_per_sec(self) -> float:
        return self.total_walks / max(1e-9, self.elapsed_s)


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
class BSpline3D:
    """Single-domain FP32 tensor-product cardinal cubic B-spline on [box_lo, box_hi]."""

    box_lo: tuple[float, float, float]
    box_hi: tuple[float, float, float]
    nx: int
    ny: int
    nz: int
    level: float
    coefficients: np.ndarray

    @classmethod
    def from_samples(
        cls,
        u_zyx: np.ndarray,
        box_or_scene: Any,
        *,
        box_hi: tuple[float, float, float] | None = None,
    ) -> "BSpline3D":
        """Build 3D cubic B-spline from inclusive equispaced (nz, ny, nx) nodal array."""
        if box_hi is None:
            lo = tuple(float(v) for v in box_or_scene.box_lo)
            hi = tuple(float(v) for v in box_or_scene.box_hi)
        else:
            lo = tuple(float(v) for v in box_or_scene)
            hi = tuple(float(v) for v in box_hi)
        arr = np.asarray(u_zyx, dtype=np.float64)
        if arr.ndim != 3:
            raise ValueError(f"Expected 3D (nz, ny, nx) array, got {arr.shape}")
        nz, ny, nx = arr.shape
        if min(nz, ny, nx) < 4 or max(nz, ny, nx) > 2048:
            raise ValueError(f"Spline node dimensions must be in [4, 2048], got {(nz, ny, nx)}")
        if not np.isfinite(arr).all():
            raise ValueError("Spline sample grid must be finite")
        level = float(arr[nz // 2, ny // 2, nx // 2])
        c = arr - level
        for axis in (2, 1, 0):
            c = _prefilter_cubic(c, axis)
        packed = np.ascontiguousarray(c.ravel(), dtype=np.float32)
        if not np.isfinite(packed).all():
            raise ValueError("Prefiltered spline coefficients overflowed FP32")
        packed.flags.writeable = False
        return cls(
            box_lo=lo,
            box_hi=hi,
            nx=int(nx),
            ny=int(ny),
            nz=int(nz),
            level=float(np.float32(level)),
            coefficients=packed,
        )

    def _native(self) -> _Spline:
        return _Spline(
            x_lo=self.box_lo[0],
            x_hi=self.box_hi[0],
            y_lo=self.box_lo[1],
            y_hi=self.box_hi[1],
            z_lo=self.box_lo[2],
            z_hi=self.box_hi[2],
            nx=self.nx,
            ny=self.ny,
            nz=self.nz,
            level=self.level,
            pad0=0,
            pad1=0,
        )


def eval_spline3(spline: BSpline3D, points: np.ndarray, *, backend: str = "metal") -> np.ndarray:
    """Evaluate 3D cubic B-spline returning (N, 5) float32 [val, dx, dy, dz, lap]."""
    if not isinstance(spline, BSpline3D):
        raise TypeError("spline must be a BSpline3D")
    pts = _points(points)
    sp_native = spline._native()
    out = np.empty((len(pts), 5), dtype=np.float32)
    _check(
        _library().icml3d_spline_eval(
            byref(sp_native),
            _ptr(spline.coefficients),
            len(spline.coefficients),
            _ptr(pts),
            len(pts),
            _ptr(out),
            _cpu_flag(backend),
        )
    )
    return out


@dataclass(frozen=True)
class CVWalkTelemetry:
    """FP64 accumulated per-query paired control-variate walk moments (..., 8)."""

    walks: int
    moments: np.ndarray
    elapsed_s: float
    walks_per_query: np.ndarray | None = None

    @property
    def _n_walks(self) -> np.ndarray | float:
        if self.walks_per_query is None:
            return float(self.walks)
        return np.asarray(self.walks_per_query, dtype=np.float64)

    @property
    def mean_y(self) -> np.ndarray:
        return self.moments[..., 0] / self._n_walks

    @property
    def mean_c(self) -> np.ndarray:
        return self.moments[..., 1] / self._n_walks

    @property
    def var_y(self) -> np.ndarray:
        n = self._n_walks
        my = self.mean_y
        return np.maximum(0.0, self.moments[..., 2] - n * my * my) / np.maximum(1.0, n - 1.0)

    @property
    def var_c(self) -> np.ndarray:
        n = self._n_walks
        mc = self.mean_c
        return np.maximum(0.0, self.moments[..., 3] - n * mc * mc) / np.maximum(1.0, n - 1.0)

    @property
    def cov_yc(self) -> np.ndarray:
        n = self._n_walks
        return (self.moments[..., 4] - n * self.mean_y * self.mean_c) / np.maximum(1.0, n - 1.0)

    @property
    def var_diff(self) -> np.ndarray:
        n = self._n_walks
        md = self.mean_y - self.mean_c
        sum_dd = self.moments[..., 2] + self.moments[..., 3] - 2.0 * self.moments[..., 4]
        return np.maximum(0.0, sum_dd - n * md * md) / np.maximum(1.0, n - 1.0)

    @property
    def stderr_y(self) -> np.ndarray:
        return np.sqrt(self.var_y / self._n_walks)

    @property
    def stderr_c(self) -> np.ndarray:
        return np.sqrt(self.var_c / self._n_walks)

    @property
    def total_walks(self) -> int:
        if self.walks_per_query is not None:
            return int(np.sum(self.walks_per_query))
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


def _run_walks(
    problem: ICMLProblem,
    walks: int,
    *,
    solid_mesh: LBVH | None,
    src_mesh: LBVH | None,
    points: np.ndarray | None,
    robin_grid: np.ndarray | list[np.ndarray] | None,
    start_mode: int,
    queries: int,
    cell_offset: int = 0,
    seed: int = 0,
    stream: int = 0,
    walk_offset: int = 0,
    backend: str = "metal",
) -> WalkTelemetry:
    if solid_mesh is not None and not isinstance(solid_mesh, LBVH):
        raise TypeError("solid_mesh must be an LBVH or None")
    if src_mesh is not None and not isinstance(src_mesh, LBVH):
        raise TypeError("src_mesh must be an LBVH or None")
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
        solid_nodes=0 if solid_mesh is None else len(solid_mesh.nodes),
        solid_triangles=0 if solid_mesh is None else len(solid_mesh.triangles),
        src_nodes=0 if src_mesh is None else len(src_mesh.nodes),
        src_triangles=0 if src_mesh is None else len(src_mesh.triangles),
        tiles=0,
        tile_walks=0,
        start_mode=int(start_mode),
    )
    moments = np.empty((queries, 5), dtype=np.float64)
    sn = None if solid_mesh is None else solid_mesh.nodes
    st = None if solid_mesh is None else solid_mesh.triangles
    vn = None if src_mesh is None else src_mesh.nodes
    vt = None if src_mesh is None else src_mesh.triangles

    t0 = time.perf_counter()
    _check(
        _library().icml3d_walks(
            byref(p_native),
            byref(batch),
            _ptr(points),
            _ptr(sn),
            _ptr(st),
            _ptr(vn),
            _ptr(vt),
            _ptr(grid),
            _ptr(moments),
            _cpu_flag(backend),
        )
    )
    elapsed = time.perf_counter() - t0
    if not np.isfinite(moments).all():
        raise MetalError("Non-finite moments encountered in icml3d_walks")
    return WalkTelemetry(walks=int(walks), moments=moments, elapsed_s=elapsed)


def eval_points(
    problem: ICMLProblem,
    points: np.ndarray,
    walks: int,
    *,
    solid_mesh: LBVH | None = None,
    src_mesh: LBVH | None = None,
    robin_grid: np.ndarray | list[np.ndarray] | None = None,
    query_ids: np.ndarray | None = None,
    seed: int = 0,
    stream: int = 0,
    walk_offset: int = 0,
    backend: str = "metal",
) -> WalkTelemetry:
    """Evaluate u(x) (or adjoint lambda(x)) at arbitrary 3D points."""
    pt_buf = _point_buffer(points, query_ids=query_ids)
    return _run_walks(
        problem,
        walks,
        solid_mesh=solid_mesh,
        src_mesh=src_mesh,
        points=pt_buf,
        robin_grid=robin_grid,
        start_mode=I3_START_POINTS,
        queries=len(pt_buf),
        seed=seed,
        stream=stream,
        walk_offset=walk_offset,
        backend=backend,
    )


def slot_x_box_cell_ranges(
    problem: ICMLProblem,
    x_range: tuple[float, float],
) -> list[tuple[int, int]]:
    """Return contiguous (cell_offset, count) slices covering all box face cells in [x_lo, x_hi]."""
    x0, x1 = float(problem.box_lo[0]), float(problem.box_hi[0])
    x_lo, x_hi = float(x_range[0]), float(x_range[1])
    if x_lo > x_hi:
        raise ValueError(f"Invalid x_range {x_range}: expected x_lo <= x_hi")
    span = max(x1 - x0, 1e-12)
    offs = problem.face_offsets
    ranges: list[tuple[int, int]] = []
    if x_lo <= x0 + 1e-9 and x_hi > x0 + 1e-9:
        ru0, rv0 = problem.face_res[0]
        ranges.append((int(offs[0]), int(ru0) * int(rv0)))
    if x_hi >= x1 - 1e-9 and x_lo < x1 - 1e-9:
        ru1, rv1 = problem.face_res[1]
        ranges.append((int(offs[1]), int(ru1) * int(rv1)))
    f0 = max(0.0, min(1.0, (x_lo - x0) / span))
    f1 = max(0.0, min(1.0, (x_hi - x0) / span))
    for f_idx in (2, 3, 4, 5):
        ru, rv = problem.face_res[f_idx]
        iu0 = int(round(f0 * int(ru)))
        iu1 = int(round(f1 * int(ru)))
        if iu1 > iu0:
            ranges.append((int(offs[f_idx]) + iu0 * int(rv), (iu1 - iu0) * int(rv)))
    return ranges


def eval_box_faces(
    problem: ICMLProblem,
    walks: int,
    *,
    solid_mesh: LBVH | None = None,
    src_mesh: LBVH | None = None,
    robin_grid: np.ndarray | list[np.ndarray] | None = None,
    seed: int = 0,
    stream: int = 0,
    walk_offset: int = 0,
    slot_src_mult: int = 1,
    slot_x_range: tuple[float, float] | None = None,
    backend: str = "metal",
) -> WalkTelemetry:
    """Evaluate jittered cell-averaged u across all 6 outer box faces (flat total_cells)."""
    mult = int(slot_src_mult)
    if mult < 1:
        raise ValueError(f"slot_src_mult must be >= 1, got {mult}")
    eff_x_range = problem.source_x_range if slot_x_range is None else (float(slot_x_range[0]), float(slot_x_range[1]))
    base = _run_walks(
        problem,
        walks,
        solid_mesh=solid_mesh,
        src_mesh=src_mesh,
        points=None,
        robin_grid=robin_grid,
        start_mode=I3_START_BOX_FACES,
        queries=problem.total_cells,
        cell_offset=0,
        seed=seed,
        stream=stream,
        walk_offset=walk_offset,
        backend=backend,
    )
    if mult == 1:
        return base
    moments = base.moments.copy()
    wpq = np.full(problem.total_cells, int(walks), dtype=np.int64)
    extra_walks = int(walks) * (mult - 1)
    total_s = base.elapsed_s
    for c_off, n_q in slot_x_box_cell_ranges(problem, eff_x_range):
        sub = _run_walks(
            problem,
            extra_walks,
            solid_mesh=solid_mesh,
            src_mesh=src_mesh,
            points=None,
            robin_grid=robin_grid,
            start_mode=I3_START_BOX_FACES,
            queries=n_q,
            cell_offset=c_off,
            seed=seed,
            stream=stream,
            walk_offset=int(walk_offset) + int(walks),
            backend=backend,
        )
        moments[c_off : c_off + n_q] += sub.moments
        wpq[c_off : c_off + n_q] += extra_walks
        total_s += sub.elapsed_s
    return WalkTelemetry(walks=int(walks), moments=moments, elapsed_s=total_s, walks_per_query=wpq)


def eval_stencil(
    problem: ICMLProblem,
    points: np.ndarray,
    weights: np.ndarray,
    walks: int,
    *,
    solid_mesh: LBVH | None = None,
    src_mesh: LBVH | None = None,
    robin_grid: np.ndarray | list[np.ndarray] | None = None,
    query_ids: np.ndarray | None = None,
    seed: int = 0,
    stream: int = 0,
    walk_offset: int = 0,
    backend: str = "metal",
) -> WalkTelemetry:
    """Evaluate CRN-paired linear combinations sum_j w_j f(p_j) for 1 <= K <= 4."""
    if solid_mesh is not None and not isinstance(solid_mesh, LBVH):
        raise TypeError("solid_mesh must be an LBVH or None")
    if src_mesh is not None and not isinstance(src_mesh, LBVH):
        raise TypeError("src_mesh must be an LBVH or None")
    if walks < 1 or walks > _UINT32_MAX:
        raise ValueError("walks must be a positive uint32 integer")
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
    ids = np.arange(q_count, dtype=np.uint32) if query_ids is None else np.asarray(query_ids, dtype=np.uint32)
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
        solid_nodes=0 if solid_mesh is None else len(solid_mesh.nodes),
        solid_triangles=0 if solid_mesh is None else len(solid_mesh.triangles),
        src_nodes=0 if src_mesh is None else len(src_mesh.nodes),
        src_triangles=0 if src_mesh is None else len(src_mesh.triangles),
        tiles=0,
        tile_walks=0,
        start_mode=I3_START_POINTS,
    )
    moments = np.empty((q_count, 5), dtype=np.float64)
    sn = None if solid_mesh is None else solid_mesh.nodes
    st = None if solid_mesh is None else solid_mesh.triangles
    vn = None if src_mesh is None else src_mesh.nodes
    vt = None if src_mesh is None else src_mesh.triangles

    t0 = time.perf_counter()
    _check(
        _library().icml3d_stencil_walks(
            byref(p_native),
            byref(batch),
            _ptr(st_buf),
            _ptr(sn),
            _ptr(st),
            _ptr(vn),
            _ptr(vt),
            _ptr(grid),
            _ptr(moments),
            _cpu_flag(backend),
        )
    )
    elapsed = time.perf_counter() - t0
    if not np.isfinite(moments).all():
        raise MetalError("Non-finite moments encountered in icml3d_stencil_walks")
    return WalkTelemetry(walks=int(walks), moments=moments, elapsed_s=elapsed)


def _run_cv_walks(
    problem: ICMLProblem,
    walks: int,
    *,
    solid_mesh: LBVH | None,
    src_mesh: LBVH | None,
    points: np.ndarray | None,
    robin_grid: np.ndarray | list[np.ndarray] | None,
    spline: BSpline3D | None,
    start_mode: int,
    queries: int,
    cell_offset: int = 0,
    seed: int = 0,
    stream: int = 0,
    walk_offset: int = 0,
    backend: str = "metal",
) -> CVWalkTelemetry:
    if solid_mesh is not None and not isinstance(solid_mesh, LBVH):
        raise TypeError("solid_mesh must be an LBVH or None")
    if src_mesh is not None and not isinstance(src_mesh, LBVH):
        raise TypeError("src_mesh must be an LBVH or None")
    if spline is not None and not isinstance(spline, BSpline3D):
        raise TypeError("spline must be a BSpline3D or None")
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
        solid_nodes=0 if solid_mesh is None else len(solid_mesh.nodes),
        solid_triangles=0 if solid_mesh is None else len(solid_mesh.triangles),
        src_nodes=0 if src_mesh is None else len(src_mesh.nodes),
        src_triangles=0 if src_mesh is None else len(src_mesh.triangles),
        tiles=0,
        tile_walks=0,
        start_mode=int(start_mode),
    )
    moments = np.empty((queries, 8), dtype=np.float64)
    sn = None if solid_mesh is None else solid_mesh.nodes
    st = None if solid_mesh is None else solid_mesh.triangles
    vn = None if src_mesh is None else src_mesh.nodes
    vt = None if src_mesh is None else src_mesh.triangles
    sp_native = None if spline is None else spline._native()
    sp_ref = None if sp_native is None else byref(sp_native)
    sp_coeff = None if spline is None else spline.coefficients
    coeff_count = 0 if spline is None else len(spline.coefficients)

    t0 = time.perf_counter()
    _check(
        _library().icml3d_cv_walks(
            byref(p_native),
            byref(batch),
            _ptr(points),
            _ptr(sn),
            _ptr(st),
            _ptr(vn),
            _ptr(vt),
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
        raise MetalError("Non-finite moments encountered in icml3d_cv_walks")
    return CVWalkTelemetry(walks=int(walks), moments=moments, elapsed_s=elapsed)


def eval_points_cv(
    problem: ICMLProblem,
    points: np.ndarray,
    walks: int,
    *,
    solid_mesh: LBVH | None = None,
    src_mesh: LBVH | None = None,
    robin_grid: np.ndarray | list[np.ndarray] | None = None,
    spline: BSpline3D | None = None,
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
        solid_mesh=solid_mesh,
        src_mesh=src_mesh,
        points=buf,
        robin_grid=robin_grid,
        spline=spline,
        start_mode=I3_START_POINTS,
        queries=len(buf),
        seed=seed,
        stream=stream,
        walk_offset=walk_offset,
        backend=backend,
    )


def eval_box_faces_cv(
    problem: ICMLProblem,
    walks: int,
    *,
    solid_mesh: LBVH | None = None,
    src_mesh: LBVH | None = None,
    robin_grid: np.ndarray | list[np.ndarray] | None = None,
    spline: BSpline3D | None = None,
    seed: int = 0,
    stream: int = 0,
    walk_offset: int = 0,
    slot_src_mult: int = 1,
    slot_x_range: tuple[float, float] | None = None,
    backend: str = "metal",
) -> CVWalkTelemetry:
    """Evaluate jittered cell-averaged CV walks on all 6 outer box faces (flat total_cells)."""
    mult = int(slot_src_mult)
    if mult < 1:
        raise ValueError(f"slot_src_mult must be >= 1, got {mult}")
    eff_x_range = problem.source_x_range if slot_x_range is None else (float(slot_x_range[0]), float(slot_x_range[1]))
    base = _run_cv_walks(
        problem,
        walks,
        solid_mesh=solid_mesh,
        src_mesh=src_mesh,
        points=None,
        robin_grid=robin_grid,
        spline=spline,
        start_mode=I3_START_BOX_FACES,
        queries=problem.total_cells,
        cell_offset=0,
        seed=seed,
        stream=stream,
        walk_offset=walk_offset,
        backend=backend,
    )
    if mult == 1:
        return base
    moments = base.moments.copy()
    wpq = np.full(problem.total_cells, int(walks), dtype=np.int64)
    extra_walks = int(walks) * (mult - 1)
    total_s = base.elapsed_s
    for c_off, n_q in slot_x_box_cell_ranges(problem, eff_x_range):
        sub = _run_cv_walks(
            problem,
            extra_walks,
            solid_mesh=solid_mesh,
            src_mesh=src_mesh,
            points=None,
            robin_grid=robin_grid,
            spline=spline,
            start_mode=I3_START_BOX_FACES,
            queries=n_q,
            cell_offset=c_off,
            seed=seed,
            stream=stream,
            walk_offset=int(walk_offset) + int(walks),
            backend=backend,
        )
        moments[c_off : c_off + n_q] += sub.moments
        wpq[c_off : c_off + n_q] += extra_walks
        total_s += sub.elapsed_s
    return CVWalkTelemetry(walks=int(walks), moments=moments, elapsed_s=total_s, walks_per_query=wpq)


def eval_stencil_cv(
    problem: ICMLProblem,
    points: np.ndarray,
    weights: np.ndarray,
    walks: int,
    *,
    solid_mesh: LBVH | None = None,
    src_mesh: LBVH | None = None,
    robin_grid: np.ndarray | list[np.ndarray] | None = None,
    spline: BSpline3D | None = None,
    query_ids: np.ndarray | None = None,
    seed: int = 0,
    stream: int = 0,
    walk_offset: int = 0,
    backend: str = "metal",
) -> CVWalkTelemetry:
    """Evaluate paired CRN stencil CV walks for points (Q, K, 3) and weights (Q, K) or (K,)."""
    if solid_mesh is not None and not isinstance(solid_mesh, LBVH):
        raise TypeError("solid_mesh must be an LBVH or None")
    if src_mesh is not None and not isinstance(src_mesh, LBVH):
        raise TypeError("src_mesh must be an LBVH or None")
    if spline is not None and not isinstance(spline, BSpline3D):
        raise TypeError("spline must be a BSpline3D or None")
    if walks < 1 or walks > _UINT32_MAX:
        raise ValueError("walks must be a positive uint32 integer")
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
    ids = np.arange(q_count, dtype=np.uint32) if query_ids is None else np.asarray(query_ids, dtype=np.uint32)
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
        solid_nodes=0 if solid_mesh is None else len(solid_mesh.nodes),
        solid_triangles=0 if solid_mesh is None else len(solid_mesh.triangles),
        src_nodes=0 if src_mesh is None else len(src_mesh.nodes),
        src_triangles=0 if src_mesh is None else len(src_mesh.triangles),
        tiles=0,
        tile_walks=0,
        start_mode=I3_START_POINTS,
    )
    moments = np.empty((q_count, 8), dtype=np.float64)
    sn = None if solid_mesh is None else solid_mesh.nodes
    st = None if solid_mesh is None else solid_mesh.triangles
    vn = None if src_mesh is None else src_mesh.nodes
    vt = None if src_mesh is None else src_mesh.triangles
    sp_native = None if spline is None else spline._native()
    sp_ref = None if sp_native is None else byref(sp_native)
    sp_coeff = None if spline is None else spline.coefficients
    coeff_count = 0 if spline is None else len(spline.coefficients)

    t0 = time.perf_counter()
    _check(
        _library().icml3d_cv_stencil_walks(
            byref(p_native),
            byref(batch),
            _ptr(st_buf),
            _ptr(sn),
            _ptr(st),
            _ptr(vn),
            _ptr(vt),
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
        raise MetalError("Non-finite moments encountered in icml3d_cv_stencil_walks")
    return CVWalkTelemetry(walks=int(walks), moments=moments, elapsed_s=elapsed)


def cross_fit_cv(
    tel: CVWalkTelemetry,
    *,
    beta_max: float = 1.25,
    fixed_beta: float | None = None,
) -> dict[str, object]:
    """Fit beta on the opposite query parity fold and apply Y - beta * C to each query."""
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
    var_cv = np.maximum(0.0, betas * vd + (1.0 - betas) * vy + betas * (betas - 1.0) * vc)
    n_w = (
        float(tel.walks)
        if tel.walks_per_query is None
        else np.asarray(tel.walks_per_query, dtype=np.float64).ravel()
    )
    stderr = np.sqrt(var_cv / n_w)
    mean_vy = float(np.mean(vy))
    mean_vcv = float(np.mean(var_cv))
    vr_walk = mean_vy / mean_vcv if mean_vcv > 0.0 else (np.inf if mean_vy > 0.0 else 1.0)
    return {
        "estimate": est.reshape(shape),
        "stderr": stderr.reshape(shape),
        "var_cv": var_cv.reshape(shape),
        "betas": betas.reshape(shape),
        "beta_even": b_even,
        "beta_odd": b_odd,
        "beta_mean": 0.5 * (b_even + b_odd),
        "vr_walk": float(vr_walk),
    }
