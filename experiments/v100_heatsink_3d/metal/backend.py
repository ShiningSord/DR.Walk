"""Python ctypes wrapper, top-surface LBVH builder, and cubic B-spline lifter for V100 Metal WoSt."""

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

import numpy as np
from scipy.linalg import solve_banded

from drwalk.sobolev_lift import dct2_filter_3d

from ..fem_oracle import HeatsinkSpec
from ..v100_floorplan import PowerMacro


class MetalError(RuntimeError):
    """Native Metal initialization, compilation, or dispatch failure."""


_UINT32_MAX = 2**32 - 1


class _HSProblem(Structure):
    _fields_ = [
        ("lx", c_float),
        ("ly", c_float),
        ("z_hi", c_float),
        ("mu_top", c_float),
        ("eps_box", c_float),
        ("flat_radius_bot", c_float),
        ("flat_radius_top", c_float),
        ("rr_threshold", c_float),
        ("n_macros", c_uint32),
        ("bot_res_x", c_uint32),
        ("bot_res_y", c_uint32),
        ("max_steps", c_uint32),
        ("pad0", c_uint32),
        ("pad1", c_uint32),
        ("pad2", c_uint32),
        ("pad3", c_uint32),
    ]


class _HSBatch(Structure):
    _fields_ = [
        (name, c_uint32)
        for name in (
            "queries",
            "walks",
            "walk_offset",
            "seed_lo",
            "seed_hi",
            "stream",
            "nodes",
            "triangles",
            "tiles",
            "tile_walks",
            "pad0",
            "pad1",
        )
    ]


class _HSSpline(Structure):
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
MACRO_DTYPE = np.dtype(
    [
        ("x0", "<f4"),
        ("x1", "<f4"),
        ("y0", "<f4"),
        ("y1", "<f4"),
        ("flux_norm", "<f4"),
        ("pad0", "<f4"),
        ("pad1", "<f4"),
        ("pad2", "<f4"),
    ]
)

assert sizeof(_HSProblem) == 64
assert sizeof(_HSBatch) == 48
assert sizeof(_HSSpline) == 48
assert NODE_DTYPE.itemsize == 32
assert TRIANGLE_DTYPE.itemsize == 64
assert POINT_DTYPE.itemsize == 16
assert STENCIL_DTYPE.itemsize == 72
assert RAY_QUERY_DTYPE.itemsize == 32
assert MACRO_DTYPE.itemsize == 32


def ensure_metal_built(*, rebuild: bool = False) -> Path:
    """Ensure ``libheatsink3d_metal.dylib`` is built and return its path."""
    metal_dir = Path(__file__).resolve().parent
    lib_path = metal_dir / "libheatsink3d_metal.dylib"
    if rebuild or not lib_path.is_file():
        cmd = ["make", "-C", str(metal_dir), "clean", "all"] if rebuild else ["make", "-C", str(metal_dir), "all"]
        subprocess.run(cmd, check=True)
    if not lib_path.is_file():
        raise MetalError(f"Expected compiled Metal library at {lib_path}")
    return lib_path


@lru_cache(maxsize=1)
def _library() -> CDLL:
    path = ensure_metal_built()
    try:
        lib = CDLL(str(path))
    except OSError as exc:
        raise MetalError(f"Could not load {path}. Build it with make -C {path.parent}.") from exc
    u32, ptr = c_uint32, c_void_p
    lib.hs_last_error.restype = c_char_p
    lib.hs_device_info.argtypes = [ptr, u32]
    lib.hs_philox.argtypes = [ptr, u32, ptr, c_int]
    lib.hs_ray_dist.argtypes = [ptr, u32, ptr, u32, ptr, u32, ptr, c_int]
    lib.hs_spline_eval.argtypes = [POINTER(_HSSpline), ptr, u32, ptr, u32, ptr, c_int]
    lib.hs_walks.argtypes = [POINTER(_HSProblem), POINTER(_HSBatch), ptr, ptr, ptr, ptr, ptr, ptr, c_int]
    lib.hs_stencil_walks.argtypes = [POINTER(_HSProblem), POINTER(_HSBatch), ptr, ptr, ptr, ptr, ptr, ptr, c_int]
    lib.hs_cv_walks.argtypes = [
        POINTER(_HSProblem), POINTER(_HSBatch), ptr, ptr, ptr, ptr, ptr,
        POINTER(_HSSpline), ptr, u32, ptr, c_int,
    ]
    lib.hs_cv_stencil_walks.argtypes = [
        POINTER(_HSProblem), POINTER(_HSBatch), ptr, ptr, ptr, ptr, ptr,
        POINTER(_HSSpline), ptr, u32, ptr, c_int,
    ]
    return lib


def _check(status: int) -> None:
    if status:
        err = _library().hs_last_error()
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
        ids = np.ascontiguousarray(query_ids, dtype=np.uint32).ravel()
        if len(ids) != len(pts):
            raise ValueError(f"query_ids length ({len(ids)}) must match points length ({len(pts)})")
    buf = np.empty(len(pts), dtype=POINT_DTYPE)
    buf["point"] = pts
    buf["id"] = ids
    return buf


def _stencil_buffer(
    stencil_points: np.ndarray,
    stencil_weights: np.ndarray,
    query_ids: np.ndarray | None = None,
) -> tuple[np.ndarray, int]:
    pts = np.ascontiguousarray(stencil_points, dtype=np.float32)
    wts = np.ascontiguousarray(stencil_weights, dtype=np.float32)
    if pts.ndim != 3 or pts.shape[2] != 3 or pts.shape[0] == 0 or not (1 <= pts.shape[1] <= 4):
        raise ValueError(f"Expected stencil_points with shape (N, K, 3) and 1 <= K <= 4, got {pts.shape}")
    if wts.shape != pts.shape[:2]:
        raise ValueError(f"Expected stencil_weights with shape {pts.shape[:2]}, got {wts.shape}")
    if not (np.isfinite(pts).all() and np.isfinite(wts).all()):
        raise ValueError("stencil_points and stencil_weights must be finite")
    n_q, k = int(pts.shape[0]), int(pts.shape[1])
    if query_ids is None:
        ids = np.arange(n_q, dtype=np.uint32)
    else:
        ids = np.ascontiguousarray(query_ids, dtype=np.uint32).ravel()
        if len(ids) != n_q:
            raise ValueError(f"query_ids length ({len(ids)}) must match stencil count ({n_q})")
    sbuf = np.zeros(n_q, dtype=STENCIL_DTYPE)
    sbuf["points"][:, :k, :] = pts
    sbuf["weights"][:, :k] = wts
    sbuf["count"] = k
    sbuf["id"] = ids
    return sbuf, n_q


def _validate_ffi_inputs(
    mesh: TopSurfaceLBVH,
    *,
    macros: np.ndarray | None = None,
    walks: int | None = None,
    spline: BSpline3D | None = None,
) -> np.ndarray | None:
    if (
        mesh.nodes.dtype != NODE_DTYPE
        or not mesh.nodes.flags["C_CONTIGUOUS"]
        or len(mesh.nodes) == 0
        or mesh.triangles.dtype != TRIANGLE_DTYPE
        or not mesh.triangles.flags["C_CONTIGUOUS"]
        or len(mesh.triangles) == 0
    ):
        raise ValueError("TopSurfaceLBVH buffers must be nonempty C-contiguous NODE_DTYPE/TRIANGLE_DTYPE arrays")
    if walks is not None and int(walks) < 1:
        raise ValueError(f"walks must be >= 1, got {walks}")
    if spline is not None:
        expected_len = (int(spline.nz) + 2) * (int(spline.ny) + 2) * (int(spline.nx) + 2)
        if (
            spline.coefficients.dtype != np.float32
            or not spline.coefficients.flags["C_CONTIGUOUS"]
            or len(spline.coefficients) != expected_len
            or not np.isfinite(spline.coefficients).all()
        ):
            raise ValueError(
                f"BSpline3D coefficients must be finite C-contiguous float32 of length {expected_len}, "
                f"got dtype={spline.coefficients.dtype}, len={len(spline.coefficients)}"
            )
    if macros is None:
        return None
    mac = np.ascontiguousarray(macros, dtype=MACRO_DTYPE)
    if mac.ndim != 1:
        raise ValueError(f"Expected 1D MACRO_DTYPE array, got shape {mac.shape}")
    return mac


def metal_device_info() -> str:
    out = create_string_buffer(256)
    _check(_library().hs_device_info(out, len(out)))
    return out.value.decode("utf-8")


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
class TopSurfaceLBVH:
    """LBVH for the sculpted top Robin surface z = H(x,y) with horizontal exterior skirt."""

    nodes: np.ndarray
    triangles: np.ndarray
    interior_tri_count: int     # First interior_tri_count triangles cover [0, lx] x [0, ly]
    scale_l: float              # Reference length L [m] mapping physical -> dimensionless
    h_grid: np.ndarray          # (nx+1, ny+1) physical height [m]

    @classmethod
    def from_height_grid(
        cls,
        h_grid: np.ndarray,
        spec: HeatsinkSpec,
        *,
        skirt_width: float = 0.20,
    ) -> "TopSurfaceLBVH":
        """Triangulate z = H(x,y) in dimensionless coords [0, lx/L] x [0, ly/L] with exterior skirt.

        Every triangle is wound so n = normalize(cross(b-a, c-a)) points strictly DOWNWARD into
        the copper (n.z < 0, matching -n_Omega). The exterior skirt removes all adj=-1 boundary
        edges from within [0, lx/L] x [0, ly/L].
        """
        h = np.asarray(h_grid, dtype=np.float64)
        nx1, ny1 = h.shape
        nx, ny = nx1 - 1, ny1 - 1
        L = max(spec.lx, spec.ly)
        lx_d = spec.lx / L
        ly_d = spec.ly / L
        h_d = h / L

        # Extended grid with 1 constant-height skirt ring outside all 4 walls
        xs_in = np.linspace(0.0, lx_d, nx1, dtype=np.float64)
        ys_in = np.linspace(0.0, ly_d, ny1, dtype=np.float64)
        xs = np.concatenate([[-skirt_width], xs_in, [lx_d + skirt_width]])
        ys = np.concatenate([[-skirt_width], ys_in, [ly_d + skirt_width]])
        h_ext = np.pad(h_d, 1, mode="edge")

        ex1, ey1 = len(xs), len(ys)
        xx, yy = np.meshgrid(xs, ys, indexing="ij")
        verts = np.column_stack([xx.ravel(), yy.ravel(), h_ext.ravel()]).astype(np.float32)

        def vid(i: int, j: int) -> int:
            return i * ey1 + j

        # Put all interior [0, lx] x [0, ly] quads FIRST so interior triangles have indices 0..2*nx*ny-1.
        # Alternating checkerboard diagonal split eliminates diagonal anisotropy bias!
        faces_in: list[tuple[int, int, int]] = []
        faces_skirt: list[tuple[int, int, int]] = []
        for i in range(ex1 - 1):
            for j in range(ey1 - 1):
                v00 = vid(i, j)
                v10 = vid(i + 1, j)
                v01 = vid(i, j + 1)
                v11 = vid(i + 1, j + 1)
                # Downward normal winding (n.z < 0): cross(b-a, c-a).z < 0
                if (i + j) % 2 == 0:
                    t1 = (v00, v11, v10)
                    t2 = (v00, v01, v11)
                else:
                    t1 = (v00, v01, v10)
                    t2 = (v10, v01, v11)
                is_interior = (1 <= i <= nx) and (1 <= j <= ny)
                if is_interior:
                    faces_in.append(t1)
                    faces_in.append(t2)
                else:
                    faces_skirt.append(t1)
                    faces_skirt.append(t2)

        interior_tri_count = len(faces_in)
        f = np.asarray(faces_in + faces_skirt, dtype=np.int64)
        count = len(f)

        positions = verts[f]
        p64 = positions.astype(np.float64)
        ab = p64[:, 1] - p64[:, 0]
        ac = p64[:, 2] - p64[:, 0]
        cr = np.cross(ab, ac)
        norm_len = np.linalg.norm(cr, axis=1)
        if np.any(~(norm_len > 0.0)):
            raise ValueError("Top surface mesh has degenerate triangles")
        normals = (cr / norm_len[:, None]).astype(np.float32)
        if not np.all(normals[:, 2] < 0.0):
            raise ValueError("Top surface triangle normal is not inward-into-copper (n.z < 0)")

        half_edge_to_tri: dict[tuple[int, int], int] = {}
        f_list = f.tolist()
        for tid, (va, vb, vc) in enumerate(f_list):
            half_edge_to_tri[(va, vb)] = tid
            half_edge_to_tri[(vb, vc)] = tid
            half_edge_to_tri[(vc, va)] = tid

        adjacent = np.full((count, 3), -1, dtype=np.int32)
        for tid, (va, vb, vc) in enumerate(f_list):
            for e, (u, w) in enumerate(((va, vb), (vb, vc), (vc, va))):
                adjacent[tid, e] = half_edge_to_tri.get((w, u), -1)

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
        return cls(
            nodes=nodes,
            triangles=triangles,
            interior_tri_count=interior_tri_count,
            scale_l=L,
            h_grid=h.copy(),
        )


def pack_macros(macros: list[PowerMacro], spec: HeatsinkSpec) -> np.ndarray:
    """Pack physical PowerMacros into dimensionless HSMacro buffer (flux_norm = (L/k_Cu) * q'')."""
    L = max(spec.lx, spec.ly)
    buf = np.zeros(len(macros), dtype=MACRO_DTYPE)
    for i, m in enumerate(macros):
        buf[i]["x0"] = m.x0 / L
        buf[i]["x1"] = m.x1 / L
        buf[i]["y0"] = m.y0 / L
        buf[i]["y1"] = m.y1 / L
        buf[i]["flux_norm"] = (L / spec.k_cu) * m.heat_flux
    return buf


@dataclass(frozen=True)
class HeatsinkProblem:
    """Dimensionless configuration for the 3D Moving-Robin V100 copper heatsink Metal solver."""

    lx: float = 1.0
    ly: float = 1.0
    z_hi: float = 0.50
    mu_top: float = 0.30
    eps_box: float = 1e-4
    flat_radius_bot: float = 0.25
    flat_radius_top: float = 0.10
    rr_threshold: float = 1.0
    max_steps: int = 16384

    @classmethod
    def from_spec(
        cls,
        spec: HeatsinkSpec,
        *,
        eps_box: float = 1e-4,
        flat_radius_bot: float = 0.25,
        flat_radius_top: float = 0.10,
        rr_threshold: float = 1.0,
        max_steps: int = 16384,
    ) -> "HeatsinkProblem":
        L = max(spec.lx, spec.ly)
        return cls(
            lx=spec.lx / L,
            ly=spec.ly / L,
            z_hi=(spec.h_max + 0.004) / L,
            mu_top=spec.mu_top * L,
            eps_box=eps_box,
            flat_radius_bot=flat_radius_bot,
            flat_radius_top=flat_radius_top,
            rr_threshold=rr_threshold,
            max_steps=max_steps,
        )

    def _native(self, n_macros: int, bot_res_x: int, bot_res_y: int) -> _HSProblem:
        return _HSProblem(
            lx=float(self.lx),
            ly=float(self.ly),
            z_hi=float(self.z_hi),
            mu_top=float(self.mu_top),
            eps_box=float(self.eps_box),
            flat_radius_bot=float(self.flat_radius_bot),
            flat_radius_top=float(self.flat_radius_top),
            rr_threshold=float(self.rr_threshold),
            n_macros=int(n_macros),
            bot_res_x=int(bot_res_x),
            bot_res_y=int(bot_res_y),
            max_steps=int(self.max_steps),
            pad0=0,
            pad1=0,
            pad2=0,
            pad3=0,
        )


def _prefilter_cubic_notaknot(values: np.ndarray, axis: int) -> np.ndarray:
    """Cardinal cubic B-spline interpolation with not-a-knot end conditions."""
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
        coeff[3:-3] = solve_banded((1, 1), band, rhs, overwrite_b=True, check_finite=False).reshape(
            coeff[3:-3].shape
        )
    for c, v in ((coeff, samples), (coeff[::-1], samples[::-1])):
        c[1] = 6.0 * v[1] - 4.0 * c[2] - c[3]
        c[0] = 6.0 * v[0] - 4.0 * c[1] - c[2]
    return np.moveaxis(coeff, 0, axis)


def _prefilter_cubic_neumann(values: np.ndarray, axis: int) -> np.ndarray:
    """Cardinal cubic B-spline interpolation with exact zero-slope Neumann ends (c_{-1}=c_1, c_n=c_{n-2})."""
    samples = np.moveaxis(values, axis, 0)
    n = samples.shape[0]
    # Interior equations: c[i-1] + 4 c[i] + c[i+1] = 6 f[i] for i = 0..n-1
    # With c[-1] = c[1] => 4 c[0] + 2 c[1] = 6 f[0]
    # With c[n] = c[n-2] => 2 c[n-2] + 4 c[n-1] = 6 f[n-1]
    band = np.zeros((3, n), dtype=np.float64)
    band[0, 1:] = 1.0
    band[0, 1] = 2.0
    band[1, :] = 4.0
    band[2, :-1] = 1.0
    band[2, -2] = 2.0
    rhs = np.asfortranarray((6.0 * samples).reshape(n, -1))
    c_in = solve_banded((1, 1), band, rhs, overwrite_b=True, check_finite=False).reshape(samples.shape)
    coeff = np.empty((n + 2, *samples.shape[1:]), dtype=np.float64)
    coeff[1:-1] = c_in
    coeff[0] = c_in[1]
    coeff[-1] = c_in[-2]
    return np.moveaxis(coeff, 0, axis)


@dataclass(frozen=True)
class BSpline3D:
    """Single-layer C^2 3D cardinal cubic B-spline control variate over [0, lx] x [0, ly] x [0, z_hi]."""

    x_lo: float
    x_hi: float
    y_lo: float
    y_hi: float
    z_lo: float
    z_hi: float
    nx: int
    ny: int
    nz: int
    level: float
    coefficients: np.ndarray  # FP32 array ordered (nz+2, ny+2, nx+2) raveled

    @classmethod
    def from_samples(
        cls,
        u_zyx: np.ndarray,
        *,
        x_bounds: tuple[float, float],
        y_bounds: tuple[float, float],
        z_bounds: tuple[float, float],
        sobolev_alpha_xy: float = 0.0,
        sobolev_alpha_z: float = 0.0,
        neumann_xy: bool = True,
    ) -> "BSpline3D":
        """Build 3D cubic B-spline from inclusive equispaced (nz, ny, nx) array with optional DCT-II Sobolev lift."""
        arr = np.asarray(u_zyx, dtype=np.float64)
        if arr.ndim != 3:
            raise ValueError(f"Expected 3D (nz, ny, nx) array, got {arr.shape}")
        nz, ny, nx = arr.shape
        if sobolev_alpha_xy > 0.0 or sobolev_alpha_z > 0.0:
            arr = dct2_filter_3d(arr, alpha_xy=sobolev_alpha_xy, alpha_z=sobolev_alpha_z)

        level = float(np.mean(arr))
        c = arr - level
        if neumann_xy:
            c = _prefilter_cubic_neumann(c, axis=2)
            c = _prefilter_cubic_neumann(c, axis=1)
        else:
            c = _prefilter_cubic_notaknot(c, axis=2)
            c = _prefilter_cubic_notaknot(c, axis=1)
        c = _prefilter_cubic_notaknot(c, axis=0)
        packed = np.ascontiguousarray(c.ravel(), dtype=np.float32)
        packed.flags.writeable = False
        return cls(
            x_lo=float(x_bounds[0]),
            x_hi=float(x_bounds[1]),
            y_lo=float(y_bounds[0]),
            y_hi=float(y_bounds[1]),
            z_lo=float(z_bounds[0]),
            z_hi=float(z_bounds[1]),
            nx=nx,
            ny=ny,
            nz=nz,
            level=float(np.float32(level)),
            coefficients=packed,
        )

    def _native(self) -> _HSSpline:
        return _HSSpline(
            x_lo=self.x_lo,
            x_hi=self.x_hi,
            y_lo=self.y_lo,
            y_hi=self.y_hi,
            z_lo=self.z_lo,
            z_hi=self.z_hi,
            nx=self.nx,
            ny=self.ny,
            nz=self.nz,
            level=self.level,
            pad0=0,
            pad1=0,
        )


@dataclass(frozen=True)
class WalkTelemetry:
    walks: int
    moments: np.ndarray  # (..., 5)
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
    def bad_weights(self) -> int:
        return int(round(float(self.moments[..., 4].sum())))


@dataclass(frozen=True)
class CVWalkTelemetry:
    walks: int
    moments: np.ndarray  # (..., 8): [sum_y, sum_c, sum_yy, sum_cc, sum_yc, steps, trunc, bad]
    elapsed_s: float

    @property
    def mean_y(self) -> np.ndarray:
        return self.moments[..., 0] / self.walks

    @property
    def mean_c(self) -> np.ndarray:
        return self.moments[..., 1] / self.walks

    @property
    def mean_cv(self) -> np.ndarray:
        """Unbiased DR.Walk estimate E[Y - C] = E[Y] (beta = 1)."""
        return self.mean_y - self.mean_c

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
    def var_cv(self) -> np.ndarray:
        md = self.mean_cv
        sum_dd = self.moments[..., 2] + self.moments[..., 3] - 2.0 * self.moments[..., 4]
        return np.maximum(0.0, sum_dd - self.walks * md * md) / max(1, self.walks - 1)

    @property
    def stderr_y(self) -> np.ndarray:
        return np.sqrt(self.var_y / self.walks)

    @property
    def stderr_c(self) -> np.ndarray:
        return np.sqrt(self.var_c / self.walks)

    @property
    def stderr_cv(self) -> np.ndarray:
        return np.sqrt(self.var_cv / self.walks)

    @property
    def var_reduction(self) -> float:
        vy = float(np.mean(self.var_y))
        vd = float(np.mean(self.var_cv))
        return vy / max(vd, 1e-30)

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


def lbvh_ray_dist(
    mesh: TopSurfaceLBVH,
    origins: np.ndarray,
    directions: np.ndarray,
    limit: float | np.ndarray = np.inf,
    *,
    ignore_tri: int | np.ndarray = -1,
    backend: str = "metal",
) -> np.ndarray:
    _validate_ffi_inputs(mesh)
    orig = _points(origins)
    dirs = _points(directions)
    if len(orig) != len(dirs):
        raise ValueError(f"origins length ({len(orig)}) must match directions length ({len(dirs)})")
    fmax = float(np.finfo(np.float32).max)
    lim = np.broadcast_to(np.asarray(limit, dtype=np.float64), (len(orig),))
    lim32 = np.minimum(lim, fmax).astype(np.float32)
    ign = np.broadcast_to(np.asarray(ignore_tri, dtype=np.int32), (len(orig),))
    qbuf = np.empty(len(orig), dtype=RAY_QUERY_DTYPE)
    qbuf["origin"] = orig
    qbuf["limit"] = lim32
    qbuf["direction"] = dirs
    qbuf["ignore_tri"] = ign
    out = np.empty(len(orig), dtype=np.float32)
    _check(
        _library().hs_ray_dist(
            _ptr(mesh.nodes), len(mesh.nodes),
            _ptr(mesh.triangles), len(mesh.triangles),
            _ptr(qbuf), len(qbuf), _ptr(out), _cpu_flag(backend),
        )
    )
    out[out >= np.float32(fmax)] = np.inf
    return out


def eval_spline3d(spline: BSpline3D, points: np.ndarray, *, backend: str = "metal") -> np.ndarray:
    expected_len = (int(spline.nz) + 2) * (int(spline.ny) + 2) * (int(spline.nx) + 2)
    if (
        spline.coefficients.dtype != np.float32
        or not spline.coefficients.flags["C_CONTIGUOUS"]
        or len(spline.coefficients) != expected_len
    ):
        raise ValueError(f"Invalid BSpline3D coefficients buffer (expected float32 len={expected_len})")
    pts = _points(points)
    sp = spline._native()
    out = np.empty((len(pts), 5), dtype=np.float32)
    _check(
        _library().hs_spline_eval(
            byref(sp), _ptr(spline.coefficients), len(spline.coefficients),
            _ptr(pts), len(pts), _ptr(out), _cpu_flag(backend),
        )
    )
    return out


def _prep_bot_grid(bot_grid: np.ndarray | None) -> tuple[np.ndarray | None, int, int]:
    if bot_grid is None:
        return None, 0, 0
    g = np.ascontiguousarray(bot_grid, dtype=np.float32)
    if g.ndim != 2 or not np.isfinite(g).all():
        raise ValueError(f"Expected finite 2D bot_grid, got shape {g.shape}")
    return g, int(g.shape[0]), int(g.shape[1])


def eval_points(
    problem: HeatsinkProblem,
    mesh: TopSurfaceLBVH,
    points: np.ndarray,
    walks: int,
    *,
    macros: np.ndarray | None = None,
    bot_grid: np.ndarray | None = None,
    query_ids: np.ndarray | None = None,
    seed: int = 0,
    stream: int = 0,
    walk_offset: int = 0,
    backend: str = "metal",
) -> WalkTelemetry:
    mac = _validate_ffi_inputs(mesh, macros=macros, walks=walks)
    pbuf = _point_buffer(points, query_ids)
    bg, rx, ry = _prep_bot_grid(bot_grid)
    n_mac = 0 if mac is None else len(mac)
    p_nat = problem._native(n_mac, rx, ry)
    seed_i = int(seed) & ((1 << 64) - 1)
    batch = _HSBatch(
        queries=len(pbuf), walks=int(walks), walk_offset=int(walk_offset),
        seed_lo=seed_i & _UINT32_MAX, seed_hi=(seed_i >> 32) & _UINT32_MAX,
        stream=int(stream), nodes=len(mesh.nodes), triangles=len(mesh.triangles),
        tiles=0, tile_walks=0, pad0=0, pad1=0,
    )
    moments = np.empty((len(pbuf), 5), dtype=np.float64)
    t0 = time.perf_counter()
    _check(
        _library().hs_walks(
            byref(p_nat), byref(batch), _ptr(pbuf), _ptr(mesh.nodes), _ptr(mesh.triangles),
            _ptr(mac), _ptr(bg), _ptr(moments), _cpu_flag(backend),
        )
    )
    return WalkTelemetry(walks=int(walks), moments=moments, elapsed_s=time.perf_counter() - t0)


def eval_stencil(
    problem: HeatsinkProblem,
    mesh: TopSurfaceLBVH,
    stencil_points: np.ndarray,
    stencil_weights: np.ndarray,
    walks: int,
    *,
    macros: np.ndarray | None = None,
    bot_grid: np.ndarray | None = None,
    query_ids: np.ndarray | None = None,
    seed: int = 0,
    stream: int = 0,
    walk_offset: int = 0,
    backend: str = "metal",
) -> WalkTelemetry:
    mac = _validate_ffi_inputs(mesh, macros=macros, walks=walks)
    sbuf, n_q = _stencil_buffer(stencil_points, stencil_weights, query_ids)

    bg, rx, ry = _prep_bot_grid(bot_grid)
    n_mac = 0 if mac is None else len(mac)
    p_nat = problem._native(n_mac, rx, ry)
    seed_i = int(seed) & ((1 << 64) - 1)
    batch = _HSBatch(
        queries=n_q, walks=int(walks), walk_offset=int(walk_offset),
        seed_lo=seed_i & _UINT32_MAX, seed_hi=(seed_i >> 32) & _UINT32_MAX,
        stream=int(stream), nodes=len(mesh.nodes), triangles=len(mesh.triangles),
        tiles=0, tile_walks=0, pad0=0, pad1=0,
    )
    moments = np.empty((n_q, 5), dtype=np.float64)
    t0 = time.perf_counter()
    _check(
        _library().hs_stencil_walks(
            byref(p_nat), byref(batch), _ptr(sbuf), _ptr(mesh.nodes), _ptr(mesh.triangles),
            _ptr(mac), _ptr(bg), _ptr(moments), _cpu_flag(backend),
        )
    )
    return WalkTelemetry(walks=int(walks), moments=moments, elapsed_s=time.perf_counter() - t0)


def eval_cv_points(
    problem: HeatsinkProblem,
    mesh: TopSurfaceLBVH,
    points: np.ndarray,
    walks: int,
    *,
    spline: BSpline3D,
    macros: np.ndarray | None = None,
    bot_grid: np.ndarray | None = None,
    query_ids: np.ndarray | None = None,
    seed: int = 0,
    stream: int = 0,
    walk_offset: int = 0,
    backend: str = "metal",
) -> CVWalkTelemetry:
    mac = _validate_ffi_inputs(mesh, macros=macros, walks=walks, spline=spline)
    pbuf = _point_buffer(points, query_ids)
    bg, rx, ry = _prep_bot_grid(bot_grid)
    n_mac = 0 if mac is None else len(mac)
    p_nat = problem._native(n_mac, rx, ry)
    sp_nat = spline._native()
    seed_i = int(seed) & ((1 << 64) - 1)
    batch = _HSBatch(
        queries=len(pbuf), walks=int(walks), walk_offset=int(walk_offset),
        seed_lo=seed_i & _UINT32_MAX, seed_hi=(seed_i >> 32) & _UINT32_MAX,
        stream=int(stream), nodes=len(mesh.nodes), triangles=len(mesh.triangles),
        tiles=0, tile_walks=0, pad0=0, pad1=0,
    )
    moments = np.empty((len(pbuf), 8), dtype=np.float64)
    t0 = time.perf_counter()
    _check(
        _library().hs_cv_walks(
            byref(p_nat), byref(batch), _ptr(pbuf), _ptr(mesh.nodes), _ptr(mesh.triangles),
            _ptr(mac), _ptr(bg), byref(sp_nat), _ptr(spline.coefficients),
            len(spline.coefficients), _ptr(moments), _cpu_flag(backend),
        )
    )
    return CVWalkTelemetry(walks=int(walks), moments=moments, elapsed_s=time.perf_counter() - t0)


def eval_cv_stencil(
    problem: HeatsinkProblem,
    mesh: TopSurfaceLBVH,
    stencil_points: np.ndarray,
    stencil_weights: np.ndarray,
    walks: int,
    *,
    spline: BSpline3D,
    macros: np.ndarray | None = None,
    bot_grid: np.ndarray | None = None,
    query_ids: np.ndarray | None = None,
    seed: int = 0,
    stream: int = 0,
    walk_offset: int = 0,
    backend: str = "metal",
) -> CVWalkTelemetry:
    mac = _validate_ffi_inputs(mesh, macros=macros, walks=walks, spline=spline)
    sbuf, n_q = _stencil_buffer(stencil_points, stencil_weights, query_ids)

    bg, rx, ry = _prep_bot_grid(bot_grid)
    n_mac = 0 if mac is None else len(mac)
    p_nat = problem._native(n_mac, rx, ry)
    sp_nat = spline._native()
    seed_i = int(seed) & ((1 << 64) - 1)
    batch = _HSBatch(
        queries=n_q, walks=int(walks), walk_offset=int(walk_offset),
        seed_lo=seed_i & _UINT32_MAX, seed_hi=(seed_i >> 32) & _UINT32_MAX,
        stream=int(stream), nodes=len(mesh.nodes), triangles=len(mesh.triangles),
        tiles=0, tile_walks=0, pad0=0, pad1=0,
    )
    moments = np.empty((n_q, 8), dtype=np.float64)
    t0 = time.perf_counter()
    _check(
        _library().hs_cv_stencil_walks(
            byref(p_nat), byref(batch), _ptr(sbuf), _ptr(mesh.nodes), _ptr(mesh.triangles),
            _ptr(mac), _ptr(bg), byref(sp_nat), _ptr(spline.coefficients),
            len(spline.coefficients), _ptr(moments), _cpu_flag(backend),
        )
    )
    return CVWalkTelemetry(walks=int(walks), moments=moments, elapsed_s=time.perf_counter() - t0)
