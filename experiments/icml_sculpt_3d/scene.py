"""Canonical 3D Four-Physics I-C-M-L scene parameters, box grids, and mesh assets."""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
from pathlib import Path

import numpy as np
from skimage.measure import marching_cubes

from drwalk.mesh_opt import remesh_isotropic, signed_volume, taubin_smooth

EXPERIMENT_DIR = Path(__file__).resolve().parent
ASSETS_DIR = EXPERIMENT_DIR / "assets"
MID_STATE_DIR = ASSETS_DIR / "mid_state"
UREF_PATH = ASSETS_DIR / "u_ref.npz"

LETTER_NAMES: tuple[str, str, str, str] = ("I", "C", "M", "L")
PHYSICS_TYPES: tuple[str, str, str, str] = ("source", "robin", "dirichlet", "neumann")
CANONICAL_PHYSICS_ASSIGNMENT: tuple[tuple[str, str], ...] = (
    ("I", "source"),
    ("C", "robin"),
    ("M", "dirichlet"),
    ("L", "neumann"),
)
LETTER_CENTERS_X: tuple[float, float, float, float] = (-0.54, -0.18, 0.18, 0.54)
LETTER_SLOTS_X: tuple[tuple[float, float], ...] = (
    (-0.72, -0.36),
    (-0.36, 0.00),
    (0.00, 0.36),
    (0.36, 0.72),
)
FACE_NAMES: tuple[str, ...] = ("x-", "x+", "y-", "y+", "z-", "z+")
FACE_SUFFIXES: tuple[str, ...] = ("xm", "xp", "ym", "yp", "zm", "zp")

IOU_HALF_X = 0.160
IOU_HALF_Y = 0.075
IOU_HALF_Z = 0.210


@dataclass(frozen=True)
class FourPhysicsScene:
    """Four-physics screened Poisson PDE inside a tight panoramic observation box B.

    PDE in Omega = B \\ (C_bar U M_bar U L_bar) (permeable volumetric source I subset Omega):
        -Delta u + sigma * u = q_I * 1_I(x)    in Omega (k = 1.0)
         d_{n_Omega} u + beta_box * u = 0      on dB (outer_value = 0)
         d_{n_Omega} u + h_C * (u - u_C) = 0   on dC (Robin)
         u = g_D                               on dM (Dirichlet)
         d_{n_Omega} u = +g_N                  on dL (Pure Neumann)
    """

    box_lo: tuple[float, float, float] = (-0.72, -0.080, -0.230)
    box_hi: tuple[float, float, float] = (0.72, 0.080, 0.230)

    k: float = 1.0
    sigma: float = 36.0
    beta_box: float = 25.0
    outer_value: float = 0.0

    # Four balanced boundary/source physics amplitudes
    q_I: float = 1470.0
    h_C: float = 40.0
    u_C: float = 2.70
    g_D: float = 1.70
    g_N: float = 32.2

    # Per-face observation grid resolutions (ru, rv) in (x-, x+, y-, y+, z-, z+) order -> 5,376 cells
    face_res: tuple[tuple[int, int], ...] = (
        (10, 24),
        (10, 24),
        (72, 24),
        (72, 24),
        (72, 10),
        (72, 10),
    )

    letter_centers_x: tuple[float, float, float, float] = LETTER_CENTERS_X
    init_sphere_radius: float = 0.055
    physics_assignment: tuple[tuple[str, str], ...] = CANONICAL_PHYSICS_ASSIGNMENT

    def __post_init__(self) -> None:
        pa = self.physics_assignment
        if isinstance(pa, dict):
            if set(pa.keys()) != set(LETTER_NAMES):
                raise ValueError(
                    f"physics_assignment keys must be {set(LETTER_NAMES)}, got {set(pa.keys())}"
                )
            norm = tuple((letter, str(pa[letter])) for letter in LETTER_NAMES)
        else:
            pairs = tuple((str(k), str(v)) for k, v in pa)
            keys = [k for k, _ in pairs]
            if len(pairs) != len(LETTER_NAMES) or set(keys) != set(LETTER_NAMES):
                raise ValueError(
                    f"physics_assignment must assign each letter in {LETTER_NAMES} once, got {pairs}"
                )
            pm = dict(pairs)
            norm = tuple((letter, pm[letter]) for letter in LETTER_NAMES)
        vals = [v for _, v in norm]
        if set(vals) != set(PHYSICS_TYPES):
            raise ValueError(
                f"physics_assignment must be an exact bijection to {set(PHYSICS_TYPES)}, got {vals}"
            )
        object.__setattr__(self, "physics_assignment", norm)

    @classmethod
    def canonical(cls) -> "FourPhysicsScene":
        """Return the canonical locked four-physics I-C-M-L benchmark scene."""
        return cls()

    @property
    def physics_map(self) -> dict[str, str]:
        return dict(self.physics_assignment)

    @property
    def physics_to_letter(self) -> dict[str, str]:
        return {phys: letter for letter, phys in self.physics_assignment}

    def letter_for(self, phys: str) -> str:
        if phys not in PHYSICS_TYPES:
            raise ValueError(f"Unknown physics type {phys!r}; expected one of {PHYSICS_TYPES}")
        return self.physics_to_letter[phys]

    def physics_of(self, letter: str) -> str:
        if letter not in LETTER_NAMES:
            raise ValueError(f"Unknown letter {letter!r}; expected one of {LETTER_NAMES}")
        return self.physics_map[letter]

    @property
    def source_slot_x_range(self) -> tuple[float, float]:
        return LETTER_SLOTS_X[LETTER_NAMES.index(self.letter_for("source"))]

    def with_physics_map(
        self,
        physics_map: dict[str, str] | tuple[tuple[str, str], ...],
        **overrides: object,
    ) -> "FourPhysicsScene":
        return replace(self, physics_assignment=physics_map, **overrides)

    @property
    def q_src(self) -> float:
        return self.q_I

    @property
    def h_rob(self) -> float:
        return self.h_C

    @property
    def u_rob(self) -> float:
        return self.u_C

    @property
    def g_neu(self) -> float:
        return self.g_N

    @property
    def g_dir(self) -> float:
        return self.g_D

    @property
    def box_extent(self) -> tuple[float, float, float]:
        return tuple(hi - lo for lo, hi in zip(self.box_lo, self.box_hi))

    @property
    def lam(self) -> float:
        return math.sqrt(self.sigma)

    @property
    def face_ru(self) -> tuple[int, ...]:
        return tuple(int(r[0]) for r in self.face_res)

    @property
    def face_rv(self) -> tuple[int, ...]:
        return tuple(int(r[1]) for r in self.face_res)

    @property
    def face_counts(self) -> tuple[int, ...]:
        return tuple(int(ru) * int(rv) for ru, rv in self.face_res)

    @property
    def face_offsets(self) -> tuple[int, ...]:
        offs = []
        acc = 0
        for c in self.face_counts:
            offs.append(acc)
            acc += c
        return tuple(offs)

    @property
    def total_box_cells(self) -> int:
        return sum(self.face_counts)

    def gt_mesh_path(self, letter: str) -> Path:
        if letter not in LETTER_NAMES:
            raise ValueError(f"Unknown letter {letter!r}; expected one of {LETTER_NAMES}")
        return ASSETS_DIR / f"{letter}_gt.obj"

    def init_mesh_path(self, letter: str) -> Path:
        if letter not in LETTER_NAMES:
            raise ValueError(f"Unknown letter {letter!r}; expected one of {LETTER_NAMES}")
        return ASSETS_DIR / f"{letter}_init.obj"


ICMLScene = FourPhysicsScene


# ---------------------------------------------------------------------------
# Box Observation Grid & Slot Bounds Helpers
# ---------------------------------------------------------------------------


def face_cell_areas_per_face(scene: FourPhysicsScene) -> list[np.ndarray]:
    """Return list of 6 exact per-cell area 2D arrays shaped (ru_f, rv_f)."""
    lx, ly, lz = scene.box_extent
    face_extents = (
        (ly, lz),  # x-
        (ly, lz),  # x+
        (lx, lz),  # y-
        (lx, lz),  # y+
        (lx, ly),  # z-
        (lx, ly),  # z+
    )
    out: list[np.ndarray] = []
    for (ru, rv), (eu, ev) in zip(scene.face_res, face_extents):
        area = (eu / float(ru)) * (ev / float(rv))
        out.append(np.full((int(ru), int(rv)), area, dtype=np.float64))
    return out


def face_cell_areas(scene: FourPhysicsScene) -> np.ndarray:
    """Return flat (total_box_cells,) exact per-cell areas in canonical face order."""
    return np.concatenate([a.ravel() for a in face_cell_areas_per_face(scene)])


def split_box_faces(flat: np.ndarray, scene: FourPhysicsScene) -> list[np.ndarray]:
    """Split a flat (total_box_cells, ...) array into 6 per-face arrays shaped (ru_f, rv_f, ...)."""
    arr = np.asarray(flat)
    if arr.shape[0] != scene.total_box_cells:
        raise ValueError(f"Expected leading dim {scene.total_box_cells}, got {arr.shape}")
    tail = arr.shape[1:]
    out: list[np.ndarray] = []
    for offset, (ru, rv) in zip(scene.face_offsets, scene.face_res):
        n = int(ru) * int(rv)
        out.append(arr[offset : offset + n].reshape((int(ru), int(rv), *tail)))
    return out


def concat_box_faces(
    faces_list: list[np.ndarray] | tuple[np.ndarray, ...],
    scene: FourPhysicsScene,
) -> np.ndarray:
    """Concatenate 6 per-face arrays shaped (ru_f, rv_f, ...) into flat (total_box_cells, ...)."""
    if len(faces_list) != 6:
        raise ValueError(f"Expected 6 face arrays, got {len(faces_list)}")
    chunks: list[np.ndarray] = []
    for f_idx, (arr, (ru, rv)) in enumerate(zip(faces_list, scene.face_res)):
        a = np.asarray(arr)
        if a.shape[:2] != (int(ru), int(rv)):
            raise ValueError(f"Face {f_idx} expected shape ({ru}, {rv}, ...), got {a.shape}")
        chunks.append(a.reshape((int(ru) * int(rv), *a.shape[2:])))
    return np.concatenate(chunks, axis=0)


def letter_safe_bounds(
    scene: FourPhysicsScene,
    letter_idx: int,
    *,
    wall_margin_y: float = 0.016,
    wall_margin_z: float = 0.025,
    slot_half_x: float = 0.155,
) -> tuple[np.ndarray, np.ndarray]:
    """Return strict shape-blind safe (lo, hi) bounds inside the observation box for slot letter_idx."""
    xc = float(scene.letter_centers_x[int(letter_idx)])
    x_lo = max(float(scene.box_lo[0]) + 0.020, xc - float(slot_half_x))
    x_hi = min(float(scene.box_hi[0]) - 0.020, xc + float(slot_half_x))
    y_lo = float(scene.box_lo[1]) + float(wall_margin_y)
    y_hi = float(scene.box_hi[1]) - float(wall_margin_y)
    z_lo = float(scene.box_lo[2]) + float(wall_margin_z)
    z_hi = float(scene.box_hi[2]) - float(wall_margin_z)
    lo = np.array([x_lo, y_lo, z_lo], dtype=np.float64)
    hi = np.array([x_hi, y_hi, z_hi], dtype=np.float64)
    if np.any(lo >= hi):
        raise ValueError(f"Degenerate safe bounds: lo={lo}, hi={hi}")
    return lo, hi


def letter_iou_bounds(
    scene: FourPhysicsScene,
    letter_idx: int,
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """Return fixed 128^3 volumetric IoU evaluation bounds for slot letter_idx."""
    xc = float(scene.letter_centers_x[int(letter_idx)])
    return (
        (xc - IOU_HALF_X, -IOU_HALF_Y, -IOU_HALF_Z),
        (xc + IOU_HALF_X, IOU_HALF_Y, IOU_HALF_Z),
    )


# ---------------------------------------------------------------------------
# OBJ I/O & Mesh Geometry Verification
# ---------------------------------------------------------------------------


def load_obj(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Load triangle vertices (float64) and 0-based faces (int32) from an OBJ file."""
    verts: list[list[float]] = []
    faces: list[list[int]] = []
    with open(path, "r", encoding="utf-8") as fh:
        for raw in fh:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if parts[0] == "v" and len(parts) >= 4:
                verts.append([float(parts[1]), float(parts[2]), float(parts[3])])
            elif parts[0] == "f" and len(parts) >= 4:
                idx = [int(tok.split("/")[0]) - 1 for tok in parts[1:]]
                for k in range(1, len(idx) - 1):
                    faces.append([idx[0], idx[k], idx[k + 1]])
    return np.asarray(verts, dtype=np.float64), np.asarray(faces, dtype=np.int32)


def save_obj(path: str | Path, vertices: np.ndarray, faces: np.ndarray, comment: str | None = None) -> None:
    """Write a triangle mesh to an OBJ file with full precision."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        if comment:
            for line in comment.splitlines():
                fh.write(f"# {line}\n")
        for vx, vy, vz in vertices:
            fh.write(f"v {vx:.10f} {vy:.10f} {vz:.10f}\n")
        for a, b, c in faces:
            fh.write(f"f {int(a) + 1} {int(b) + 1} {int(c) + 1}\n")


def verify_mesh_geometry(
    vertices: np.ndarray,
    faces: np.ndarray,
    scene: FourPhysicsScene | None = None,
    *,
    min_clearance: float = 0.023,
) -> dict[str, object]:
    """Check watertightness, Euler characteristic, outward orientation, FP32 non-degeneracy, clearances."""
    v64 = np.asarray(vertices, dtype=np.float64)
    v32 = np.asarray(vertices, dtype=np.float32)
    f = np.asarray(faces, dtype=np.int64)

    e0 = np.stack([f[:, 0], f[:, 1]], axis=1)
    e1 = np.stack([f[:, 1], f[:, 2]], axis=1)
    e2 = np.stack([f[:, 2], f[:, 0]], axis=1)
    directed = np.vstack([e0, e1, e2])
    undir = np.sort(directed, axis=1)
    nv = max(1, len(v64))
    ukeys = undir[:, 0] * nv + undir[:, 1]
    _, first_idx, ucounts = np.unique(ukeys, return_index=True, return_counts=True)
    n_edges = int(len(ucounts))
    n_boundary = int(np.sum(ucounts == 1))
    n_nonmanifold = int(np.sum(ucounts > 2))
    dkeys = directed[:, 0] * nv + directed[:, 1]
    _, dcounts = np.unique(dkeys, return_counts=True)
    oriented_consistent = bool(n_boundary == 0 and n_nonmanifold == 0 and np.all(dcounts == 1))

    euler = int(len(v64) - n_edges + len(f))
    vol = signed_volume(v64, f)

    p32 = v32[f]
    cross32 = np.cross(p32[:, 1] - p32[:, 0], p32[:, 2] - p32[:, 0])
    area2_32 = np.einsum("ij,ij->i", cross32, cross32)
    n_degen = int(np.sum(~np.isfinite(area2_32) | (area2_32 <= 1e-22)))

    ue = undir[first_idx]
    elen = np.linalg.norm(v64[ue[:, 1]] - v64[ue[:, 0]], axis=1)

    vmin = v64.min(axis=0)
    vmax = v64.max(axis=0)
    watertight = bool(oriented_consistent and n_degen == 0)
    info: dict[str, object] = {
        "n_vertices": int(len(v64)),
        "n_edges": n_edges,
        "n_faces": int(len(f)),
        "watertight": watertight,
        "euler": euler,
        "genus": int((2 - euler) // 2) if euler % 2 == 0 else -1,
        "signed_volume": vol,
        "outward_oriented": bool(vol > 0.0),
        "n_fp32_degenerate": n_degen,
        "edge_min": float(elen.min()),
        "edge_mean": float(elen.mean()),
        "edge_max": float(elen.max()),
        "min_xyz": tuple(float(x) for x in vmin),
        "max_xyz": tuple(float(x) for x in vmax),
        "extent_xyz": tuple(float(x) for x in (vmax - vmin)),
    }
    if scene is not None:
        clearances = {
            "x_minus": float(vmin[0] - scene.box_lo[0]),
            "x_plus": float(scene.box_hi[0] - vmax[0]),
            "y_minus": float(vmin[1] - scene.box_lo[1]),
            "y_plus": float(scene.box_hi[1] - vmax[1]),
            "z_minus": float(vmin[2] - scene.box_lo[2]),
            "z_plus": float(scene.box_hi[2] - vmax[2]),
        }
        min_box_clear = min(clearances.values())
        info["clearances"] = clearances
        info["min_box_clearance"] = min_box_clear
        info["all_checks_pass"] = bool(
            watertight
            and euler == 2
            and vol > 0.0
            and n_degen == 0
            and min_box_clear >= float(min_clearance)
        )
    return info


# ---------------------------------------------------------------------------
# Smooth 2D/3D SDF Letter Geometry (I, C, M, L) & Initial Icospheres
# ---------------------------------------------------------------------------


def _sd_segment_2d(
    px: np.ndarray,
    pz: np.ndarray,
    ax: float,
    az: float,
    bx: float,
    bz: float,
) -> np.ndarray:
    pax = px - ax
    paz = pz - az
    bax = bx - ax
    baz = bz - az
    denom = bax * bax + baz * baz
    h = np.clip((pax * bax + paz * baz) / denom, 0.0, 1.0)
    return np.hypot(pax - bax * h, paz - baz * h)


def _sd_arc_2d(
    px: np.ndarray,
    pz: np.ndarray,
    cx: float,
    cz: float,
    radius: float,
    a_start_deg: float,
    a_end_deg: float,
) -> np.ndarray:
    """Exact 2D Euclidean distance to circular arc spanning [a_start_deg, a_end_deg] CCW from +x."""
    a0 = math.radians(a_start_deg)
    a1 = math.radians(a_end_deg)
    amid = 0.5 * (a0 + a1)
    tb = 0.5 * (a1 - a0)
    cm, sm = math.cos(amid), math.sin(amid)
    dx = px - cx
    dz = pz - cz
    qx = cm * dx + sm * dz
    qz = np.abs(-sm * dx + cm * dz)
    scx, scz = math.cos(tb), math.sin(tb)
    inside_sector = (qz * scx) < (qx * scz)
    d_arc = np.abs(np.hypot(qx, qz) - radius)
    d_end = np.hypot(qx - radius * scx, qz - radius * scz)
    return np.where(inside_sector, d_arc, d_end)


def _smin_poly(a: np.ndarray, b: np.ndarray, k: float) -> np.ndarray:
    if k <= 0.0:
        return np.minimum(a, b)
    h = np.maximum(k - np.abs(a - b), 0.0) / k
    return np.minimum(a, b) - 0.25 * h * h * k


def letter_sdf_2d(letter: str, x_rel: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Smooth 2D signed distance d_2D(x_rel, z) for the canonical bold rounded letters I, C, M, L."""
    w = 0.031
    if letter == "I":
        d_stem = _sd_segment_2d(x_rel, z, 0.0, -0.128, 0.0, 0.128)
        d_top = _sd_segment_2d(x_rel, z, -0.090, 0.143, 0.090, 0.143)
        d_bot = _sd_segment_2d(x_rel, z, -0.090, -0.143, 0.090, -0.143)
        d = _smin_poly(d_stem, np.minimum(d_top, d_bot), 0.012)
        return d - w
    if letter == "C":
        cx_arc = 0.012
        z_off = 0.048
        r_arc = 0.095
        d_top = _sd_arc_2d(x_rel, z, cx_arc, z_off, r_arc, 42.0, 180.0)
        d_bot = _sd_arc_2d(x_rel, z, cx_arc, -z_off, r_arc, 180.0, 318.0)
        d_spine = _sd_segment_2d(x_rel, z, cx_arc - r_arc, -z_off, cx_arc - r_arc, z_off)
        return np.minimum(d_spine, np.minimum(d_top, d_bot)) - w
    if letter == "M":
        x_leg = 0.104
        z_top = 0.143
        z_bot = -0.143
        z_apex = -0.024
        d_l = _sd_segment_2d(x_rel, z, -x_leg, z_bot, -x_leg, z_top)
        d_r = _sd_segment_2d(x_rel, z, x_leg, z_bot, x_leg, z_top)
        d_vl = _sd_segment_2d(x_rel, z, -x_leg, z_top, 0.0, z_apex)
        d_vr = _sd_segment_2d(x_rel, z, x_leg, z_top, 0.0, z_apex)
        d_v = _smin_poly(d_vl, d_vr, 0.014)
        d_legs = np.minimum(d_l, d_r)
        return _smin_poly(d_legs, d_v, 0.018) - w
    if letter == "L":
        x_stem = -0.082
        x_foot = 0.090
        d_stem = _sd_segment_2d(x_rel, z, x_stem, -0.143, x_stem, 0.143)
        d_foot = _sd_segment_2d(x_rel, z, x_stem, -0.143, x_foot, -0.143)
        return _smin_poly(d_stem, d_foot, 0.012) - w
    raise ValueError(f"Unknown letter {letter!r}")


def letter_sdf_3d(
    letter: str,
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    *,
    x_center: float = 0.0,
    h_y: float = 0.032,
    r_bevel: float = 0.023,
) -> np.ndarray:
    """Exact 3D beveled extrusion of 2D letter SDF (half-thickness h_y + r_bevel = 0.055)."""
    d2 = letter_sdf_2d(letter, x - x_center, z)
    qx = d2 + r_bevel
    qy = np.abs(y) - h_y
    return (
        np.hypot(np.maximum(qx, 0.0), np.maximum(qy, 0.0))
        + np.minimum(np.maximum(qx, qy), 0.0)
        - r_bevel
    )


def _project_to_sdf(
    vertices: np.ndarray,
    letter: str,
    x_center: float,
    *,
    n_steps: int = 3,
    eps: float = 1e-4,
) -> np.ndarray:
    """Newton-project mesh vertices onto the exact 0-isosurface of letter_sdf_3d."""
    v = np.array(vertices, dtype=np.float64, copy=True)
    for _ in range(int(n_steps)):
        val = letter_sdf_3d(letter, v[:, 0], v[:, 1], v[:, 2], x_center=x_center)
        gx = (
            letter_sdf_3d(letter, v[:, 0] + eps, v[:, 1], v[:, 2], x_center=x_center)
            - letter_sdf_3d(letter, v[:, 0] - eps, v[:, 1], v[:, 2], x_center=x_center)
        ) / (2.0 * eps)
        gy = (
            letter_sdf_3d(letter, v[:, 0], v[:, 1] + eps, v[:, 2], x_center=x_center)
            - letter_sdf_3d(letter, v[:, 0], v[:, 1] - eps, v[:, 2], x_center=x_center)
        ) / (2.0 * eps)
        gz = (
            letter_sdf_3d(letter, v[:, 0], v[:, 1], v[:, 2] + eps, x_center=x_center)
            - letter_sdf_3d(letter, v[:, 0], v[:, 1], v[:, 2] - eps, x_center=x_center)
        ) / (2.0 * eps)
        g2 = np.maximum(gx * gx + gy * gy + gz * gz, 1e-12)
        step = np.clip(val / g2, -0.005, 0.005)
        v[:, 0] -= step * gx
        v[:, 1] -= step * gy
        v[:, 2] -= step * gz
    return v


def build_letter_mesh(
    letter: str,
    x_center: float,
    *,
    voxel_size: float = 0.0030,
    target_edge_len: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract, remesh, project, and smooth a watertight genus-0 3D letter mesh."""
    if target_edge_len is None:
        edge_map = {"I": 0.0130, "C": 0.0128, "M": 0.0130, "L": 0.0118}
        target_edge_len = edge_map[letter]

    pad = 0.030
    half_x = 0.165 + pad
    half_y = 0.065 + pad
    half_z = 0.185 + pad

    nx = int(round((2.0 * half_x) / voxel_size)) + 1
    ny = int(round((2.0 * half_y) / voxel_size)) + 1
    nz = int(round((2.0 * half_z) / voxel_size)) + 1

    xs = np.linspace(x_center - half_x, x_center + half_x, nx, dtype=np.float64)
    ys = np.linspace(-half_y, half_y, ny, dtype=np.float64)
    zs = np.linspace(-half_z, half_z, nz, dtype=np.float64)
    xx, yy, zz = np.meshgrid(xs, ys, zs, indexing="ij")
    vol = letter_sdf_3d(letter, xx, yy, zz, x_center=x_center)

    spacing = (xs[1] - xs[0], ys[1] - ys[0], zs[1] - zs[0])
    verts, faces, _, _ = marching_cubes(vol, level=0.0, spacing=spacing)
    verts = verts.astype(np.float64)
    verts[:, 0] += xs[0]
    verts[:, 1] += ys[0]
    verts[:, 2] += zs[0]
    faces = faces.astype(np.int32)

    if signed_volume(verts, faces) < 0.0:
        faces = faces[:, [0, 2, 1]].copy()

    verts, faces = remesh_isotropic(verts, faces, target_edge_len * 0.72, n_iters=3)
    verts = _project_to_sdf(verts, letter, x_center, n_steps=3)
    verts, faces = remesh_isotropic(verts, faces, target_edge_len, n_iters=6)
    verts = _project_to_sdf(verts, letter, x_center, n_steps=3)
    verts = taubin_smooth(verts, faces, n_iters=3, lam=0.30, mu=-0.315)
    verts = _project_to_sdf(verts, letter, x_center, n_steps=2)

    if signed_volume(verts, faces) < 0.0:
        faces = faces[:, [0, 2, 1]].copy()
    return verts, faces.astype(np.int32)


def make_icosphere(
    radius: float,
    subdivisions: int = 3,
    *,
    center: tuple[float, float, float] = (0.0, 0.0, 0.0),
    match_surface_area: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate a watertight, outward-oriented subdivided icosahedron."""
    phi = (1.0 + math.sqrt(5.0)) / 2.0
    verts = np.array(
        [
            [-1, phi, 0], [1, phi, 0], [-1, -phi, 0], [1, -phi, 0],
            [0, -1, phi], [0, 1, phi], [0, -1, -phi], [0, 1, -phi],
            [phi, 0, -1], [phi, 0, 1], [-phi, 0, -1], [-phi, 0, 1],
        ],
        dtype=np.float64,
    )
    verts /= np.linalg.norm(verts, axis=1, keepdims=True)
    faces = np.array(
        [
            [0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11],
            [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8],
            [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9],
            [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1],
        ],
        dtype=np.int32,
    )

    for _ in range(int(subdivisions)):
        edge_mid: dict[tuple[int, int], int] = {}
        new_verts = verts.tolist()
        new_faces: list[list[int]] = []

        def midpoint(i: int, j: int) -> int:
            key = (i, j) if i < j else (j, i)
            if key in edge_mid:
                return edge_mid[key]
            m = 0.5 * (verts[i] + verts[j])
            m /= np.linalg.norm(m)
            idx = len(new_verts)
            new_verts.append(m.tolist())
            edge_mid[key] = idx
            return idx

        for a, b, c in faces:
            ab = midpoint(int(a), int(b))
            bc = midpoint(int(b), int(c))
            ca = midpoint(int(c), int(a))
            new_faces.extend(
                [
                    [int(a), ab, ca],
                    [int(b), bc, ab],
                    [int(c), ca, bc],
                    [ab, bc, ca],
                ]
            )
        verts = np.asarray(new_verts, dtype=np.float64)
        faces = np.asarray(new_faces, dtype=np.int32)

    if signed_volume(verts, faces) < 0.0:
        faces = faces[:, [0, 2, 1]].copy()

    verts = verts * float(radius)
    if match_surface_area:
        p = verts[faces]
        areas = 0.5 * np.linalg.norm(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), axis=1)
        area_scale = math.sqrt((4.0 * math.pi * radius * radius) / float(areas.sum()))
        verts = verts * area_scale

    verts = verts + np.asarray(center, dtype=np.float64)[None, :]
    return verts, faces


def load_gt_meshes(scene: FourPhysicsScene | None = None) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Load all 4 canonical ground-truth letter meshes as {letter: (vertices, faces)}."""
    sc = FourPhysicsScene() if scene is None else scene
    return {letter: load_obj(sc.gt_mesh_path(letter)) for letter in LETTER_NAMES}


def load_init_meshes(scene: FourPhysicsScene | None = None) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Load all 4 canonical initial sphere meshes as {letter: (vertices, faces)}."""
    sc = FourPhysicsScene() if scene is None else scene
    return {letter: load_obj(sc.init_mesh_path(letter)) for letter in LETTER_NAMES}


def load_mid_state_meshes() -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Load the frozen 50% mid-trajectory meshes used for the Tab. 3 ablation."""
    return {letter: load_obj(MID_STATE_DIR / f"pct050_{letter}.obj") for letter in LETTER_NAMES}


def load_reference_observations(path: str | Path = UREF_PATH) -> dict[str, np.ndarray | float | int]:
    """Load the canonical 5,376-cell reference thermal observation array u_ref and standard errors."""
    with np.load(Path(path), allow_pickle=False) as z:
        u_ref = z["u_ref"].astype(np.float64).ravel()
        u_ref_se = z["u_ref_se"].astype(np.float64).ravel()
        areas = z["areas"].astype(np.float64).ravel()
        walks_cv = int(z["walks_cv"]) if "walks_cv" in z else 0
        noise_floor_mse = float(z["noise_floor_mse"]) if "noise_floor_mse" in z else float(
            np.sum(areas * (u_ref_se ** 2)) / np.sum(areas)
        )
    return {
        "u_ref": u_ref,
        "u_ref_se": u_ref_se,
        "areas": areas,
        "walks_cv": walks_cv,
        "noise_floor_mse": noise_floor_mse,
    }


__all__ = [
    "ASSETS_DIR",
    "CANONICAL_PHYSICS_ASSIGNMENT",
    "EXPERIMENT_DIR",
    "FACE_NAMES",
    "FACE_SUFFIXES",
    "FourPhysicsScene",
    "ICMLScene",
    "LETTER_CENTERS_X",
    "LETTER_NAMES",
    "LETTER_SLOTS_X",
    "MID_STATE_DIR",
    "PHYSICS_TYPES",
    "UREF_PATH",
    "build_letter_mesh",
    "concat_box_faces",
    "face_cell_areas",
    "face_cell_areas_per_face",
    "letter_iou_bounds",
    "letter_safe_bounds",
    "letter_sdf_2d",
    "letter_sdf_3d",
    "load_gt_meshes",
    "load_init_meshes",
    "load_mid_state_meshes",
    "load_obj",
    "load_reference_observations",
    "make_icosphere",
    "save_obj",
    "signed_volume",
    "split_box_faces",
    "verify_mesh_geometry",
]
