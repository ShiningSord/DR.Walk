"""Canonical 3D Two-Layer Moving-Robin Spot Cow scene parameters and mesh helpers."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path

import numpy as np

from drwalk.mesh_opt import signed_volume

PACKAGE_DIR = Path(__file__).resolve().parent
ASSETS_DIR = PACKAGE_DIR / "assets"
DEFAULT_SPOT_ROBIN_OBJ = ASSETS_DIR / "spot_robin_gt.obj"
DEFAULT_INIT_SPHERE_OBJ = ASSETS_DIR / "init_sphere.obj"


@dataclass(frozen=True)
class RobinCowScene:
    """Two-layer screened Robin BVP around the rescaled Spot Cow mesh."""

    box_lo: tuple[float, float, float] = (-0.425, -0.260, -0.345)
    box_hi: tuple[float, float, float] = (0.425, 0.260, 0.495)

    z_int: float = -0.300
    k1: float = 0.40
    k2: float = 1.0
    sigma_tilde: float = 4.0

    cyl_cx: float = -0.09
    cyl_cy: float = 0.0
    cyl_r: float = 0.238
    cyl_z_lo: float = -0.345
    cyl_z_hi: float = -0.300
    q_cyl: float = 115.0

    h_cow: float = 30.0
    u_cow: float = 2.0

    beta_box: float = 10.0  # Layer-matched h_box_m / k_m
    outer_value: float = 0.0

    hoof_clearance_above_int: float = 0.015
    target_half_extent_x: float = 0.38

    @property
    def box_extent(self) -> tuple[float, float, float]:
        return tuple(hi - lo for lo, hi in zip(self.box_lo, self.box_hi))

    @property
    def sigma1(self) -> float:
        return self.sigma_tilde * self.k1

    @property
    def sigma2(self) -> float:
        return self.sigma_tilde * self.k2

    @property
    def lam(self) -> float:
        return math.sqrt(self.sigma_tilde)

    @property
    def mu_cow(self) -> float:
        return self.h_cow / self.k2

    @property
    def h_box_1(self) -> float:
        return self.beta_box * self.k1

    @property
    def h_box_2(self) -> float:
        return self.beta_box * self.k2

    @property
    def z_hoof_target(self) -> float:
        return self.z_int + self.hoof_clearance_above_int

    @property
    def spot_mesh_path(self) -> Path:
        return DEFAULT_SPOT_ROBIN_OBJ

    @classmethod
    def v3(cls) -> "RobinCowScene":
        """Canonical thin low-k1 ceramic-pedestal two-layer Spot Cow scene (App. D.3)."""
        return cls(
            box_lo=(-0.425, -0.260, -0.345),
            box_hi=(0.425, 0.260, 0.495),
            z_int=-0.300,
            k1=0.40,
            k2=1.0,
            sigma_tilde=4.0,
            cyl_cx=-0.09,
            cyl_cy=0.0,
            cyl_r=0.238,
            cyl_z_lo=-0.345,
            cyl_z_hi=-0.300,
            q_cyl=115.0,
            h_cow=30.0,
            u_cow=2.0,
            beta_box=10.0,
            outer_value=0.0,
        )

    @classmethod
    def canonical(cls) -> "RobinCowScene":
        """Alias for the canonical App. D.3 ceramic-pedestal scene."""
        return cls.v3()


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


def check_watertight_manifold(faces: np.ndarray) -> tuple[bool, int, int]:
    """Verify every directed half-edge occurs once and has an opposite twin."""
    f = np.asarray(faces, dtype=np.int64)
    seen: set[tuple[int, int]] = set()
    dup = 0
    for a, b, c in f:
        for u, w in ((int(a), int(b)), (int(b), int(c)), (int(c), int(a))):
            if (u, w) in seen:
                dup += 1
            seen.add((u, w))
    unpaired = sum(1 for (u, w) in seen if (w, u) not in seen)
    return (dup == 0 and unpaired == 0), dup, unpaired


def verify_mesh_geometry(
    vertices: np.ndarray,
    faces: np.ndarray,
    scene: RobinCowScene | None = None,
) -> dict[str, object]:
    """Check watertightness, outward orientation, FP32 non-degeneracy, and box clearances."""
    v64 = np.asarray(vertices, dtype=np.float64)
    v32 = np.asarray(vertices, dtype=np.float32)
    f = np.asarray(faces, dtype=np.int32)

    watertight, dup_edges, unpaired_edges = check_watertight_manifold(f)
    vol = signed_volume(v64, f)

    p32 = v32[f]
    cross32 = np.cross(p32[:, 1] - p32[:, 0], p32[:, 2] - p32[:, 0])
    area2_32 = np.einsum("ij,ij->i", cross32, cross32)
    degenerate_fp32 = int(np.sum(~(area2_32 > 0.0)))

    vmin = v64.min(axis=0)
    vmax = v64.max(axis=0)
    info: dict[str, object] = {
        "n_vertices": int(len(v64)),
        "n_faces": int(len(f)),
        "watertight": watertight,
        "duplicate_half_edges": dup_edges,
        "unpaired_half_edges": unpaired_edges,
        "signed_volume": vol,
        "outward_oriented": vol > 0.0,
        "degenerate_fp32_triangles": degenerate_fp32,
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
            "z_plus": float(scene.box_hi[2] - vmax[2]),
            "z_above_int": float(vmin[2] - scene.z_int),
        }
        info["clearances"] = clearances
        min_outer_clear = min(
            clearances["x_minus"],
            clearances["x_plus"],
            clearances["y_minus"],
            clearances["y_plus"],
            clearances["z_plus"],
        )
        info["min_outer_clearance"] = min_outer_clear
        info["strictly_above_interface"] = bool(v32[:, 2].min() > np.float32(scene.z_int))
        info["all_checks_pass"] = bool(
            watertight
            and vol > 0.0
            and degenerate_fp32 == 0
            and abs(float(vmin[2]) - scene.z_hoof_target) < 1e-7
            and min_outer_clear >= 0.030
            and v32[:, 2].min() > np.float32(scene.z_int)
        )
    return info


def make_icosphere(
    radius: float,
    subdivisions: int = 3,
    *,
    match_surface_area: bool = True,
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

    for _ in range(subdivisions):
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

    return verts, faces
