"""Shared coordinate, mesh, and screened-PDE physics conventions for 3D Mode-B p-scaling."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from ..scene import make_icosphere
from . import DATA_DIR, METAL_DIR, PSCALING_DIR
from .metal.backend import LBVH, WalkProblem, lbvh_query

HERE = PSCALING_DIR
G, M = 32, 24
FACES = ("x-", "x+", "y-", "y+", "z-", "z+")


def write_json(path: str | Path, value: object) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    temporary = p.with_suffix(p.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temporary, p)


def sha256(path: str | Path) -> str:
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def config() -> dict[str, object]:
    return json.loads((DATA_DIR / "physics_config.json").read_text(encoding="utf-8"))


def problem() -> WalkProblem:
    settings = config()
    return WalkProblem(k=settings["k"], sigma=settings["sigma"], h=settings["h"], resolution=settings["M"])


def grid_points(size: int = G, dtype=np.float32) -> np.ndarray:
    nodes = np.linspace(-0.5, 0.5, size, dtype=dtype)
    z, y, x = np.meshgrid(nodes, nodes, nodes, indexing="ij")
    return np.stack((x, y, z), axis=-1).reshape(-1, 3)


def face_points(size: int = M, offsets: tuple[float, float] = (0.5, 0.5)) -> np.ndarray:
    i, j = np.meshgrid(
        (np.arange(size) + offsets[0]) / size - 0.5,
        (np.arange(size) + offsets[1]) / size - 0.5,
        indexing="ij",
    )
    points = np.empty((6, size, size, 3), dtype=np.float32)
    for face in range(6):
        axis = face // 2
        a, b = [d for d in range(3) if d != axis]
        points[face, :, :, axis] = face % 2 - 0.5
        points[face, :, :, a], points[face, :, :, b] = i, j
    return points


def icosphere(subdivisions: int = 3, radius: float = 0.22) -> tuple[np.ndarray, np.ndarray]:
    """Build a watertight subdivided icosphere (matching trimesh ordering when available)."""
    try:
        import trimesh
        mesh = trimesh.creation.icosphere(subdivisions=subdivisions, radius=radius)
        return np.array(mesh.vertices, dtype=np.float64), np.array(mesh.faces, dtype=np.int64)
    except ImportError:
        verts, faces = make_icosphere(radius=radius, subdivisions=subdivisions)
        return np.asarray(verts, dtype=np.float64), np.asarray(faces, dtype=np.int64)


_CANONICAL_LEVEL_P: dict[int, int] = {1: 126, 2: 486, 3: 1926, 4: 7686}


def canonical_sphere(subdivisions: int) -> tuple[np.ndarray, np.ndarray]:
    """Sample the same smooth perturbed sphere across benchmark resolutions p in {126, 486, 1926, 7686}.

    For canonical benchmark levels (1..4), loads the locked vertex/face ordering directly from
    ``data/reference_p*.npz`` when present so vertex indices remain bit-identical even when
    optional ``trimesh`` is unavailable.
    """
    p_expected = _CANONICAL_LEVEL_P.get(int(subdivisions))
    if p_expected is not None:
        ref_path = DATA_DIR / f"reference_p{p_expected}.npz"
        if ref_path.is_file():
            with np.load(ref_path) as z:
                return z["vertices"].astype(np.float64).copy(), z["faces"].astype(np.int64).copy()
    vertices, faces = icosphere(subdivisions, radius=1.0)
    x, y, z = vertices.T
    radial = 0.22 * (1 + 0.035 * (x * y + 0.75 * (z * z - 1 / 3)) + 0.025 * x * y * z)
    return vertices * radial[:, None] + [0.009, -0.006, 0.005], faces


def rotation(rng) -> np.ndarray:
    return Rotation.random(random_state=rng).as_matrix()


def oriented_sdf(vertices, faces, points, mesh=None, *, backend: str = "metal") -> np.ndarray:
    """Exact LBVH distance signed by the first crossing of an oriented mesh."""
    if mesh is None:
        mesh = LBVH.build(vertices, faces)
    distance = lbvh_query(mesh, points, backend=backend)["distance"].copy()
    lo, hi = np.min(vertices, axis=0), np.max(vertices, axis=0)
    active = np.all((lo < points) & (points < hi), axis=1)
    if active.any():
        rays = np.broadcast_to([1.0, 0.137239, 0.233017], (int(active.sum()), 3))
        hit = lbvh_query(mesh, points[active], mode="ray", directions=rays, backend=backend)
        inside = (hit["triangle"] >= 0) & (np.einsum("ij,ij->i", hit["normal"], rays) > 0)
        distance[active] *= np.where(inside, -1, 1)
    return distance


__all__ = [
    "DATA_DIR",
    "FACES",
    "G",
    "HERE",
    "M",
    "METAL_DIR",
    "canonical_sphere",
    "config",
    "face_points",
    "grid_points",
    "icosphere",
    "oriented_sdf",
    "problem",
    "rotation",
    "sha256",
    "write_json",
]
