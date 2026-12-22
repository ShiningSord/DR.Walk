#!/usr/bin/env python3
"""From-scratch OOD synthetic dataset generation and Sobolev training for frozen neural priors.

Supports both surrogate architectures described in App. C.3 (Tab. 2):
  1. ``fno`` (Convex-OOD 3D FNO):
     - Strictly convex 4-primitive generator (sphere, triaxial ellipsoid, convex superellipsoid,
       convex capsule) with programmatic half-space polyhedral convexity certificate (<= 1e-5).
     - Trains ``Primal3DFNO`` and ``Adjoint3DFNO`` (pure-geometric ``BoxBoundaryEmbedOp``;
       zero analytic Green's operator A_0^{-1}).
  2. ``resunet`` (OOD 3D ResUNet):
     - Smooth non-letter 5-primitive generator (spheres/ellipsoids, superquadrics, SH dimpled blobs,
       capsules/dumbbells, curved arcs).
     - Trains ``Primal3DNet`` and ``Adjoint3DNet`` with Sobolev + outer-box trace losses.

Strictly zero letters, zero alphabet fonts, and zero target observations enter dataset
generation, training, or validation model selection.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path
import time

import numpy as np
from scipy.spatial import ConvexHull
import torch
import torch.nn as nn

from drwalk.mesh_opt import signed_volume
from drwalk.metal import build_scene_lbvhs, mesh_signed_distance

from . import CONFIGS_DIR, EXPERIMENT_DIR
from .models import (
    Adjoint3DFNO,
    Adjoint3DNet,
    BoxBoundaryEmbedOp,
    BoxTraceResampleOp,
    CoarseFVMOperator,
    DEFAULT_GRID_SHAPE,
    EmptyBoxAdjointOperator,
    Primal3DFNO,
    Primal3DNet,
    SDF_NORM_SCALE,
    cells_to_box_faces_np,
    get_grid_geometry,
    normalized_coord_channels,
)
from .models.fno3d import count_parameters
from .scene import (
    FourPhysicsScene,
    LETTER_NAMES,
    LETTER_SLOTS_X,
    make_icosphere,
    verify_mesh_geometry,
)

CLEAR_X_WALL = 0.020
CLEAR_SLOT_HALF_GAP = 0.0095
CLEAR_Y_WALL = 0.0165
CLEAR_Z_WALL = 0.0255
CONVEX_CERT_TOL = 1e-5

_UNIT_ICO_V, _UNIT_ICO_F = make_icosphere(1.0, subdivisions=3)


def _slot_safe_box(scene: FourPhysicsScene, slot_idx: int) -> tuple[np.ndarray, np.ndarray]:
    s_lo, s_hi = LETTER_SLOTS_X[int(slot_idx)]
    x_lo = float(scene.box_lo[0]) + CLEAR_X_WALL if slot_idx == 0 else s_lo + CLEAR_SLOT_HALF_GAP
    x_hi = float(scene.box_hi[0]) - CLEAR_X_WALL if slot_idx == 3 else s_hi - CLEAR_SLOT_HALF_GAP
    y_lo = float(scene.box_lo[1]) + CLEAR_Y_WALL
    y_hi = float(scene.box_hi[1]) - CLEAR_Y_WALL
    z_lo = float(scene.box_lo[2]) + CLEAR_Z_WALL
    z_hi = float(scene.box_hi[2]) - CLEAR_Z_WALL
    return np.array([x_lo, y_lo, z_lo], dtype=np.float64), np.array([x_hi, y_hi, z_hi], dtype=np.float64)


def polyhedral_convexity_violation(verts: np.ndarray, faces: np.ndarray) -> float:
    """Half-space polyhedral convexity violation max_{f, v} (v - v_{f,0}) . n_f (<= 1e-5 for convex)."""
    v = np.asarray(verts, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    if signed_volume(v, f) <= 0.0:
        return float("inf")
    v0, v1, v2 = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    cross = np.cross(v1 - v0, v2 - v0)
    norms = np.linalg.norm(cross, axis=1, keepdims=True)
    if np.any(norms <= 1e-18):
        return float("inf")
    n_f = cross / norms
    dots = n_f @ v.T
    v0_dots = np.sum(n_f * v0, axis=1, keepdims=True)
    return float(np.max(dots - v0_dots))


def _make_uv_topology(n_lon: int, n_rings: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    phis_ring = np.linspace(-0.5 * math.pi, 0.5 * math.pi, n_rings + 2)[1:-1]
    thetas_ring = np.linspace(0.0, 2.0 * math.pi, n_lon, endpoint=False)
    n_verts = 2 + n_rings * n_lon
    phi_v = np.empty(n_verts, dtype=np.float64)
    theta_v = np.empty(n_verts, dtype=np.float64)
    phi_v[0], theta_v[0] = -0.5 * math.pi, 0.0
    phi_v[-1], theta_v[-1] = 0.5 * math.pi, 0.0
    tt, pp = np.meshgrid(thetas_ring, phis_ring, indexing="xy")
    phi_v[1:-1], theta_v[1:-1] = pp.ravel(), tt.ravel()
    faces: list[list[int]] = []
    for j in range(n_lon):
        jn = (j + 1) % n_lon
        faces.append([0, 1 + jn, 1 + j])
    for i in range(n_rings - 1):
        r0, r1 = 1 + i * n_lon, 1 + (i + 1) * n_lon
        for j in range(n_lon):
            jn = (j + 1) % n_lon
            faces.append([r0 + j, r0 + jn, r1 + jn])
            faces.append([r0 + j, r1 + jn, r1 + j])
    north = n_verts - 1
    r_last = 1 + (n_rings - 1) * n_lon
    for j in range(n_lon):
        jn = (j + 1) % n_lon
        faces.append([r_last + j, r_last + jn, north])
    return theta_v, phi_v, np.asarray(faces, dtype=np.int32)


_CAP_N_LON, _CAP_N_CAP, _CAP_N_CYL = 24, 6, 4
_CAP_N_RINGS = _CAP_N_CAP + _CAP_N_CYL + _CAP_N_CAP
_, _, _CAP_FACES = _make_uv_topology(_CAP_N_LON, _CAP_N_RINGS)
_CAP_THETAS = np.linspace(0.0, 2.0 * math.pi, _CAP_N_LON, endpoint=False)
_CAP_COS_T, _CAP_SIN_T = np.cos(_CAP_THETAS), np.sin(_CAP_THETAS)
_UV_THETA, _UV_PHI, _UV_FACES = _make_uv_topology(24, 21)


def _random_so3(rng: np.random.Generator) -> np.ndarray:
    u1, u2, u3 = rng.random(3)
    s1, s2 = math.sqrt(1.0 - u1), math.sqrt(u1)
    t1, t2 = 2.0 * math.pi * u2, 2.0 * math.pi * u3
    qw, qx, qy, qz = s2 * math.cos(t2), s1 * math.sin(t1), s1 * math.cos(t1), s2 * math.sin(t2)
    return np.array(
        [
            [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
            [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
            [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)],
        ],
        dtype=np.float64,
    )


def _slab_rotation(rng: np.random.Generator, max_tilt_rad: float = 0.42) -> np.ndarray:
    ay = rng.uniform(0.0, 2.0 * math.pi)
    ax = rng.uniform(-max_tilt_rad, max_tilt_rad)
    az = rng.uniform(-max_tilt_rad, max_tilt_rad)
    cx, sx = math.cos(ax), math.sin(ax)
    cy, sy = math.cos(ay), math.sin(ay)
    cz, sz = math.cos(az), math.sin(az)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]])
    ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]])
    rz = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]])
    return rz @ rx @ ry


def _choose_rotation(rng: np.random.Generator, size_hint: str) -> np.ndarray:
    if size_hint == "small":
        return _random_so3(rng)
    if size_hint == "medium":
        return _slab_rotation(rng, 0.28) if rng.random() < 0.72 else _random_so3(rng)
    return _slab_rotation(rng, 0.14) if rng.random() < 0.86 else _slab_rotation(rng, 0.36)


def _sample_scale_factor(rng: np.random.Generator, size_hint: str) -> float:
    if size_hint == "small":
        return float(rng.uniform(0.48, 0.74))
    if size_hint == "medium":
        return float(rng.uniform(0.76, 1.06))
    return float(rng.uniform(1.06, 1.45))


def _fit_in_slot(
    verts: np.ndarray,
    faces: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
    rng: np.random.Generator,
    *,
    center_bias: float = 0.0,
    uniform_scale_only: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    v, f = verts.copy(), faces.copy()
    if signed_volume(v, f) < 0.0:
        f = f[:, [0, 2, 1]].copy()
    vmin, vmax = v.min(axis=0), v.max(axis=0)
    v -= 0.5 * (vmin + vmax)
    ext = vmax - vmin
    max_ext = (hi - lo) * 0.96
    if uniform_scale_only:
        s_all = min(1.0, *(float(max_ext[a] / max(ext[a], 1e-12)) for a in range(3)))
        if s_all < 1.0:
            v *= s_all
    else:
        s_xz = min(1.0, float(max_ext[0] / max(ext[0], 1e-12)), float(max_ext[2] / max(ext[2], 1e-12)))
        if s_xz < 1.0:
            v[:, 0] *= s_xz
            v[:, 2] *= s_xz
            v[:, 1] *= max(s_xz, 0.80)
        ext_y = float(v[:, 1].max() - v[:, 1].min())
        if ext_y > max_ext[1]:
            v[:, 1] *= float(max_ext[1] / ext_y)
    vmin, vmax = v.min(axis=0), v.max(axis=0)
    half_ext = 0.5 * (vmax - vmin)
    c_lo, c_hi = lo + half_ext + 2e-4, hi - half_ext - 2e-4
    c_mid = 0.5 * (c_lo + c_hi)
    half_slack = np.maximum(0.0, 0.5 * (c_hi - c_lo))
    offset = rng.uniform(-1.0, 1.0, size=3) * (half_slack * (1.0 - float(center_bias)))
    v = v - 0.5 * (vmin + vmax) + (c_mid + offset)
    if signed_volume(v, f) < 0.0:
        f = f[:, [0, 2, 1]].copy()
    return v, f


# --- Strictly Convex 4-Primitive Generators (for Convex-OOD FNO) ---


def _gen_convex_sphere(rng, lo, hi, size_hint="medium"):
    max_r = 0.478 * float(hi[1] - lo[1])
    if size_hint == "small":
        r = float(rng.uniform(0.040, 0.053))
    elif size_hint == "medium":
        r = float(rng.uniform(0.048, 0.058))
    else:
        r = float(rng.uniform(0.054, max_r))
    v = (_UNIT_ICO_V * r) @ _random_so3(rng).T
    cb = float(rng.uniform(0.45, 0.88)) if rng.random() < 0.35 else 0.0
    v, f = _fit_in_slot(v, _UNIT_ICO_F, lo, hi, rng, center_bias=cb, uniform_scale_only=True)
    return v, f, "sphere"


def _gen_convex_ellipsoid(rng, lo, hi, size_hint="medium"):
    sf = _sample_scale_factor(rng, size_hint)
    if rng.random() < 0.30:
        ax = min(0.162, float(rng.uniform(0.042, 0.155)) * sf)
        ay = min(0.061, float(rng.uniform(0.032, 0.059)) * min(sf, 1.15))
        az = min(0.200, float(rng.uniform(0.055, 0.195)) * sf)
    else:
        ax = min(0.162, float(rng.uniform(0.070, 0.148)) * sf)
        ay = min(0.061, float(rng.uniform(0.038, 0.060)) * min(sf, 1.15))
        az = min(0.200, float(rng.uniform(0.085, 0.185)) * sf)
    v = (_UNIT_ICO_V * np.array([ax, ay, az])[None, :]) @ _choose_rotation(rng, size_hint).T
    v, f = _fit_in_slot(v, _UNIT_ICO_F, lo, hi, rng)
    return v, f, "ellipsoid"


def _gen_convex_superellipsoid(rng, lo, hi, size_hint="medium"):
    u = _UNIT_ICO_V
    eps1, eps2 = 2.0 / float(rng.uniform(2.0, 6.0)), 2.0 / float(rng.uniform(2.0, 6.0))
    phi = np.arcsin(np.clip(u[:, 2], -1.0, 1.0))
    theta = np.arctan2(u[:, 1], u[:, 0])
    spow = lambda a, e: np.sign(a) * np.power(np.abs(a), e)
    cp_e2 = spow(np.cos(phi), eps2)
    sf = _sample_scale_factor(rng, size_hint)
    ax = min(0.158, float(rng.uniform(0.068, 0.145)) * sf)
    ay = min(0.060, float(rng.uniform(0.038, 0.059)) * min(sf, 1.15))
    az = min(0.198, float(rng.uniform(0.082, 0.180)) * sf)
    v_raw = np.column_stack([
        cp_e2 * spow(np.cos(theta), eps1) * ax,
        cp_e2 * spow(np.sin(theta), eps1) * ay,
        spow(np.sin(phi), eps2) * az,
    ])
    hull = ConvexHull(v_raw)
    uniq, inv = np.unique(hull.simplices, return_inverse=True)
    v, f = v_raw[uniq].copy(), inv.reshape(-1, 3).astype(np.int32)
    v0, v1, v2 = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    flip = np.einsum("ij,ij->i", np.cross(v1 - v0, v2 - v0), v0) < 0.0
    if np.any(flip):
        f[flip] = f[flip][:, [0, 2, 1]]
    v = v @ _choose_rotation(rng, size_hint).T
    v, f = _fit_in_slot(v, f, lo, hi, rng)
    return v, f, "convex_superellipsoid"


def _gen_convex_capsule(rng, lo, hi, size_hint="medium"):
    sf = _sample_scale_factor(rng, size_hint)
    r = min(0.068, float(rng.uniform(0.030, 0.056)) * min(sf, 1.20))
    half_len = min(0.165, float(rng.uniform(0.035, 0.135)) * sf)
    ellip_y = float(rng.uniform(0.72, 1.42))
    south_phis = -0.5 * math.pi + (0.5 * math.pi) * (np.arange(1, _CAP_N_CAP + 1) / _CAP_N_CAP)
    cyl_zs = np.linspace(-half_len, half_len, _CAP_N_CYL + 2)[1:-1]
    north_phis = (0.5 * math.pi) * (np.arange(0, _CAP_N_CAP) / _CAP_N_CAP)
    ring_z = np.concatenate([-half_len + r * np.sin(south_phis), cyl_zs, half_len + r * np.sin(north_phis)])
    ring_rho = np.concatenate([r * np.cos(south_phis), np.full(_CAP_N_CYL, r), r * np.cos(north_phis)])
    v = np.empty((2 + _CAP_N_RINGS * _CAP_N_LON, 3), dtype=np.float64)
    v[0], v[-1] = (0.0, 0.0, -half_len - r), (0.0, 0.0, half_len + r)
    v[1:-1, 0] = (ring_rho[:, None] * _CAP_COS_T[None, :]).ravel()
    v[1:-1, 1] = (ring_rho[:, None] * (ellip_y * _CAP_SIN_T[None, :])).ravel()
    v[1:-1, 2] = np.repeat(ring_z, _CAP_N_LON)
    v = v @ _choose_rotation(rng, size_hint).T
    v, f = _fit_in_slot(v, _CAP_FACES, lo, hi, rng)
    return v, f, "convex_capsule"


# --- Smooth Non-Letter 5-Primitive Generators (for OOD ResUNet) ---


def _gen_sh_dimpled_blob(rng, lo, hi, size_hint="medium"):
    u = _UNIT_ICO_V
    x, y, z = u[:, 0], u[:, 1], u[:, 2]
    b2 = np.column_stack([x * y, y * z, z * x, x * x - y * y, 3.0 * z * z - 1.0])
    b3 = np.column_stack([
        x * (x * x - 3.0 * y * y), y * (3.0 * x * x - y * y), x * y * z,
        x * (5.0 * z * z - 1.0), y * (5.0 * z * z - 1.0), z * (x * x - y * y), z * (5.0 * z * z - 3.0),
    ])
    r_mod = 1.0 + b2 @ rng.normal(0.0, 0.13, size=5) + b3 @ rng.normal(0.0, 0.08, size=7)
    for _ in range(int(rng.choice([0, 1, 1, 2]))):
        d = rng.normal(size=3)
        d /= max(float(np.linalg.norm(d)), 1e-12)
        r_mod -= float(rng.uniform(0.22, 0.50)) * np.exp(-np.sum((u - d[None, :]) ** 2, axis=1) / float(rng.uniform(0.24, 0.65)))
    r_mod = np.clip(r_mod, 0.32, 1.55)
    sf = _sample_scale_factor(rng, size_hint)
    axes = np.array([
        min(0.160, rng.uniform(0.085, 0.150) * sf),
        min(0.061, rng.uniform(0.044, 0.060) * min(sf, 1.15)),
        min(0.200, rng.uniform(0.100, 0.185) * sf),
    ])
    v = ((u * r_mod[:, None]) * axes[None, :]) @ _choose_rotation(rng, size_hint).T
    v, f = _fit_in_slot(v, _UNIT_ICO_F, lo, hi, rng)
    return v, f, "sh_dimpled_blob"


def _build_spine_mesh(half_len: float, r0: float, c1: float, c2: float, ellip_y: float, bend: float):
    sin_p, cos_p = np.sin(_UV_PHI), np.cos(_UV_PHI)
    cos_t, sin_t = np.cos(_UV_THETA), np.sin(_UV_THETA)
    s = sin_p
    cap = np.sqrt(np.maximum(0.0, 1.0 - np.power(np.abs(s), 4.0)))
    rad_s = r0 * np.clip(1.0 + c1 * s + c2 * (2.0 * s * s - 1.0), 0.45, 1.55)
    r_cross = rad_s * np.where(cos_p > 1e-12, np.maximum(cap, 0.35 * cos_p), 0.0)
    z_axial = half_len * s + 0.35 * r0 * np.sign(s) * np.power(np.abs(s), 3.0)
    if abs(bend) < 1e-4:
        v = np.column_stack([r_cross * cos_t, (r_cross * ellip_y) * sin_t, z_axial])
    else:
        r_bend = max(2.0 * (half_len + 0.35 * r0) / abs(bend), 1.38 * float(np.max(r_cross)))
        ang = z_axial / r_bend
        radial = r_bend + r_cross * cos_t
        v = np.column_stack([radial * np.cos(ang) - r_bend, (r_cross * ellip_y) * sin_t, radial * np.sin(ang)])
    f = _UV_FACES.copy()
    if signed_volume(v, f) < 0.0:
        f = f[:, [0, 2, 1]].copy()
    return v, f


def _gen_curved_or_dumbbell(rng, lo, hi, size_hint="medium", *, curved: bool):
    sf = _sample_scale_factor(rng, size_hint)
    if curved:
        half_len = min(0.220, float(rng.uniform(0.105, 0.195)) * sf)
        r0 = min(0.072, float(rng.uniform(0.034, 0.060)) * min(sf, 1.22))
        c1, c2 = float(rng.uniform(-0.25, 0.25)), float(rng.uniform(-0.20, 0.25))
        ellip_y, bend, tag = float(rng.uniform(0.95, 1.65)), float(rng.uniform(0.45, 2.75)), "curved_arc"
    else:
        half_len = min(0.195, float(rng.uniform(0.085, 0.175)) * sf)
        r0 = min(0.085, float(rng.uniform(0.036, 0.068)) * min(sf, 1.25))
        mode = int(rng.integers(0, 3))
        c1, c2 = (0.0, 0.0) if mode == 0 else ((float(rng.uniform(-0.38, 0.38)), float(rng.uniform(-0.15, 0.15))) if mode == 1 else (float(rng.uniform(-0.12, 0.12)), float(rng.uniform(0.24, 0.48))))
        ellip_y, bend, tag = float(rng.uniform(0.85, 1.45)), 0.0, "capsule_dumbbell"
    v, f = _build_spine_mesh(half_len, r0, c1, c2, ellip_y, bend)
    v = v @ _choose_rotation(rng, size_hint).T
    v, f = _fit_in_slot(v, f, lo, hi, rng)
    return v, f, tag


def generate_scene_meshes(
    scene: FourPhysicsScene,
    rng: np.random.Generator,
    *,
    strict_convex: bool,
) -> tuple[dict[str, tuple[np.ndarray, np.ndarray]], list[str], float]:
    """Generate 4 verified slot primitives (strictly convex for FNO, non-letter for ResUNet)."""
    if strict_convex:
        fams = (_gen_convex_sphere, _gen_convex_ellipsoid, _gen_convex_superellipsoid, _gen_convex_capsule)
        probs = np.array([0.25, 0.25, 0.25, 0.25])
    else:
        fams = (
            _gen_convex_ellipsoid,
            _gen_convex_superellipsoid,
            _gen_sh_dimpled_blob,
            lambda r, l, h, size_hint="medium": _gen_curved_or_dumbbell(r, l, h, size_hint, curved=False),
            lambda r, l, h, size_hint="medium": _gen_curved_or_dumbbell(r, l, h, size_hint, curved=True),
        )
        probs = np.array([0.22, 0.20, 0.22, 0.18, 0.18])

    r_sc = rng.random()
    scene_tier = "small" if r_sc < 0.14 else ("large" if r_sc < 0.38 else None)

    meshes: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    tags: list[str] = []
    bboxes: list[tuple[float, float]] = []
    max_viol = 0.0

    for slot_idx, key in enumerate(LETTER_NAMES):
        lo, hi = _slot_safe_box(scene, slot_idx)
        tier = scene_tier if scene_tier is not None else str(rng.choice(["small", "medium", "large"], p=[0.22, 0.36, 0.42]))
        for _attempt in range(32):
            fn = fams[int(rng.choice(len(fams), p=probs))]
            v, f, tag = fn(rng, lo, hi, size_hint=tier)
            info = verify_mesh_geometry(v, f, scene, min_clearance=0.0155)
            if not info["all_checks_pass"]:
                continue
            if np.any(v.min(axis=0) < lo - 1e-6) or np.any(v.max(axis=0) > hi + 1e-6):
                continue
            viol = polyhedral_convexity_violation(v, f) if strict_convex else 0.0
            if strict_convex and (not math.isfinite(viol) or viol > CONVEX_CERT_TOL):
                continue
            meshes[key] = (v, f)
            tags.append(tag)
            max_viol = max(max_viol, viol)
            bboxes.append((float(v[:, 0].min()), float(v[:, 0].max())))
            break
        else:
            raise RuntimeError(f"Failed to generate verified primitive in slot {slot_idx}")

    for k in range(3):
        if bboxes[k + 1][0] - bboxes[k][1] < 0.018:
            raise RuntimeError(f"Inter-slot clearance violation between slots {k} and {k+1}")
    return meshes, tags, max_viol


def _box_cell_centers(scene: FourPhysicsScene) -> np.ndarray:
    lo = np.asarray(scene.box_lo, dtype=np.float64)
    hi = np.asarray(scene.box_hi, dtype=np.float64)
    chunks = []
    for f_idx, (ru, rv) in enumerate(scene.face_res):
        axis = f_idx // 2
        t0 = 1 if axis == 0 else 0
        t1 = 1 if axis == 2 else 2
        u = lo[t0] + (hi[t0] - lo[t0]) * ((np.arange(ru) + 0.5) / ru)
        v = lo[t1] + (hi[t1] - lo[t1]) * ((np.arange(rv) + 0.5) / rv)
        uu, vv = np.meshgrid(u, v, indexing="ij")
        pts = np.empty((ru * rv, 3), dtype=np.float64)
        pts[:, axis] = hi[axis] if (f_idx & 1) else lo[axis]
        pts[:, t0] = uu.ravel()
        pts[:, t1] = vv.ravel()
        chunks.append(pts)
    return np.vstack(chunks)


def _sample_adjoint_ehat(scene, box_pts, u_box_current, u_box_pool, rng) -> np.ndarray:
    mode = str(rng.choice(["trig", "gauss_slots", "pde_diff"], p=[0.30, 0.35, 0.35])) if len(u_box_pool) >= 4 else str(rng.choice(["trig", "gauss_slots"]))
    x, y, z = box_pts[:, 0], box_pts[:, 1], box_pts[:, 2]
    lx, ly, lz = float(scene.box_hi[0]), float(scene.box_hi[1]), float(scene.box_hi[2])
    if mode == "trig":
        e = np.full(len(box_pts), float(rng.normal(0.0, 0.35)), dtype=np.float64)
        for _ in range(int(rng.integers(3, 9))):
            kx = float(rng.uniform(0.0, 6.0)) * math.pi / lx
            ky = float(rng.uniform(0.0, 2.0)) * math.pi / ly
            kz = float(rng.uniform(0.0, 4.0)) * math.pi / lz
            decay = 1.0 / (1.0 + 0.15 * (kx * lx / math.pi) ** 2 + 0.15 * (kz * lz / math.pi) ** 2)
            e += (float(rng.normal(0.0, 1.0)) * decay) * np.cos(kx * x + ky * y + kz * z + float(rng.uniform(0.0, 2.0 * math.pi)))
    elif mode == "gauss_slots":
        e = np.zeros(len(box_pts), dtype=np.float64)
        for s_idx in rng.choice(4, size=int(rng.integers(1, 5)), replace=False):
            xc = float(scene.letter_centers_x[int(s_idx)])
            for _ in range(int(rng.integers(1, 4))):
                cx = xc + float(rng.uniform(-0.13, 0.13))
                cy = float(rng.choice([-ly, ly])) if rng.random() < 0.7 else float(rng.uniform(-ly, ly))
                cz = float(rng.uniform(-0.18, 0.18))
                sx, sy, sz = float(rng.uniform(0.035, 0.14)), float(rng.uniform(0.05, 0.18)), float(rng.uniform(0.035, 0.14))
                amp = float(rng.normal(0.0, 1.0))
                if abs(amp) < 0.15:
                    amp = math.copysign(0.5, amp if amp != 0.0 else 1.0)
                e += amp * np.exp(-0.5 * (((x - cx) / sx) ** 2 + ((y - cy) / sy) ** 2 + ((z - cz) / sz) ** 2))
    else:
        e = u_box_current - u_box_pool[int(rng.integers(0, len(u_box_pool)))]
        if rng.random() < 0.30:
            mask = np.zeros(len(box_pts), dtype=np.float64)
            for s_idx in rng.choice(4, size=int(rng.integers(1, 4)), replace=False):
                mask += np.exp(-0.5 * ((x - float(scene.letter_centers_x[int(s_idx)])) / 0.16) ** 2)
            e = e * np.clip(mask, 0.0, 1.0)
    rms = math.sqrt(float(np.mean(e * e)))
    return np.ones_like(e) if rms < 1e-12 else (e / rms)


def generate_dataset(
    scene: FourPhysicsScene,
    data_dir: Path,
    *,
    strict_convex: bool,
    n_train: int,
    n_val: int,
    adj_per_scene: int,
    seed: int,
    rtol: float = 1e-7,
    grid_shape: tuple[int, int, int] = DEFAULT_GRID_SHAPE,
    backend: str = "metal",
) -> None:
    data_dir.mkdir(parents=True, exist_ok=True)
    nx, ny, nz = grid_shape
    n_box = scene.total_box_cells
    box_pts = _box_cell_centers(scene)
    pts_grid = get_grid_geometry(scene, grid_shape)["pts"]

    for split, n_sc, s_seed in (("train", n_train, seed), ("val", n_val, seed + 10_000)):
        rng = np.random.default_rng(s_seed)
        n_adj = n_sc * adj_per_scene
        sdfs = np.empty((n_sc, 4, nx, ny, nz), dtype=np.float32)
        u_arr = np.empty((n_sc, nx, ny, nz), dtype=np.float32)
        u_box_arr = np.empty((n_sc, n_box), dtype=np.float32)
        adj_sidx = np.empty(n_adj, dtype=np.int32)
        adj_ehat = np.empty((n_adj, n_box), dtype=np.float32)
        adj_lam = np.empty((n_adj, nx, ny, nz), dtype=np.float32)

        pool: list[np.ndarray] = []
        cursor = 0
        t0 = time.perf_counter()
        max_v = 0.0

        for idx in range(n_sc):
            meshes, _, viol = generate_scene_meshes(scene, rng, strict_convex=strict_convex)
            max_v = max(max_v, viol)
            _, _, lvs = build_scene_lbvhs(scene, meshes)
            op = CoarseFVMOperator(scene, meshes=lvs, grid_shape=grid_shape, solver="cg", backend=backend)

            phi_src = mesh_signed_distance(lvs[scene.letter_for("source")], pts_grid, backend=backend).reshape(nx, ny, nz)
            sdf_map = {
                scene.letter_for("source"): phi_src,
                scene.letter_for("robin"): op.phi_C.astype(np.float32),
                scene.letter_for("dirichlet"): op.phi_L.astype(np.float32),
                scene.letter_for("neumann"): op.phi_M.astype(np.float32),
            }
            for c_i, key in enumerate(LETTER_NAMES):
                sdfs[idx, c_i] = sdf_map[key]

            _, xp, _, _ = op.solve_primal(rtol=rtol, maxiter=1200)
            u_smooth = op._ghost_smooth_all(xp.reshape(nx, ny, nz), primal=True)
            u_box = cells_to_box_faces_np(u_smooth, scene, grid_shape=grid_shape)
            u_arr[idx] = u_smooth.astype(np.float32)
            u_box_arr[idx] = u_box.astype(np.float32)

            for _ in range(adj_per_scene):
                e_hat = _sample_adjoint_ehat(scene, box_pts, u_box, pool, rng)
                _, xa, _, _ = op.solve_adjoint(e_hat, rtol=rtol, maxiter=1200)
                lam_smooth = op._ghost_smooth_all(xa.reshape(nx, ny, nz), primal=False)
                adj_sidx[cursor] = idx
                adj_ehat[cursor] = e_hat.astype(np.float32)
                adj_lam[cursor] = lam_smooth.astype(np.float32)
                cursor += 1
            pool.append(u_box)

            if (idx + 1) % 50 == 0 or (idx + 1) == n_sc:
                print(
                    f"  [{split}] {idx+1:4d}/{n_sc} scenes ({time.perf_counter()-t0:.1f}s, max_cvx_viol={max_v:.2e})",
                    flush=True,
                )

        np.save(data_dir / f"{split}_sdfs.npy", sdfs)
        np.save(data_dir / f"{split}_u.npy", u_arr)
        np.save(data_dir / f"{split}_u_box.npy", u_box_arr)
        np.save(data_dir / f"{split}_adj_scene_idx.npy", adj_sidx)
        np.save(data_dir / f"{split}_adj_ehat.npy", adj_ehat)
        np.save(data_dir / f"{split}_adj_lam.npy", adj_lam)


# ---------------------------------------------------------------------------
# Sobolev Loss, EMA, and Unified Training Loops
# ---------------------------------------------------------------------------


def _per_sample_rel_l2(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    dims = tuple(range(1, pred.ndim))
    diff = pred - target
    return (torch.sqrt((diff * diff).sum(dim=dims) + eps * eps) / torch.sqrt((target * target).sum(dim=dims) + eps * eps)).mean()


def sobolev_loss_components(pred: torch.Tensor, target: torch.Tensor, dx: float, dy: float, dz: float, eps: float = 1e-8):
    p, t = pred.float(), target.float()
    rel_val = _per_sample_rel_l2(p, t, eps=eps)
    inv_dx, inv_dy, inv_dz = 1.0 / dx, 1.0 / dy, 1.0 / dz
    pdx, tdx = (p[:, 1:, :, :] - p[:, :-1, :, :]) * inv_dx, (t[:, 1:, :, :] - t[:, :-1, :, :]) * inv_dx
    pdy, tdy = (p[:, :, 1:, :] - p[:, :, :-1, :]) * inv_dy, (t[:, :, 1:, :] - t[:, :, :-1, :]) * inv_dy
    pdz, tdz = (p[:, :, :, 1:] - p[:, :, :, :-1]) * inv_dz, (t[:, :, :, 1:] - t[:, :, :, :-1]) * inv_dz
    err_g2 = ((pdx - tdx) ** 2).mean(dim=(1, 2, 3)) + ((pdy - tdy) ** 2).mean(dim=(1, 2, 3)) + ((pdz - tdz) ** 2).mean(dim=(1, 2, 3))
    tgt_g2 = (tdx ** 2).mean(dim=(1, 2, 3)) + (tdy ** 2).mean(dim=(1, 2, 3)) + (tdz ** 2).mean(dim=(1, 2, 3))
    rel_grad = (torch.sqrt(err_g2 + eps * eps) / torch.sqrt(tgt_g2 + eps * eps)).mean()
    idx2, idy2, idz2 = 1.0 / (dx * dx), 1.0 / (dy * dy), 1.0 / (dz * dz)
    plap = (
        (p[:, 2:, 1:-1, 1:-1] - 2.0 * p[:, 1:-1, 1:-1, 1:-1] + p[:, :-2, 1:-1, 1:-1]) * idx2
        + (p[:, 1:-1, 2:, 1:-1] - 2.0 * p[:, 1:-1, 1:-1, 1:-1] + p[:, 1:-1, :-2, 1:-1]) * idy2
        + (p[:, 1:-1, 1:-1, 2:] - 2.0 * p[:, 1:-1, 1:-1, 1:-1] + p[:, 1:-1, 1:-1, :-2]) * idz2
    )
    tlap = (
        (t[:, 2:, 1:-1, 1:-1] - 2.0 * t[:, 1:-1, 1:-1, 1:-1] + t[:, :-2, 1:-1, 1:-1]) * idx2
        + (t[:, 1:-1, 2:, 1:-1] - 2.0 * t[:, 1:-1, 1:-1, 1:-1] + t[:, 1:-1, :-2, 1:-1]) * idy2
        + (t[:, 1:-1, 1:-1, 2:] - 2.0 * t[:, 1:-1, 1:-1, 1:-1] + t[:, 1:-1, 1:-1, :-2]) * idz2
    )
    rel_lap = _per_sample_rel_l2(plap, tlap, eps=eps)
    return rel_val, rel_grad, rel_lap


class ModelEMA:
    def __init__(self, model: nn.Module, decay: float = 0.992) -> None:
        self.decay = float(decay)
        self.updates = 0
        self.ema = copy.deepcopy(model).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.updates += 1
        d = min(self.decay, (1.0 + self.updates) / (10.0 + self.updates))
        for ep, mp in zip(self.ema.parameters(), model.parameters()):
            ep.mul_(d).add_(mp.detach(), alpha=1.0 - d)
        for eb, mb in zip(self.ema.buffers(), model.buffers()):
            eb.copy_(mb)


def _lr_schedule(epoch: int, total_epochs: int, warmup_epochs: int, lr_max: float, lr_min: float = 1e-5) -> float:
    if epoch < warmup_epochs:
        return lr_max * float(epoch + 1) / float(max(1, warmup_epochs))
    prog = float(epoch - warmup_epochs) / float(max(1, total_epochs - warmup_epochs))
    return lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * prog))


def train_primal_model(
    model_kind: str,
    scene: FourPhysicsScene,
    data_dir: Path,
    ckpt_path: Path,
    cfg: dict[str, object],
    *,
    epochs: int,
    device: torch.device,
) -> dict[str, float]:
    tr_cfg = cfg["training"]
    arch = cfg["architecture"]
    bs = int(tr_cfg["batch_size"])
    lr = float(tr_cfg["lr"])
    wd = float(tr_cfg["weight_decay"])
    seed = int(tr_cfg["seed"])
    gw = float(tr_cfg["grad_weight"])
    lw = float(tr_cfg.get("lap_weight", 0.0))
    bw = float(tr_cfg["box_weight"])

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    train_sdfs = np.load(data_dir / "train_sdfs.npy")
    train_u = np.load(data_dir / "train_u.npy")
    val_sdfs = np.load(data_dir / "val_sdfs.npy")
    val_u = np.load(data_dir / "val_u.npy")
    val_u_box = np.load(data_dir / "val_u_box.npy")

    gc = get_grid_geometry(scene, DEFAULT_GRID_SHAPE)
    dx, dy, dz = float(gc["dx"]), float(gc["dy"]), float(gc["dz"])
    coords_t = torch.as_tensor(normalized_coord_channels(scene, DEFAULT_GRID_SHAPE), dtype=torch.float32, device=device)
    box_op = BoxTraceResampleOp(scene, DEFAULT_GRID_SHAPE, dtype=torch.float32).to(device)

    if model_kind == "fno":
        model: nn.Module = Primal3DFNO(
            width=int(arch["width"]),
            modes=tuple(int(m) for m in arch["modes"]),
            n_layers=int(arch["n_layers"]),
            proj_width=int(arch.get("proj_width", 128)),
            spectral_impl=str(arch.get("spectral_impl", "dft_matmul")),
            lift_act=bool(arch.get("lift_act", True)),
        ).to(device)
        model_type = "Primal3DFNO"
        model_config = dict(arch)
        grad_clip = 5.0
    else:
        model = Primal3DNet(
            widths=tuple(int(w) for w in arch["widths"]),
            bottleneck_blocks=int(arch["bottleneck_blocks"]),
            sigma=float(arch.get("sigma", scene.sigma)),
        ).to(device)
        model_type = "Primal3DNet"
        model_config = dict(arch)
        grad_clip = 1.0

    ema = ModelEMA(model, decay=float(tr_cfg["ema_decay"]))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    inv_sdf = 1.0 / SDF_NORM_SCALE
    n_train, n_val = len(train_sdfs), len(val_sdfs)
    print(f"=== Training {model_type} ({count_parameters(model):,} params, epochs={epochs}) ===", flush=True)

    @torch.no_grad()
    def eval_val(net: nn.Module) -> dict[str, float]:
        net.eval()
        rv_s = rg_s = rb_s = tot_s = 0.0
        for s in range(0, n_val, bs):
            e = min(s + bs, n_val)
            b = e - s
            sdf_b = torch.as_tensor(val_sdfs[s:e], dtype=torch.float32, device=device) * inv_sdf
            u_gt = torch.as_tensor(val_u[s:e], dtype=torch.float32, device=device)
            ub_gt = torch.as_tensor(val_u_box[s:e], dtype=torch.float32, device=device)
            x_in = torch.cat([sdf_b, coords_t.unsqueeze(0).expand(b, -1, -1, -1, -1)], dim=1)
            u_pred = net(x_in)
            rv, rg, rl = sobolev_loss_components(u_pred, u_gt, dx, dy, dz)
            rb = _per_sample_rel_l2(box_op(u_pred), ub_gt)
            loss = rv + gw * rg + lw * rl + bw * rb
            rv_s += float(rv.item()) * b
            rg_s += float(rg.item()) * b
            rb_s += float(rb.item()) * b
            tot_s += float(loss.item()) * b
        return {"loss": tot_s / n_val, "rel_u": rv_s / n_val, "rel_grad": rg_s / n_val, "rel_box": rb_s / n_val}

    best_loss = float("inf")
    best_metrics: dict[str, float] = {}
    for ep in range(epochs):
        cur_lr = _lr_schedule(ep, epochs, warmup_epochs=min(4, epochs), lr_max=lr)
        for pg in opt.param_groups:
            pg["lr"] = cur_lr
        model.train()
        perm = rng.permutation(n_train)
        for step_i, s in enumerate(range(0, n_train, bs)):
            idx = perm[s : s + bs]
            b = len(idx)
            sdf_np = train_sdfs[idx].copy()
            u_np = train_u[idx].copy()
            for i in range(b):
                if rng.random() < 0.5:
                    sdf_np[i], u_np[i] = sdf_np[i, :, :, ::-1, :], u_np[i, :, ::-1, :]
                if rng.random() < 0.5:
                    sdf_np[i], u_np[i] = sdf_np[i, :, :, :, ::-1], u_np[i, :, :, ::-1]
            x_in = torch.cat([
                torch.as_tensor(sdf_np, dtype=torch.float32, device=device) * inv_sdf,
                coords_t.unsqueeze(0).expand(b, -1, -1, -1, -1),
            ], dim=1)
            u_gt = torch.as_tensor(u_np, dtype=torch.float32, device=device)
            opt.zero_grad(set_to_none=True)
            u_pred = model(x_in)
            rv, rg, rl = sobolev_loss_components(u_pred, u_gt, dx, dy, dz)
            rb = _per_sample_rel_l2(box_op(u_pred), box_op(u_gt))
            loss = rv + gw * rg + lw * rl + bw * rb
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            opt.step()
            if model_kind != "fno" or (step_i + 1) % 4 == 0 or (s + bs) >= n_train:
                ema.update(model)

        vr = eval_val(model)
        ve = eval_val(ema.ema) if ep >= 4 else vr
        use_ema = ve["loss"] < vr["loss"]
        vbest = ve if use_ema else vr
        if vbest["loss"] < best_loss:
            best_loss = vbest["loss"]
            best_metrics = dict(vbest)
            chosen = ema.ema if use_ema else model
            ckpt_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "model_type": model_type,
                    "model_config": model_config,
                    "state_dict": {k: v.detach().cpu() for k, v in chosen.state_dict().items()},
                    "best_epoch": int(ep + 1),
                    "val_metrics": best_metrics,
                },
                ckpt_path,
            )
        if (ep + 1) % 5 == 0 or ep == 0 or (ep + 1) == epochs:
            print(f"  [{model_type} ep {ep+1:3d}/{epochs}] val_u={vbest['rel_u']*100:.2f}% val_box={vbest['rel_box']*100:.2f}%", flush=True)
    return best_metrics


def train_adjoint_model(
    model_kind: str,
    scene: FourPhysicsScene,
    data_dir: Path,
    ckpt_path: Path,
    cfg: dict[str, object],
    *,
    epochs: int,
    device: torch.device,
) -> dict[str, float]:
    tr_cfg = cfg["training"]
    arch = cfg["architecture"]
    bs = int(tr_cfg["batch_size"])
    lr = float(tr_cfg["lr"])
    wd = float(tr_cfg["weight_decay"])
    seed = int(tr_cfg["seed"]) + 1000
    gw = float(tr_cfg["grad_weight"])
    lw = float(tr_cfg.get("lap_weight", 0.0))

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    train_sdfs = np.load(data_dir / "train_sdfs.npy")
    train_sidx = np.load(data_dir / "train_adj_scene_idx.npy")
    train_ehat = np.load(data_dir / "train_adj_ehat.npy")
    train_lam = np.load(data_dir / "train_adj_lam.npy")
    val_sdfs = np.load(data_dir / "val_sdfs.npy")
    val_sidx = np.load(data_dir / "val_adj_scene_idx.npy")
    val_ehat = np.load(data_dir / "val_adj_ehat.npy")
    val_lam = np.load(data_dir / "val_adj_lam.npy")

    if model_kind == "fno":
        embed_op = BoxBoundaryEmbedOp(scene, DEFAULT_GRID_SHAPE)
        train_ch = embed_op.embed_batch(train_ehat)
        val_ch = embed_op.embed_batch(val_ehat)
        scale_val = float(np.std(train_lam))
        inv_ch = 1.0
        model: nn.Module = Adjoint3DFNO(
            width=int(arch["width"]),
            modes=tuple(int(m) for m in arch["modes"]),
            n_layers=int(arch["n_layers"]),
            proj_width=int(arch.get("proj_width", 128)),
            lam_scale=scale_val,
            spectral_impl=str(arch.get("spectral_impl", "dft_matmul")),
            lift_act=bool(arch.get("lift_act", True)),
        ).to(device)
        model_type = "Adjoint3DFNO"
        model_config = {**arch, "lam_scale": scale_val}
        grad_clip = 5.0
    else:
        empty_op = EmptyBoxAdjointOperator(scene, DEFAULT_GRID_SHAPE)
        train_ch = np.concatenate([empty_op.solve_batch(train_ehat[s : s + 64]) for s in range(0, len(train_ehat), 64)], axis=0).astype(np.float32)
        val_ch = np.concatenate([empty_op.solve_batch(val_ehat[s : s + 64]) for s in range(0, len(val_ehat), 64)], axis=0).astype(np.float32)
        scale_val = float(np.std(train_ch))
        inv_ch = 1.0 / scale_val
        model = Adjoint3DNet(
            widths=tuple(int(w) for w in arch["widths"]),
            bottleneck_blocks=int(arch["bottleneck_blocks"]),
            lam0_scale=scale_val,
            sigma=float(arch.get("sigma", scene.sigma)),
        ).to(device)
        model_type = "Adjoint3DNet"
        model_config = {**arch, "lam0_scale": scale_val}
        grad_clip = 1.0

    gc = get_grid_geometry(scene, DEFAULT_GRID_SHAPE)
    dx, dy, dz = float(gc["dx"]), float(gc["dy"]), float(gc["dz"])
    coords_t = torch.as_tensor(normalized_coord_channels(scene, DEFAULT_GRID_SHAPE), dtype=torch.float32, device=device)
    ema = ModelEMA(model, decay=float(tr_cfg["ema_decay"]))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    inv_sdf = 1.0 / SDF_NORM_SCALE
    n_train, n_val = len(train_lam), len(val_lam)
    can_superpose = len(train_sidx) == 2 * len(train_sdfs) and np.all(train_sidx[0::2] == train_sidx[1::2])
    print(f"=== Training {model_type} ({count_parameters(model):,} params, epochs={epochs}) ===", flush=True)

    @torch.no_grad()
    def eval_val(net: nn.Module) -> dict[str, float]:
        net.eval()
        rv_s = rg_s = tot_s = 0.0
        for s in range(0, n_val, bs):
            e = min(s + bs, n_val)
            b = e - s
            sdf_b = torch.as_tensor(val_sdfs[val_sidx[s:e], 1:4], dtype=torch.float32, device=device) * inv_sdf
            ch_b = torch.as_tensor(val_ch[s:e, None], dtype=torch.float32, device=device) * inv_ch
            lam_gt = torch.as_tensor(val_lam[s:e], dtype=torch.float32, device=device)
            x_in = torch.cat([sdf_b, ch_b, coords_t.unsqueeze(0).expand(b, -1, -1, -1, -1)], dim=1)
            lam_pred = net(x_in)
            rv, rg, rl = sobolev_loss_components(lam_pred, lam_gt, dx, dy, dz)
            loss = rv + gw * rg + lw * rl
            rv_s += float(rv.item()) * b
            rg_s += float(rg.item()) * b
            tot_s += float(loss.item()) * b
        return {"loss": tot_s / n_val, "rel_lam": rv_s / n_val, "rel_grad": rg_s / n_val}

    best_loss = float("inf")
    best_metrics: dict[str, float] = {}
    for ep in range(epochs):
        cur_lr = _lr_schedule(ep, epochs, warmup_epochs=min(3, epochs), lr_max=lr)
        for pg in opt.param_groups:
            pg["lr"] = cur_lr
        model.train()
        perm = rng.permutation(n_train)
        for step_i, s in enumerate(range(0, n_train, bs)):
            idx = perm[s : s + bs]
            b = len(idx)
            sdf_np = train_sdfs[train_sidx[idx], 1:4].copy()
            ch_np = np.empty((b, *DEFAULT_GRID_SHAPE), dtype=np.float32)
            lam_np = np.empty((b, *DEFAULT_GRID_SHAPE), dtype=np.float32)
            for i, a_i in enumerate(idx):
                if can_superpose and rng.random() < 0.55:
                    p0 = int(a_i // 2) * 2
                    p1 = p0 + 1
                    th = float(rng.uniform(0.0, 2.0 * math.pi))
                    ca, sa = math.cos(th), math.sin(th)
                    e_mix = ca * train_ehat[p0] + sa * train_ehat[p1]
                    rms = math.sqrt(float(np.mean(e_mix.astype(np.float64) ** 2)))
                    if rms > 1e-6:
                        ch_i = (ca / rms) * train_ch[p0] + (sa / rms) * train_ch[p1]
                        lam_i = (ca / rms) * train_lam[p0] + (sa / rms) * train_lam[p1]
                    else:
                        ch_i, lam_i = train_ch[a_i].copy(), train_lam[a_i].copy()
                else:
                    sgn = -1.0 if rng.random() < 0.5 else 1.0
                    ch_i, lam_i = sgn * train_ch[a_i], sgn * train_lam[a_i]
                if rng.random() < 0.5:
                    sdf_np[i], ch_i, lam_i = sdf_np[i, :, :, ::-1, :], ch_i[:, ::-1, :], lam_i[:, ::-1, :]
                if rng.random() < 0.5:
                    sdf_np[i], ch_i, lam_i = sdf_np[i, :, :, :, ::-1], ch_i[:, :, ::-1], lam_i[:, :, ::-1]
                ch_np[i], lam_np[i] = ch_i, lam_i

            x_in = torch.cat([
                torch.as_tensor(sdf_np, dtype=torch.float32, device=device) * inv_sdf,
                torch.as_tensor(ch_np[:, None], dtype=torch.float32, device=device) * inv_ch,
                coords_t.unsqueeze(0).expand(b, -1, -1, -1, -1),
            ], dim=1)
            lam_gt = torch.as_tensor(lam_np, dtype=torch.float32, device=device)
            opt.zero_grad(set_to_none=True)
            lam_pred = model(x_in)
            rv, rg, rl = sobolev_loss_components(lam_pred, lam_gt, dx, dy, dz)
            loss = rv + gw * rg + lw * rl
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            opt.step()
            if model_kind != "fno" or (step_i + 1) % 4 == 0 or (s + bs) >= n_train:
                ema.update(model)

        vr = eval_val(model)
        ve = eval_val(ema.ema) if ep >= 4 else vr
        use_ema = ve["loss"] < vr["loss"]
        vbest = ve if use_ema else vr
        if vbest["loss"] < best_loss:
            best_loss = vbest["loss"]
            best_metrics = dict(vbest)
            chosen = ema.ema if use_ema else model
            ckpt_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "model_type": model_type,
                    "model_config": model_config,
                    "state_dict": {k: v.detach().cpu() for k, v in chosen.state_dict().items()},
                    "best_epoch": int(ep + 1),
                    "val_metrics": best_metrics,
                },
                ckpt_path,
            )
        if (ep + 1) % 5 == 0 or ep == 0 or (ep + 1) == epochs:
            print(f"  [{model_type} ep {ep+1:3d}/{epochs}] val_lam={vbest['rel_lam']*100:.2f}% val_g={vbest['rel_grad']*100:.2f}%", flush=True)
    return best_metrics


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", type=str, required=True, choices=("fno", "resunet"))
    ap.add_argument("--stage", type=str, default="all", choices=("all", "generate", "train", "primal", "adjoint"))
    ap.add_argument("--config", type=Path, default=None)
    ap.add_argument("--n-train", type=int, default=None)
    ap.add_argument("--n-val", type=int, default=None)
    ap.add_argument("--epochs-primal", type=int, default=None)
    ap.add_argument("--epochs-adjoint", type=int, default=None)
    ap.add_argument("--data-dir", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, default=EXPERIMENT_DIR / "outputs" / "trained_priors")
    ap.add_argument("--backend", type=str, default="metal", choices=("metal", "cpu"))
    args = ap.parse_args()

    cfg_path = args.config if args.config is not None else (CONFIGS_DIR / f"train_{args.model}.json")
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    ds_cfg = cfg["dataset"]
    tr_cfg = cfg["training"]

    data_dir = args.data_dir if args.data_dir is not None else (args.out_dir / f"data_{args.model}")
    ckpt_out = args.out_dir / "checkpoints"
    scene = FourPhysicsScene()
    torch_dev = torch.device("mps" if (args.backend == "metal" and torch.backends.mps.is_available()) else "cpu")

    if args.stage in ("all", "generate"):
        generate_dataset(
            scene,
            data_dir,
            strict_convex=(args.model == "fno"),
            n_train=int(ds_cfg["n_train"] if args.n_train is None else args.n_train),
            n_val=int(ds_cfg["n_val"] if args.n_val is None else args.n_val),
            adj_per_scene=int(ds_cfg["adj_per_scene"]),
            seed=int(ds_cfg["seed"]),
            rtol=float(ds_cfg["fvm_rtol"]),
            grid_shape=tuple(int(v) for v in ds_cfg["grid_shape"]),
            backend=args.backend,
        )

    if args.stage in ("all", "train", "primal"):
        p_name = "primal_fno.pt" if args.model == "fno" else "primal_resunet.pt"
        train_primal_model(
            args.model,
            scene,
            data_dir,
            ckpt_out / p_name,
            cfg,
            epochs=int(tr_cfg["epochs_primal"] if args.epochs_primal is None else args.epochs_primal),
            device=torch_dev,
        )

    if args.stage in ("all", "train", "adjoint"):
        a_name = "adjoint_fno.pt" if args.model == "fno" else "adjoint_resunet.pt"
        train_adjoint_model(
            args.model,
            scene,
            data_dir,
            ckpt_out / a_name,
            cfg,
            epochs=int(tr_cfg["epochs_adjoint"] if args.epochs_adjoint is None else args.epochs_adjoint),
            device=torch_dev,
        )


if __name__ == "__main__":
    main()
