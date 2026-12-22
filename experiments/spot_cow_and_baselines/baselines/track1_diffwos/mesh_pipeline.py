"""Watertight sculpting pipeline, geometry guards, remeshing, and 3D metrics for Track 1.

Reuses `drwalk.mesh_opt` (LargeSteps, VectorAdam, Botsch-Kobbelt isotropic remeshing,
anti-pancake and wall-barrier guards) and `drwalk.metal` (LBVH containment and SDF).
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from drwalk.mesh_opt import (
    LargeSteps,
    VectorAdam,
    apply_anti_pancake_guard,
    apply_smooth_wall_barrier,
    build_adjacent_face_pairs,
    chamfer_distance_3d,
    count_dihedral_folds,
    guard_gradient_anti_pancake,
    guard_gradient_wall_barrier,
    mesh_topology_stats,
    remesh_isotropic,
    signed_volume,
    taubin_smooth,
)
from drwalk.metal import LBVH, mesh_contains, mesh_signed_distance

PACKAGE_DIR = Path(__file__).resolve().parent
SPOT_GT_PATH = PACKAGE_DIR / "assets" / "spot_gt.obj"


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


def save_obj(path: str | Path, vertices: np.ndarray, faces: np.ndarray) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for v in vertices:
            fh.write(f"v {v[0]:.10f} {v[1]:.10f} {v[2]:.10f}\n")
        for f in faces:
            fh.write(f"f {int(f[0]) + 1} {int(f[1]) + 1} {int(f[2]) + 1}\n")


def load_spot_gt(path: Path = SPOT_GT_PATH) -> tuple[np.ndarray, np.ndarray]:
    return load_obj(path)


def make_initial_sphere(*, subdivisions: int = 3, radius: float = 0.145) -> tuple[np.ndarray, np.ndarray]:
    """Generate a watertight outward-oriented subdivided icosphere."""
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

        def _mid(i: int, j: int) -> int:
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
            ab, bc, ca = _mid(int(a), int(b)), _mid(int(b), int(c)), _mid(int(c), int(a))
            new_faces.extend([[int(a), ab, ca], [int(b), bc, ab], [int(c), ca, bc], [ab, bc, ca]])
        verts = np.asarray(new_verts, dtype=np.float64)
        faces = np.asarray(new_faces, dtype=np.int32)

    if signed_volume(verts, faces) < 0.0:
        faces = faces[:, [0, 2, 1]].copy()
    return verts * float(radius), faces


def _check_candidate(
    v_cand: np.ndarray,
    faces: np.ndarray,
    n0: np.ndarray,
    *,
    adj_pairs: np.ndarray,
    min_normal_dot: float = 0.05,
    min_dihedral_dot: float = -0.85,
    check_si: bool = True,
    backend: str = "metal",
) -> tuple[bool, np.ndarray]:
    f = np.asarray(faces, dtype=np.int64)
    vf = np.asarray(v_cand, dtype=np.float32)
    cr32 = np.cross(vf[f[:, 1]] - vf[f[:, 0]], vf[f[:, 2]] - vf[f[:, 0]])
    n2_32 = np.sum(cr32 * cr32, axis=1)
    bad = (~np.isfinite(n2_32)) | (n2_32 <= 1e-22)

    cr1 = np.cross(v_cand[f[:, 1]] - v_cand[f[:, 0]], v_cand[f[:, 2]] - v_cand[f[:, 0]])
    l1 = np.linalg.norm(cr1, axis=1)
    bad |= (~np.isfinite(l1)) | (l1 <= 1e-12)
    n1 = cr1 / np.maximum(l1[:, None], 1e-30)
    bad |= np.einsum("ij,ij->i", n0, n1) <= float(min_normal_dot)

    if len(adj_pairs) > 0:
        ddots = np.einsum("ij,ij->i", n1[adj_pairs[:, 0]], n1[adj_pairs[:, 1]])
        folded = ddots < float(min_dihedral_dot)
        if np.any(folded):
            bad[adj_pairs[folded, 0]] = True
            bad[adj_pairs[folded, 1]] = True

    if signed_volume(v_cand, f) <= 0.0:
        return False, np.ones(len(f), dtype=bool)
    if np.any(bad):
        return False, bad

    if check_si:
        m = LBVH.build(v_cand, f)
        c = (v_cand[f[:, 0]] + v_cand[f[:, 1]] + v_cand[f[:, 2]]) / 3.0
        p_out = (c + 1e-4 * n1).astype(np.float32)
        si_mask = mesh_contains(m, p_out, backend=backend)
        if np.any(si_mask):
            return False, si_mask
    return True, bad


def _bounds_lo_hi(safe_half: float | tuple[float, float, float]) -> tuple[np.ndarray, np.ndarray]:
    h = np.asarray(safe_half, dtype=np.float64).reshape(3) if isinstance(safe_half, (tuple, list, np.ndarray)) else np.full(3, float(safe_half), dtype=np.float64)
    return -h, h


def safe_apply_spot_step(
    vertices: np.ndarray,
    faces: np.ndarray,
    delta: np.ndarray,
    *,
    safe_half: float | tuple[float, float, float] = (0.312, 0.183, 0.308),
    adj_pairs: np.ndarray | None = None,
    max_disp: float = 0.010,
    min_normal_dot: float = 0.05,
    min_dihedral_dot: float = -0.85,
    anti_pancake_d_min: float = 0.012,
    wall_cushion: float = 0.012,
    backend: str = "metal",
) -> tuple[np.ndarray, float, np.ndarray]:
    v0 = np.asarray(vertices, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    step_raw = np.asarray(delta, dtype=np.float64)
    n_verts = len(v0)
    all_frozen = np.ones(n_verts, dtype=bool)
    no_frozen = np.zeros(n_verts, dtype=bool)

    if not np.isfinite(step_raw).all():
        return v0.copy(), 0.0, all_frozen

    if anti_pancake_d_min > 0.0:
        step, _ = apply_anti_pancake_guard(v0, f, step_raw, d_min=anti_pancake_d_min)
    else:
        step = step_raw

    norms = np.linalg.norm(step, axis=1)
    peak = float(np.max(norms)) if len(norms) else 0.0
    if peak <= 0.0:
        return v0.copy(), 0.0, no_frozen
    base_scale = min(1.0, float(max_disp) / peak)

    lo, hi = _bounds_lo_hi(safe_half)
    pairs = build_adjacent_face_pairs(f) if adj_pairs is None else adj_pairs
    cr0 = np.cross(v0[f[:, 1]] - v0[f[:, 0]], v0[f[:, 2]] - v0[f[:, 0]])
    n0 = cr0 / np.maximum(np.linalg.norm(cr0, axis=1, keepdims=True), 1e-30)

    def _propose(s_disp: np.ndarray) -> np.ndarray:
        return apply_smooth_wall_barrier(v0, s_disp, lo, hi, cushion=wall_cushion)

    def _try_mask(step_scale: float, init_bad_f: np.ndarray):
        if np.all(init_bad_f):
            return None
        frozen = np.zeros(n_verts, dtype=bool)
        bad_f = init_bad_f
        for _ in range(6):
            frozen[np.unique(f[bad_f].ravel())] = True
            ring_f = np.any(frozen[f], axis=1)
            frozen[np.unique(f[ring_f].ravel())] = True
            if np.all(frozen):
                return None
            wt = np.where(frozen, 0.0, 1.0)
            for _s in range(2):
                wf = (wt[f[:, 0]] + wt[f[:, 1]] + wt[f[:, 2]]) / 3.0
                w_sum = np.zeros(n_verts, dtype=np.float64)
                w_cnt = np.zeros(n_verts, dtype=np.float64)
                for k in range(3):
                    np.add.at(w_sum, f[:, k], wf)
                    np.add.at(w_cnt, f[:, k], 1.0)
                wt = np.where(frozen, 0.0, 0.5 * wt + 0.5 * (w_sum / np.maximum(w_cnt, 1.0)))
            cand = _propose(step_scale * (step * wt[:, None]))
            ok, bad_f = _check_candidate(
                cand, f, n0, adj_pairs=pairs,
                min_normal_dot=min_normal_dot, min_dihedral_dot=min_dihedral_dot, backend=backend,
            )
            if ok:
                return cand, max(step_scale * float(np.mean(wt)), 1e-4), frozen
        return None

    cand0 = _propose(base_scale * step)
    ok0, bad0 = _check_candidate(
        cand0, f, n0, adj_pairs=pairs,
        min_normal_dot=min_normal_dot, min_dihedral_dot=min_dihedral_dot, backend=backend,
    )
    if ok0:
        return cand0, base_scale, no_frozen

    if float(np.mean(bad0)) <= 0.20:
        masked = _try_mask(base_scale, bad0)
        if masked is not None:
            return masked

    half_scale = 0.5 * base_scale
    cand1 = _propose(half_scale * step)
    ok1, bad1 = _check_candidate(
        cand1, f, n0, adj_pairs=pairs,
        min_normal_dot=min_normal_dot, min_dihedral_dot=min_dihedral_dot, backend=backend,
    )
    if ok1:
        return cand1, half_scale, no_frozen

    masked1 = _try_mask(half_scale, bad1)
    if masked1 is not None:
        return masked1

    scale = 0.25 * base_scale
    for _ in range(6):
        cand = _propose(scale * step)
        ok, _ = _check_candidate(
            cand, f, n0, adj_pairs=pairs,
            min_normal_dot=min_normal_dot, min_dihedral_dot=min_dihedral_dot, backend=backend,
        )
        if ok:
            return cand, scale, no_frozen
        scale *= 0.5
    return v0.copy(), 0.0, all_frozen


def safe_remesh_spot(
    vertices: np.ndarray,
    faces: np.ndarray,
    target_edge_len: float,
    *,
    safe_half: float | tuple[float, float, float] = (0.312, 0.183, 0.308),
    n_iters: int = 3,
    relax_weight: float = 0.35,
    min_dihedral_deg: float = 30.0,
    min_dihedral_dot: float = -0.85,
    backend: str = "metal",
) -> tuple[np.ndarray, np.ndarray, bool, str]:
    try:
        v_r, f_r = remesh_isotropic(
            vertices, faces, float(target_edge_len),
            n_iters=int(n_iters), relax_weight=float(relax_weight), min_dihedral_deg=float(min_dihedral_deg),
        )
        lo, hi = _bounds_lo_hi(safe_half)
        v_r = apply_smooth_wall_barrier(v_r, np.zeros_like(v_r), lo, hi, cushion=0.004)
        topo = mesh_topology_stats(v_r, f_r)
        if not (topo["watertight"] and topo["euler"] == 2 and topo["volume"] > 0.0 and topo["n_fp32_degenerate"] == 0):
            return vertices, faces, False, f"invalid_topo:{topo}"
        n_folds = count_dihedral_folds(v_r, f_r, min_dihedral_dot=min_dihedral_dot)
        if n_folds > 0:
            v_p = taubin_smooth(v_r, f_r, n_iters=2, lam=0.30, mu=-0.31)
            v_p = apply_smooth_wall_barrier(v_p, np.zeros_like(v_p), lo, hi, cushion=0.004)
            if count_dihedral_folds(v_p, f_r, min_dihedral_dot=min_dihedral_dot) == 0:
                v_r = v_p
                n_folds = 0
        if n_folds > 0:
            return vertices, faces, False, f"dihedral_folds:{n_folds}"
        m = LBVH.build(v_r, f_r)
        va, vb, vc = v_r[f_r[:, 0]], v_r[f_r[:, 1]], v_r[f_r[:, 2]]
        c = (va + vb + vc) / 3.0
        cr = np.cross(vb - va, vc - va)
        n = cr / np.maximum(np.linalg.norm(cr, axis=1, keepdims=True), 1e-30)
        n_si = int(np.sum(mesh_contains(m, (c + 1e-4 * n).astype(np.float32), backend=backend)))
        if n_si > 0:
            return vertices, faces, False, f"self_intersections:{n_si}"
        return v_r, f_r.astype(np.int32), True, "ok"
    except Exception as exc:
        return vertices, faces, False, str(exc)


class SpotMeshOptimizer:
    """Shared LargeSteps + VectorAdam + Botsch-Kobbelt remeshing optimizer for Track 1."""

    def __init__(
        self,
        vertices: np.ndarray,
        faces: np.ndarray,
        *,
        lam_ls: float = 3.5,
        lr: float = 0.012,
        betas: tuple[float, float] = (0.9, 0.999),
        safe_half: float | tuple[float, float, float] = (0.312, 0.183, 0.308),
        d_min_grad: float = 0.016,
        d_min_step: float = 0.010,
    ) -> None:
        self.vertices = np.array(vertices, dtype=np.float64, copy=True)
        self.faces = np.array(faces, dtype=np.int32, copy=True)
        self.lam_ls = float(lam_ls)
        self.safe_half = safe_half
        self.d_min_grad = float(d_min_grad)
        self.d_min_step = float(d_min_step)
        self._rebuild()
        self.opt = VectorAdam(self.vertices.shape, lr=lr, betas=betas)
        self.adj = build_adjacent_face_pairs(self.faces)

    def _rebuild(self) -> None:
        self.ls = LargeSteps(self.vertices, self.faces, self.lam_ls, laplacian="cotangent")
        self.u = self.ls.to_differential(self.vertices)

    def set_lambda(self, lam: float) -> None:
        if abs(float(lam) - self.lam_ls) > 1e-12:
            self.lam_ls = float(lam)
            self._rebuild()
            self.opt.damp_moments(0.5)

    def step(self, grad_v: np.ndarray, *, lr: float, area_reg: float = 0.0,
             max_disp: float = 0.010, backend: str = "metal") -> float:
        v, f = self.vertices, self.faces
        g = np.asarray(grad_v, dtype=np.float64).copy()
        if area_reg > 0.0:
            g = g + float(area_reg) * (self.ls.laplacian @ v)
        if self.d_min_grad > 0.0:
            g, _ = guard_gradient_anti_pancake(v, f, g, d_min=self.d_min_grad)
        lo, hi = _bounds_lo_hi(self.safe_half)
        g = guard_gradient_wall_barrier(v, g, lo, hi, cushion=0.012)

        g_u = self.ls.gradient_to_differential(g)
        u_cand = self.u + self.opt.propose_step(g_u, lr=lr)
        v_cand = self.ls.from_differential(u_cand)
        v_new, scale, frozen = safe_apply_spot_step(
            v, f, v_cand - v,
            safe_half=self.safe_half, adj_pairs=self.adj, max_disp=max_disp,
            anti_pancake_d_min=self.d_min_step, backend=backend,
        )
        self.opt.commit_step(g_u, frozen_mask=frozen, scale=scale)
        if scale < 0.999 or not np.allclose(v_new, v_cand, atol=1e-13, rtol=0.0):
            self.u = self.ls.to_differential(v_new)
        else:
            self.u = u_cand
        self.vertices = v_new
        return float(scale)

    def remesh(self, target_edge_len: float, *, n_iters: int = 3, relax_weight: float = 0.35,
               backend: str = "metal") -> dict[str, object]:
        v_old, f_old = self.vertices, self.faces
        v_r, f_r, ok, msg = safe_remesh_spot(
            v_old, f_old, target_edge_len,
            safe_half=self.safe_half, n_iters=n_iters, relax_weight=relax_weight, backend=backend,
        )
        if ok:
            self.opt.transfer_to_remesh(v_old, v_r, damping=0.5)
            self.vertices, self.faces = v_r, f_r
            self._rebuild()
            self.adj = build_adjacent_face_pairs(f_r)
        return {"accepted": bool(ok), "reason": msg, "n_verts": len(self.vertices), "n_faces": len(self.faces)}


def volumetric_iou_128(
    verts_a: np.ndarray,
    faces_a: np.ndarray,
    verts_b: np.ndarray,
    faces_b: np.ndarray,
    *,
    bound_half: float = 0.34,
    res: int = 128,
    chunk_slices: int = 16,
    backend: str = "metal",
) -> float:
    """Exact signed-distance volumetric IoU on [-bound_half, bound_half]^3."""
    ma = LBVH.build(verts_a, faces_a)
    mb = LBVH.build(verts_b, faces_b)
    axis = np.linspace(-bound_half, bound_half, int(res), dtype=np.float32)
    inter = 0
    union = 0
    for z0 in range(0, int(res), int(chunk_slices)):
        z1 = min(int(res), z0 + int(chunk_slices))
        xx, yy, zz = np.meshgrid(axis, axis, axis[z0:z1], indexing="ij")
        pts = np.ascontiguousarray(np.column_stack([xx.ravel(), yy.ravel(), zz.ravel()]), dtype=np.float32)
        in_a = mesh_signed_distance(ma, pts, backend=backend) < 0.0
        in_b = mesh_signed_distance(mb, pts, backend=backend) < 0.0
        inter += int(np.sum(in_a & in_b))
        union += int(np.sum(in_a | in_b))
    return float(inter) / float(union) if union > 0 else 1.0


def geometry_metrics(
    verts: np.ndarray,
    faces: np.ndarray,
    gt_verts: np.ndarray,
    gt_faces: np.ndarray,
    *,
    iou_res: int = 128,
    backend: str = "metal",
) -> dict[str, float | int | bool]:
    iou = volumetric_iou_128(verts, faces, gt_verts, gt_faces, res=iou_res, backend=backend)
    cd = chamfer_distance_3d(verts, faces, gt_verts, gt_faces, n_samples=25_000, seed=12345)
    topo = mesh_topology_stats(verts, faces)
    return {
        "iou_128": float(iou),
        "chamfer_l1_mm": float(cd["chamfer_l1"] * 1e3),
        "chamfer_l2": float(cd["chamfer_l2"]),
        "hausdorff_99_mm": float(cd["hausdorff_99"] * 1e3),
        "n_verts": int(topo["n_verts"]),
        "n_faces": int(topo["n_faces"]),
        "watertight": bool(topo["watertight"]),
        "euler": int(topo["euler"]),
        "volume": float(topo["volume"]),
    }
