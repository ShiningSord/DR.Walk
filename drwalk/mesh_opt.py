"""Mesh optimization primitives: LargeSteps Sobolev preconditioning, VectorAdam,
topology-guarded Botsch-Kobbelt remeshing, shape-blind guards, and 3D metrics."""

from __future__ import annotations

from ctypes import CDLL, POINTER, byref, c_double, c_int, c_int32, c_void_p
from functools import lru_cache
import math

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree

from .metal import LBVH, ensure_metal_built, mesh_contains, mesh_signed_distance


@lru_cache(maxsize=1)
def _remesh_lib() -> CDLL:
    path = ensure_metal_built(target="remesh")
    lib = CDLL(str(path))
    lib.mesh_remesh_isotropic.argtypes = [
        POINTER(c_double),
        c_int,
        POINTER(c_int32),
        c_int,
        c_double,
        c_int,
        c_double,
        c_double,
        POINTER(POINTER(c_double)),
        POINTER(c_int),
        POINTER(POINTER(c_int32)),
        POINTER(c_int),
    ]
    lib.mesh_remesh_isotropic.restype = c_int
    lib.mesh_remesh_free.argtypes = [c_void_p]
    lib.mesh_remesh_free.restype = None
    return lib


def signed_volume(vertices: np.ndarray, faces: np.ndarray) -> float:
    """Compute signed volume of a closed triangle mesh (positive = outward normals)."""
    v = np.asarray(vertices, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    v0, v1, v2 = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    return float(np.sum(np.einsum("ij,ij->i", v0, np.cross(v1, v2))) / 6.0)


def taubin_smooth(
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    n_iters: int = 4,
    lam: float = 0.35,
    mu: float = -0.37,
) -> np.ndarray:
    """Gentle volume-preserving Taubin smoothing for discrete surface regularity."""
    v = np.array(vertices, dtype=np.float64, copy=True)
    f = np.asarray(faces, dtype=np.int64)
    n = len(v)
    edges = np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    edges = np.unique(np.sort(edges, axis=1), axis=0)
    i, j = edges[:, 0], edges[:, 1]
    deg = np.bincount(np.concatenate([i, j]), minlength=n).astype(np.float64)
    inv_deg = 1.0 / np.maximum(deg, 1.0)
    for _ in range(int(n_iters)):
        for weight in (lam, mu):
            nbr = np.zeros_like(v)
            np.add.at(nbr, i, v[j])
            np.add.at(nbr, j, v[i])
            avg = nbr * inv_deg[:, None]
            v = v + float(weight) * (avg - v)
    return v


def count_fp32_degenerate_triangles(
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    area2_tol: float = 1e-22,
) -> int:
    """Count triangles whose doubled area squared is non-finite or <= area2_tol in FP32."""
    vf = np.asarray(vertices, dtype=np.float32)
    f = np.asarray(faces, dtype=np.int64)
    va, vb, vc = vf[f[:, 0]], vf[f[:, 1]], vf[f[:, 2]]
    cr = np.cross(vb - va, vc - va)
    n2 = np.sum(cr * cr, axis=1)
    return int(np.sum(~np.isfinite(n2) | (n2 <= area2_tol)))


def min_triangle_angle_deg(vertices: np.ndarray, faces: np.ndarray) -> float:
    """Compute minimum interior triangle corner angle in degrees."""
    p = np.asarray(vertices, dtype=np.float64)[np.asarray(faces, dtype=np.int64)]
    a = np.roll(p, 1, axis=1) - p
    b = np.roll(p, -1, axis=1) - p
    angles = np.arctan2(np.linalg.norm(np.cross(a, b), axis=2), np.sum(a * b, axis=2))
    return float(np.degrees(angles.min()))


def mesh_topology_stats(vertices: np.ndarray, faces: np.ndarray) -> dict[str, float | int | bool]:
    """Return watertightness, Euler characteristic, signed volume, FP32 degenerates, and edge stats."""
    v = np.asarray(vertices, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    e0 = np.stack([f[:, 0], f[:, 1]], axis=1)
    e1 = np.stack([f[:, 1], f[:, 2]], axis=1)
    e2 = np.stack([f[:, 2], f[:, 0]], axis=1)
    directed = np.vstack([e0, e1, e2])
    undir = np.sort(directed, axis=1)
    keys = undir[:, 0].astype(np.int64) * max(1, len(v)) + undir[:, 1].astype(np.int64)
    _, first_idx, counts = np.unique(keys, return_index=True, return_counts=True)
    n_edges = len(counts)
    n_boundary = int(np.sum(counts == 1))
    n_nonmanifold = int(np.sum(counts > 2))

    dkeys = directed[:, 0].astype(np.int64) * max(1, len(v)) + directed[:, 1].astype(np.int64)
    _, dcounts = np.unique(dkeys, return_counts=True)
    oriented_consistent = bool(n_boundary == 0 and n_nonmanifold == 0 and np.all(dcounts == 1))

    ue = undir[first_idx]
    elen = np.linalg.norm(v[ue[:, 1]] - v[ue[:, 0]], axis=1)
    mean_e = float(np.mean(elen))
    std_e = float(np.std(elen))
    vol = signed_volume(v, f)
    n_degen = count_fp32_degenerate_triangles(v, f)
    euler = int(len(v) - n_edges + len(f))
    return {
        "n_verts": int(len(v)),
        "n_edges": int(n_edges),
        "n_faces": int(len(f)),
        "n_boundary_edges": n_boundary,
        "n_nonmanifold_edges": n_nonmanifold,
        "oriented_consistent": oriented_consistent,
        "watertight": bool(oriented_consistent and n_degen == 0),
        "euler": euler,
        "volume": vol,
        "n_fp32_degenerate": n_degen,
        "edge_min": float(np.min(elen)),
        "edge_mean": mean_e,
        "edge_max": float(np.max(elen)),
        "edge_cv": std_e / max(mean_e, 1e-30),
    }


def remesh_isotropic(
    vertices: np.ndarray,
    faces: np.ndarray,
    target_edge_len: float,
    *,
    n_iters: int = 3,
    relax_weight: float = 0.5,
    min_dihedral_deg: float = 20.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Botsch-Kobbelt (2004) topology-preserving isotropic remeshing for closed 2-manifolds."""
    v = np.ascontiguousarray(vertices, dtype=np.float64)
    f = np.ascontiguousarray(faces, dtype=np.int32)
    if v.ndim != 2 or v.shape[1] != 3 or f.ndim != 2 or f.shape[1] != 3:
        raise ValueError("Expected vertices (V, 3) and faces (F, 3)")
    out_v = POINTER(c_double)()
    out_f = POINTER(c_int32)()
    out_nv = c_int(0)
    out_nf = c_int(0)
    lib = _remesh_lib()
    rc = lib.mesh_remesh_isotropic(
        v.ctypes.data_as(POINTER(c_double)),
        len(v),
        f.ctypes.data_as(POINTER(c_int32)),
        len(f),
        float(target_edge_len),
        int(n_iters),
        float(relax_weight),
        float(min_dihedral_deg),
        byref(out_v),
        byref(out_nv),
        byref(out_f),
        byref(out_nf),
    )
    if rc != 0:
        raise RuntimeError(f"mesh_remesh_isotropic failed with status {rc}")
    try:
        verts_new = np.ctypeslib.as_array(out_v, shape=(out_nv.value, 3)).copy()
        faces_new = np.ctypeslib.as_array(out_f, shape=(out_nf.value, 3)).copy()
    finally:
        lib.mesh_remesh_free(out_v)
        lib.mesh_remesh_free(out_f)
    return verts_new, faces_new


def build_cotangent_laplacian(
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    ref_mean_diag: float | None = 2.0 * math.sqrt(3.0),
) -> sparse.csc_matrix:
    """Build strictly symmetric PSD clamped cotangent Laplacian L_cot (zero row sums)."""
    v = np.asarray(vertices, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    n = int(len(v))
    i0, i1, i2 = f[:, 0], f[:, 1], f[:, 2]
    v0, v1, v2 = v[i0], v[i1], v[i2]

    e01, e02 = v1 - v0, v2 - v0
    e12, e10 = v2 - v1, v0 - v1
    e20, e21 = v0 - v2, v1 - v2

    dbl_area = np.maximum(np.linalg.norm(np.cross(e01, e02), axis=1), 1e-30)
    w12 = np.maximum(0.0, 0.5 * np.einsum("ij,ij->i", e01, e02) / dbl_area)
    w20 = np.maximum(0.0, 0.5 * np.einsum("ij,ij->i", e12, e10) / dbl_area)
    w01 = np.maximum(0.0, 0.5 * np.einsum("ij,ij->i", e20, e21) / dbl_area)

    rows = np.concatenate([i1, i2, i2, i0, i0, i1])
    cols = np.concatenate([i2, i1, i0, i2, i1, i0])
    w_off = np.concatenate([w12, w12, w20, w20, w01, w01])

    adj = sparse.coo_matrix((w_off, (rows, cols)), shape=(n, n)).tocsc()
    adj.sum_duplicates()
    adj = 0.5 * (adj + adj.T)
    diag = np.asarray(adj.sum(axis=1)).ravel()
    lap = (sparse.diags(diag, format="csc") - adj).tocsc()

    if ref_mean_diag is not None and n > 0:
        mean_d = float(np.mean(diag))
        if mean_d > 1e-12:
            lap = (lap * (float(ref_mean_diag) / mean_d)).tocsc()
    return lap


class LargeSteps:
    """Sparse SPD Laplacian preconditioner M = I + lambda_ls * L (Nicolet et al., 2021)."""

    def __init__(
        self,
        vertices: np.ndarray,
        faces: np.ndarray,
        lambda_ls: float,
        *,
        laplacian: str = "cotangent",
    ) -> None:
        n = int(len(vertices))
        if lambda_ls < 0.0:
            raise ValueError("lambda_ls must be non-negative")
        if laplacian not in ("cotangent", "uniform"):
            raise ValueError(f"Unsupported laplacian {laplacian!r}; expected 'cotangent' or 'uniform'")
        self.n_verts = n
        self.lambda_ls = float(lambda_ls)
        self.laplacian_type = laplacian

        if laplacian == "cotangent":
            self.laplacian = build_cotangent_laplacian(vertices, faces)
        else:
            f = np.asarray(faces, dtype=np.int64)
            edges = np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
            edges = np.unique(np.sort(edges, axis=1), axis=0)
            i, j = edges[:, 0], edges[:, 1]
            deg = np.bincount(np.concatenate([i, j]), minlength=n).astype(np.float64)
            rows = np.concatenate([np.arange(n), i, j])
            cols = np.concatenate([np.arange(n), j, i])
            data = np.concatenate([deg, -np.ones(len(i)), -np.ones(len(i))])
            self.laplacian = sparse.csc_matrix((data, (rows, cols)), shape=(n, n))

        self.matrix = (sparse.eye(n, format="csc") + self.lambda_ls * self.laplacian).tocsc()
        self._lu = splu(self.matrix)

    def to_differential(self, vertices: np.ndarray) -> np.ndarray:
        return np.asarray(self.matrix @ np.asarray(vertices, dtype=np.float64), dtype=np.float64)

    def from_differential(self, u: np.ndarray) -> np.ndarray:
        return np.asarray(self._lu.solve(np.asarray(u, dtype=np.float64)), dtype=np.float64)

    def gradient_to_differential(self, grad_v: np.ndarray) -> np.ndarray:
        return np.asarray(self._lu.solve(np.asarray(grad_v, dtype=np.float64), trans="T"), dtype=np.float64)


class VectorAdam:
    """Rotation-equivariant Vector Adam optimizer (Ling et al., 2022) with commit-after-accept."""

    def __init__(
        self,
        shape: tuple[int, ...],
        lr: float,
        *,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
    ) -> None:
        if len(shape) != 2 or shape[1] != 3:
            raise ValueError(f"VectorAdam expects shape (N, 3), got {shape}")
        self.lr = float(lr)
        self.beta1 = float(betas[0])
        self.beta2 = float(betas[1])
        self.eps = float(eps)
        self.step_count = 0
        self.m = np.zeros(shape, dtype=np.float64)
        self.v = np.zeros((shape[0], 1), dtype=np.float64)

    def propose_step(self, grad: np.ndarray, *, lr: float | None = None) -> np.ndarray:
        """Read-only step proposal without mutating internal moments."""
        g = np.asarray(grad, dtype=np.float64)
        if g.shape != self.m.shape:
            raise ValueError(f"Expected gradient shape {self.m.shape}, got {g.shape}")
        next_step = self.step_count + 1
        m_next = self.beta1 * self.m + (1.0 - self.beta1) * g
        g_norm2 = np.sum(g * g, axis=1, keepdims=True)
        v_next = self.beta2 * self.v + (1.0 - self.beta2) * g_norm2
        m_hat = m_next / (1.0 - self.beta1**next_step)
        v_hat = v_next / (1.0 - self.beta2**next_step)
        step_lr = self.lr if lr is None else float(lr)
        return -step_lr * m_hat / (np.sqrt(v_hat) + self.eps)

    def commit_step(
        self,
        grad: np.ndarray,
        *,
        active_mask: np.ndarray | None = None,
        frozen_mask: np.ndarray | None = None,
        scale: float = 1.0,
    ) -> None:
        """Commit Adam moment update after step acceptance."""
        if float(scale) <= 0.0:
            return
        g = np.asarray(grad, dtype=np.float64)
        if g.shape != self.m.shape:
            raise ValueError(f"Expected gradient shape {self.m.shape}, got {g.shape}")
        self.step_count += 1
        g_norm2 = np.sum(g * g, axis=1, keepdims=True)
        m_new = self.beta1 * self.m + (1.0 - self.beta1) * g
        v_new = self.beta2 * self.v + (1.0 - self.beta2) * g_norm2

        if frozen_mask is not None:
            frozen = np.asarray(frozen_mask, dtype=bool)
        elif active_mask is not None:
            frozen = ~np.asarray(active_mask, dtype=bool)
        else:
            frozen = None

        if frozen is not None:
            if frozen.shape != (len(self.m),):
                raise ValueError(f"Expected mask shape {(len(self.m),)}, got {frozen.shape}")
            m_new[frozen] = 0.0
            v_new[frozen] = self.v[frozen]

        self.m = m_new
        self.v = v_new

    def damp_moments(self, m_factor: float = 0.5, v_factor: float | None = None) -> None:
        """Damp optimizer moments across preconditioner lambda transitions."""
        mf = float(m_factor)
        vf = (mf * mf) if v_factor is None else float(v_factor)
        self.m = mf * self.m
        self.v = np.maximum(0.0, vf * self.v)

    def compute_step(self, grad: np.ndarray, *, lr: float | None = None) -> np.ndarray:
        delta = self.propose_step(grad, lr=lr)
        self.commit_step(grad, scale=1.0)
        return delta

    def step(self, params: np.ndarray, grad: np.ndarray, *, lr: float | None = None) -> np.ndarray:
        return np.asarray(params, dtype=np.float64) + self.compute_step(grad, lr=lr)

    def transfer_to_remesh(
        self,
        old_verts: np.ndarray,
        new_verts: np.ndarray,
        *,
        damping: float = 0.5,
        k: int = 3,
    ) -> None:
        ov = np.asarray(old_verts, dtype=np.float64)
        nv = np.asarray(new_verts, dtype=np.float64)
        kk = max(1, min(int(k), len(ov)))
        tree = cKDTree(ov)
        dists, idx = tree.query(nv, k=kk)
        if kk == 1:
            m_new = self.m[idx]
            v_new = self.v[idx]
        else:
            exact = dists[:, 0] < 1e-12
            inv_d = 1.0 / np.maximum(dists, 1e-12)
            w = inv_d / np.sum(inv_d, axis=1, keepdims=True)
            m_new = np.einsum("ij,ijk->ik", w, self.m[idx])
            v_new = np.einsum("ij,ijk->ik", w, self.v[idx])
            if np.any(exact):
                m_new[exact] = self.m[idx[exact, 0]]
                v_new[exact] = self.v[idx[exact, 0]]
        d = float(damping)
        self.m = d * m_new
        self.v = np.maximum(0.0, (d * d) * v_new)


def apply_smooth_wall_barrier(
    v0: np.ndarray,
    delta: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
    *,
    cushion: float = 0.008,
) -> np.ndarray:
    """Apply C^1 smooth inward-only wall barrier keeping vertices strictly inside (lo, hi)."""
    v0_a = np.asarray(v0, dtype=np.float64)
    d_a = np.asarray(delta, dtype=np.float64)
    lo_a = np.asarray(lo, dtype=np.float64)
    hi_a = np.asarray(hi, dtype=np.float64)
    out = v0_a + d_a

    for ax in range(3):
        l_b = float(lo_a[ax])
        h_b = float(hi_a[ax])
        c_ax = min(float(cushion), 0.25 * (h_b - l_b))
        x0 = v0_a[:, ax]
        dx = d_a[:, ax]
        x1 = out[:, ax].copy()

        entry_hi = h_b - c_ax
        m_push_hi = dx > 0.0
        if np.any(m_push_hi):
            m_cross = m_push_hi & (x0 < entry_hi) & (x1 > entry_hi)
            if np.any(m_cross):
                ex = x1[m_cross] - entry_hi
                x1[m_cross] = entry_hi + c_ax * (ex / (c_ax + ex))
            m_in_hi = m_push_hi & (x0 >= entry_hi)
            if np.any(m_in_hi):
                gap = np.maximum(h_b - x0[m_in_hi], 0.0)
                step_eff = gap * (dx[m_in_hi] / (c_ax + dx[m_in_hi]))
                x1[m_in_hi] = np.where(gap > 0.0, x0[m_in_hi] + step_eff, h_b - 1e-4)

        entry_lo = l_b + c_ax
        m_push_lo = dx < 0.0
        if np.any(m_push_lo):
            m_cross = m_push_lo & (x0 > entry_lo) & (x1 < entry_lo)
            if np.any(m_cross):
                ex = entry_lo - x1[m_cross]
                x1[m_cross] = entry_lo - c_ax * (ex / (c_ax + ex))
            m_in_lo = m_push_lo & (x0 <= entry_lo)
            if np.any(m_in_lo):
                gap = np.maximum(x0[m_in_lo] - l_b, 0.0)
                adx = -dx[m_in_lo]
                step_eff = gap * (adx / (c_ax + adx))
                x1[m_in_lo] = np.where(gap > 0.0, x0[m_in_lo] - step_eff, l_b + 1e-4)

        x1 = np.clip(x1, l_b + 1e-5, h_b - 1e-5)
        out[:, ax] = x1
    return out


def build_adjacent_face_pairs(faces: np.ndarray) -> np.ndarray:
    """Precompute edge-adjacent triangle pairs (E_adj, 2) for a mesh topology."""
    f = np.asarray(faces, dtype=np.int64)
    nf = len(f)
    if nf == 0:
        return np.empty((0, 2), dtype=np.int64)
    e0 = np.stack([f[:, 0], f[:, 1]], axis=1)
    e1 = np.stack([f[:, 1], f[:, 2]], axis=1)
    e2 = np.stack([f[:, 2], f[:, 0]], axis=1)
    edges = np.vstack([e0, e1, e2])
    fids = np.tile(np.arange(nf, dtype=np.int64), 3)
    undir = np.sort(edges, axis=1)
    max_v = int(f.max()) + 1
    keys = undir[:, 0] * max_v + undir[:, 1]
    order = np.argsort(keys, kind="mergesort")
    ks = keys[order]
    fs = fids[order]
    same = ks[:-1] == ks[1:]
    if not np.any(same):
        return np.empty((0, 2), dtype=np.int64)
    return np.stack([fs[:-1][same], fs[1:][same]], axis=1)


def count_dihedral_folds(
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    adj_pairs: np.ndarray | None = None,
    min_dihedral_dot: float = -0.85,
) -> int:
    """Count edge-adjacent face pairs folded past acos(min_dihedral_dot)."""
    v = np.asarray(vertices, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    pairs = build_adjacent_face_pairs(f) if adj_pairs is None else adj_pairs
    if len(pairs) == 0:
        return 0
    cr = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    n = cr / np.maximum(np.linalg.norm(cr, axis=1, keepdims=True), 1e-30)
    dots = np.einsum("ij,ij->i", n[pairs[:, 0]], n[pairs[:, 1]])
    return int(np.sum(dots < float(min_dihedral_dot)))


def count_self_intersections(
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    backend: str = "metal",
) -> int:
    """Detect inverted/self-intersecting faces via outward-offset centroid containment."""
    v = np.asarray(vertices, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    m = LBVH.build(v, f)
    va, vb, vc = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    c = (va + vb + vc) / 3.0
    cr = np.cross(vb - va, vc - va)
    n = cr / np.maximum(np.linalg.norm(cr, axis=1, keepdims=True), 1e-30)
    p_out = (c + 1e-4 * n).astype(np.float32)
    return int(np.sum(mesh_contains(m, p_out, backend=backend)))


def _piercing_edges(x: np.ndarray, y: np.ndarray, tol: float = 1e-12) -> np.ndarray:
    a, b, c = y.transpose(1, 0, 2)
    normal = np.cross(b - a, c - a)
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-30)
    d = np.sum((x - a[:, None]) * normal[:, None], axis=2)
    end = np.roll(d, -1, axis=1)
    i, k = np.where(((d > tol) & (end < -tol)) | ((d < -tol) & (end > tol)))
    t = d[i, k] / (d[i, k] - end[i, k])
    p = x[i, k] + t[:, None] * (x[i, (k + 1) % 3] - x[i, k])
    edges = np.roll(y[i], -1, axis=1) - y[i]
    side = np.sum(np.cross(edges, p[:, None] - y[i]) * normal[i, None], axis=2)
    return i[(side > tol * np.linalg.norm(edges, axis=2)).all(axis=1)]


def count_crossing_triangle_pairs(
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    tol: float = 1e-12,
) -> tuple[int, list[list[int]]]:
    """Count unordered triangle pairs with strict edge-to-interior crossings."""
    tri = np.asarray(vertices, dtype=np.float64)[np.asarray(faces, dtype=np.int64)]
    lo, hi = tri.min(axis=1), tri.max(axis=1)
    tree = cKDTree((lo + hi) * 0.5)
    pairs = tree.query_pairs((hi - lo).max() + 1e-12, p=np.inf, output_type="ndarray")
    if len(pairs) == 0:
        return 0, []
    i, j = pairs.T
    pairs = pairs[((lo[i] <= hi[j]) & (lo[j] <= hi[i])).all(axis=1)]
    if len(pairs) == 0:
        return 0, []
    x, y = tri[pairs[:, 0]], tri[pairs[:, 1]]
    hits = np.union1d(_piercing_edges(x, y, tol=tol), _piercing_edges(y, x, tol=tol))
    examples = sorted(pairs[hits].tolist())[:3] if len(hits) else []
    return int(len(hits)), examples


def apply_anti_pancake_guard(
    vertices: np.ndarray,
    faces: np.ndarray,
    delta: np.ndarray,
    *,
    d_min: float = 0.014,
    cushion_ratio: float = 1.25,
    opposing_cos: float = -0.80,
    repel_strength: float = 0.0,
    max_repel: float = 0.001,
) -> tuple[np.ndarray, np.ndarray]:
    """Shape-blind minimum-thickness guard preventing thin interior web collapse."""
    v = np.asarray(vertices, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    step = np.array(delta, dtype=np.float64, copy=True)
    n_verts = len(v)
    thin_mask = np.zeros(n_verts, dtype=bool)
    if float(d_min) <= 0.0 or len(f) == 0:
        return step, thin_mask

    d_guard = float(cushion_ratio) * float(d_min)
    va, vb, vc = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    centroids = (va + vb + vc) / 3.0
    cr = np.cross(vb - va, vc - va)
    dbl_a = np.maximum(np.linalg.norm(cr, axis=1), 1e-30)
    fn = cr / dbl_a[:, None]

    tree = cKDTree(centroids)
    pairs = tree.query_pairs(r=d_guard, output_type="ndarray")
    if len(pairs) == 0:
        return step, thin_mask

    fa = pairs[:, 0]
    fb = pairs[:, 1]
    na = fn[fa]
    nb = fn[fb]
    ndot = np.einsum("ij,ij->i", na, nb)
    m_opp = ndot < float(opposing_cos)
    if not np.any(m_opp):
        return step, thin_mask

    fa, fb, na, nb = fa[m_opp], fb[m_opp], na[m_opp], nb[m_opp]
    diff = centroids[fb] - centroids[fa]
    dist_all = np.linalg.norm(diff, axis=1)
    proj_a = np.einsum("ij,ij->i", diff, na)
    proj_b = -np.einsum("ij,ij->i", diff, nb)
    m_int = (dist_all > 1e-9) & (proj_a < -0.5 * dist_all) & (proj_b < -0.5 * dist_all)
    if not np.any(m_int):
        return step, thin_mask

    fa, fb = fa[m_int], fb[m_int]
    sep_n = 0.5 * (-proj_a[m_int] - proj_b[m_int])
    dist = dist_all[m_int]
    thick_pair = np.minimum(dist, sep_n)

    face_thick = np.full(len(f), np.inf, dtype=np.float64)
    np.minimum.at(face_thick, fa, thick_pair)
    np.minimum.at(face_thick, fb, thick_pair)

    thin_f = np.flatnonzero(face_thick < d_guard)
    if len(thin_f) == 0:
        return step, thin_mask

    vert_thick = np.full(n_verts, np.inf, dtype=np.float64)
    for k in range(3):
        np.minimum.at(vert_thick, f[thin_f, k], face_thick[thin_f])

    vn = np.zeros((n_verts, 3), dtype=np.float64)
    for k in range(3):
        np.add.at(vn, f[:, k], cr)
    vn_len = np.linalg.norm(vn, axis=1, keepdims=True)
    vn = np.where(vn_len > 1e-30, vn / np.maximum(vn_len, 1e-30), 0.0)

    active = vert_thick < d_guard
    thin_mask = vert_thick <= float(d_min)
    span = max(d_guard - float(d_min), 1e-9)
    alpha_all = np.ones(n_verts, dtype=np.float64)
    if np.any(active):
        frac = np.clip((vert_thick[active] - float(d_min)) / span, 0.0, 1.0)
        alpha_all[active] = frac * frac
    for _ in range(2):
        fa0, fa1, fa2 = f[:, 0], f[:, 1], f[:, 2]
        a_face = (alpha_all[fa0] + alpha_all[fa1] + alpha_all[fa2]) / 3.0
        a_sum = np.zeros(n_verts, dtype=np.float64)
        a_cnt = np.zeros(n_verts, dtype=np.float64)
        for k in range(3):
            np.add.at(a_sum, f[:, k], a_face)
            np.add.at(a_cnt, f[:, k], 1.0)
        alpha_all = np.minimum(alpha_all, 0.5 * alpha_all + 0.5 * (a_sum / np.maximum(a_cnt, 1.0)))

    damp_v = np.flatnonzero(alpha_all < 1.0 - 1e-9)
    if len(damp_v) > 0:
        n_a = vn[damp_v]
        dn = np.einsum("ij,ij->i", step[damp_v], n_a)
        inward = dn < 0.0
        if np.any(inward):
            corr = -((1.0 - alpha_all[damp_v[inward]]) * dn[inward])[:, None] * n_a[inward]
            step[damp_v[inward]] += corr

    idx_a = np.flatnonzero(active)
    if len(idx_a) > 0 and float(repel_strength) > 0.0:
        t_a = vert_thick[idx_a]
        too_thin = t_a < (0.90 * float(d_min))
        if np.any(too_thin):
            deficit = (0.90 * float(d_min)) - t_a[too_thin]
            push = np.minimum(float(repel_strength) * deficit, float(max_repel))
            step[idx_a[too_thin]] += push[:, None] * vn[idx_a[too_thin]]

    return step, thin_mask


def guard_gradient_anti_pancake(
    vertices: np.ndarray,
    faces: np.ndarray,
    grad_v: np.ndarray,
    *,
    d_min: float = 0.042,
    cushion_ratio: float = 1.25,
    opposing_cos: float = -0.80,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply shape-blind anti-pancake guard to vertex gradient g_v before LargeSteps."""
    neg_g_guarded, thin_mask = apply_anti_pancake_guard(
        vertices,
        faces,
        -np.asarray(grad_v, dtype=np.float64),
        d_min=d_min,
        cushion_ratio=cushion_ratio,
        opposing_cos=opposing_cos,
        repel_strength=0.0,
    )
    return -neg_g_guarded, thin_mask


def guard_gradient_wall_barrier(
    vertices: np.ndarray,
    grad_v: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
    *,
    cushion: float = 0.008,
) -> np.ndarray:
    """Smoothly damp outward wall-pushing descent components before LargeSteps."""
    v = np.asarray(vertices, dtype=np.float64)
    g = np.array(grad_v, dtype=np.float64, copy=True)
    lo_a = np.asarray(lo, dtype=np.float64)
    hi_a = np.asarray(hi, dtype=np.float64)
    for ax in range(3):
        l_b = float(lo_a[ax])
        h_b = float(hi_a[ax])
        c_ax = min(float(cushion), 0.25 * (h_b - l_b))
        x = v[:, ax]
        m_hi = (x > h_b - c_ax) & (g[:, ax] < 0.0)
        if np.any(m_hi):
            frac = np.clip((h_b - x[m_hi]) / max(c_ax, 1e-9), 0.0, 1.0)
            g[m_hi, ax] *= frac * frac
        m_lo = (x < l_b + c_ax) & (g[:, ax] > 0.0)
        if np.any(m_lo):
            frac = np.clip((x[m_lo] - l_b) / max(c_ax, 1e-9), 0.0, 1.0)
            g[m_lo, ax] *= frac * frac
    return g


def check_candidate_faces(
    v_cand: np.ndarray,
    faces: np.ndarray,
    n0: np.ndarray,
    *,
    adj_pairs: np.ndarray | None = None,
    min_normal_dot: float = 0.05,
    min_dihedral_dot: float = -0.85,
    check_si: bool = True,
    backend: str = "metal",
) -> tuple[bool, np.ndarray]:
    """Validate candidate mesh: non-degeneracy, positive volume, normal flip, dihedral, SI."""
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

    pairs = build_adjacent_face_pairs(f) if adj_pairs is None else adj_pairs
    if len(pairs) > 0:
        ddots = np.einsum("ij,ij->i", n1[pairs[:, 0]], n1[pairs[:, 1]])
        folded = ddots < float(min_dihedral_dot)
        if np.any(folded):
            bad[pairs[folded, 0]] = True
            bad[pairs[folded, 1]] = True

    if signed_volume(v_cand, f) <= 0.0:
        return False, np.ones(len(f), dtype=bool)
    if np.any(bad):
        return False, bad

    if check_si:
        m = LBVH.build(v_cand, f)
        c = (v_cand[f[:, 0]] + v_cand[f[:, 1]] + v_cand[f[:, 2]]) / 3.0
        p_out = (c + 1e-4 * n1).astype(np.float32)
        si_mask = mesh_contains(m, p_out, backend=backend).astype(bool)
        if np.any(si_mask):
            return False, si_mask
    return True, bad


def safe_apply_bounded_step(
    vertices: np.ndarray,
    faces: np.ndarray,
    delta: np.ndarray,
    bounds_lo: np.ndarray,
    bounds_hi: np.ndarray,
    *,
    adj_pairs: np.ndarray | None = None,
    max_disp: float = 0.012,
    min_normal_dot: float = 0.05,
    min_dihedral_dot: float = -0.85,
    anti_pancake_d_min: float = 0.012,
    wall_cushion: float = 0.008,
    max_mask_iters: int = 6,
    max_backtracks: int = 6,
    backend: str = "metal",
) -> tuple[np.ndarray, float, np.ndarray]:
    """Shape-blind bounded step application with anti-pancake, wall barrier, dihedral & SI guards."""
    v0 = np.asarray(vertices, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    step_raw = np.asarray(delta, dtype=np.float64)
    lo = np.asarray(bounds_lo, dtype=np.float64)
    hi = np.asarray(bounds_hi, dtype=np.float64)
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

    pairs = build_adjacent_face_pairs(f) if adj_pairs is None else adj_pairs
    cr0 = np.cross(v0[f[:, 1]] - v0[f[:, 0]], v0[f[:, 2]] - v0[f[:, 0]])
    n0 = cr0 / np.maximum(np.linalg.norm(cr0, axis=1, keepdims=True), 1e-30)

    def _propose(s_disp: np.ndarray) -> np.ndarray:
        return apply_smooth_wall_barrier(v0, s_disp, lo, hi, cushion=wall_cushion)

    def _try_mask(step_scale: float, init_bad_f: np.ndarray) -> tuple[np.ndarray, float, np.ndarray] | None:
        if np.all(init_bad_f):
            return None
        frozen = np.zeros(n_verts, dtype=bool)
        bad_f = init_bad_f
        for _ in range(int(max_mask_iters)):
            bad_v = np.unique(f[bad_f].ravel())
            frozen[bad_v] = True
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
            step_m = step * wt[:, None]
            cand = _propose(step_scale * step_m)
            ok, bad_f = check_candidate_faces(
                cand, f, n0, adj_pairs=pairs,
                min_normal_dot=min_normal_dot, min_dihedral_dot=min_dihedral_dot, backend=backend,
            )
            if ok:
                eff = step_scale * float(np.mean(wt))
                return cand, max(eff, 1e-4), frozen
        return None

    cand0 = _propose(base_scale * step)
    ok0, bad0 = check_candidate_faces(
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
    ok1, bad1 = check_candidate_faces(
        cand1, f, n0, adj_pairs=pairs,
        min_normal_dot=min_normal_dot, min_dihedral_dot=min_dihedral_dot, backend=backend,
    )
    if ok1:
        return cand1, half_scale, no_frozen

    masked1 = _try_mask(half_scale, bad1)
    if masked1 is not None:
        return masked1

    scale = 0.25 * base_scale
    for _ in range(int(max_backtracks)):
        cand = _propose(scale * step)
        ok, _ = check_candidate_faces(
            cand, f, n0, adj_pairs=pairs,
            min_normal_dot=min_normal_dot, min_dihedral_dot=min_dihedral_dot, backend=backend,
        )
        if ok:
            return cand, scale, no_frozen
        scale *= 0.5
    return v0.copy(), 0.0, all_frozen


def safe_remesh_bounded(
    vertices: np.ndarray,
    faces: np.ndarray,
    target_edge_len: float,
    bounds_lo: np.ndarray,
    bounds_hi: np.ndarray,
    *,
    n_iters: int = 2,
    relax_weight: float = 0.30,
    min_dihedral_deg: float = 36.0,
    min_dihedral_dot: float = -0.85,
    backend: str = "metal",
) -> tuple[np.ndarray, np.ndarray, bool, str]:
    """Topology-, fold-, and self-intersection-validated isotropic remeshing inside [lo, hi]."""
    try:
        v_r, f_r = remesh_isotropic(
            vertices, faces, float(target_edge_len),
            n_iters=int(n_iters), relax_weight=float(relax_weight), min_dihedral_deg=float(min_dihedral_deg),
        )
        lo = np.asarray(bounds_lo, dtype=np.float64)
        hi = np.asarray(bounds_hi, dtype=np.float64)
        v_r = apply_smooth_wall_barrier(v_r, np.zeros_like(v_r), lo, hi, cushion=0.002)
        topo = mesh_topology_stats(v_r, f_r)
        if not (topo["watertight"] and topo["euler"] == 2 and topo["volume"] > 0.0 and topo["n_fp32_degenerate"] == 0):
            return vertices, faces, False, f"invalid_topo:{topo}"
        n_folds = count_dihedral_folds(v_r, f_r, min_dihedral_dot=min_dihedral_dot)
        if n_folds > 0:
            v_p = taubin_smooth(v_r, f_r, n_iters=2, lam=0.30, mu=-0.31)
            v_p = apply_smooth_wall_barrier(v_p, np.zeros_like(v_p), lo, hi, cushion=0.002)
            if count_dihedral_folds(v_p, f_r, min_dihedral_dot=min_dihedral_dot) == 0:
                v_r = v_p
                n_folds = 0
        if n_folds > 0:
            return vertices, faces, False, f"dihedral_folds:{n_folds}"
        n_si = count_self_intersections(v_r, f_r, backend=backend)
        if n_si > 0:
            return vertices, faces, False, f"self_intersections:{n_si}"
        return v_r, f_r.astype(np.int32), True, "ok"
    except Exception as exc:
        return vertices, faces, False, str(exc)


def _sample_surface_points(
    vertices: np.ndarray,
    faces: np.ndarray,
    n_samples: int,
    seed: int,
) -> np.ndarray:
    v = np.asarray(vertices, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    va, vb, vc = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    areas = 0.5 * np.linalg.norm(np.cross(vb - va, vc - va), axis=1)
    probs = areas / np.sum(areas)
    rng = np.random.default_rng(seed)
    fi = rng.choice(len(f), size=int(n_samples), replace=True, p=probs)
    r1 = np.sqrt(rng.random(int(n_samples)))[:, None]
    r2 = rng.random(int(n_samples))[:, None]
    return (1.0 - r1) * va[fi] + r1 * (1.0 - r2) * vb[fi] + (r1 * r2) * vc[fi]


def chamfer_distance_3d(
    verts_a: np.ndarray,
    faces_a: np.ndarray,
    verts_b: np.ndarray,
    faces_b: np.ndarray,
    *,
    n_samples: int = 20_000,
    seed: int = 0,
) -> dict[str, float]:
    """Symmetric area-weighted Chamfer distance (L1, squared L2, and 99th-percentile Hausdorff)."""
    pa = _sample_surface_points(verts_a, faces_a, n_samples, seed)
    pb = _sample_surface_points(verts_b, faces_b, n_samples, seed + 1)
    da, _ = cKDTree(pb).query(pa, k=1)
    db, _ = cKDTree(pa).query(pb, k=1)
    return {
        "chamfer_l1": 0.5 * (float(np.mean(da)) + float(np.mean(db))),
        "chamfer_l2": 0.5 * (float(np.mean(da * da)) + float(np.mean(db * db))),
        "hausdorff_99": float(max(np.quantile(da, 0.99), np.quantile(db, 0.99))),
    }


def volumetric_iou_3d(
    mesh_a: LBVH,
    mesh_b: LBVH,
    *,
    bounds_lo: tuple[float, float, float],
    bounds_hi: tuple[float, float, float],
    res: int = 128,
    chunk_slices: int = 16,
    backend: str = "metal",
) -> float:
    """Exact GPU/CPU signed-distance volumetric IoU on a res^3 grid inside [bounds_lo, bounds_hi]."""
    xs = np.linspace(bounds_lo[0], bounds_hi[0], int(res), dtype=np.float32)
    ys = np.linspace(bounds_lo[1], bounds_hi[1], int(res), dtype=np.float32)
    zs = np.linspace(bounds_lo[2], bounds_hi[2], int(res), dtype=np.float32)
    inter = 0
    union = 0
    for z0 in range(0, int(res), int(chunk_slices)):
        z1 = min(int(res), z0 + int(chunk_slices))
        xx, yy, zz = np.meshgrid(xs, ys, zs[z0:z1], indexing="ij")
        pts = np.ascontiguousarray(np.column_stack([xx.ravel(), yy.ravel(), zz.ravel()]), dtype=np.float32)
        in_a = mesh_signed_distance(mesh_a, pts, backend=backend) < 0.0
        in_b = mesh_signed_distance(mesh_b, pts, backend=backend) < 0.0
        inter += int(np.sum(in_a & in_b))
        union += int(np.sum(in_a | in_b))
    return float(inter) / float(union) if union > 0 else 1.0


__all__ = [
    "LargeSteps",
    "VectorAdam",
    "apply_anti_pancake_guard",
    "apply_smooth_wall_barrier",
    "build_adjacent_face_pairs",
    "build_cotangent_laplacian",
    "chamfer_distance_3d",
    "check_candidate_faces",
    "count_crossing_triangle_pairs",
    "count_dihedral_folds",
    "count_fp32_degenerate_triangles",
    "count_self_intersections",
    "guard_gradient_anti_pancake",
    "guard_gradient_wall_barrier",
    "mesh_topology_stats",
    "min_triangle_angle_deg",
    "remesh_isotropic",
    "safe_apply_bounded_step",
    "safe_remesh_bounded",
    "signed_volume",
    "taubin_smooth",
    "volumetric_iou_3d",
]
