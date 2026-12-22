#!/usr/bin/env python3
"""Zero-Extra-Walk Dirichlet PDE Curvature Correction Verification (App. D.1, Eq. 19).

Part A (CPU, exact closed form):
  Verifies ``D_ell^curv z = (D_ell z - ell * sigma * g_z / 2) / (1 - ell * H_o / 2)``
  on the 3D screened-Poisson concentric spherical shell (a=0.055, b=0.18, sigma=36, g_D=1.7)
  against exact complex-step shape derivatives (expected ~7.08% -> ~0.25% at ell=0.002,
  empirical convergence order O(ell) -> O(ell^2)).

Part B (3D Multi-Geometry FD Audit):
  Prospective multi-geometry Dirichlet finite-difference audit inside ``FourPhysicsScene``
  using paired zero-extra-walk evaluation (``CVPolicy(curvature_correction=False, paired_curvature=True)``)
  checked against independent Raw MC FD and FVM-CV MC FD references:
    - ``--mode quick`` : Analytic shell + 2 canonical 3D shapes (E1 convex ellipsoid + N1 dented nonconvex)
    - ``--mode full``  : Analytic shell + full 8-shape 3D suite (E1-E4 ellipsoids + N1-N4 dented surfaces)
    - ``--mode analytic`` / ``--cpu-only`` : Part A analytic shell only.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import time

import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation
import torch

from drwalk.metal import (
    ICMLProblem,
    build_scene_lbvhs,
    eval_box_faces_cv,
    metal_device_info,
)

from . import CHECKPOINTS_DIR, EXPERIMENT_DIR
from .adjoint import (
    AdjointSeeds,
    CVPolicy,
    apply_dirichlet_curvature_correction,
    compute_dirichlet_gradient,
    compute_unbiased_box_loss,
    cotangent_mean_curvature,
)
from .checkpoints.setup_checkpoints import resolve_checkpoint
from .models import CoarseFVMOperator, FNO3DPrior
from .scene import (
    FourPhysicsScene,
    LETTER_CENTERS_X,
    LETTER_NAMES,
    face_cell_areas,
    make_icosphere,
    signed_volume,
)


# =============================================================================
# PART A: EXACT 3D ANALYTICAL DIRICHLET SPHERICAL SHELL (ZERO MC NOISE)
# =============================================================================

_SHELL_A = 0.055
_SHELL_B = 0.18
_SHELL_SIGMA = 36.0
_SHELL_OUTER_H = 25.0
_SHELL_G_D = 1.7
_SHELL_LOAD = np.array([0.0, 20.0])  # monopole + dipole outer Robin load
_SHELL_W = np.array([1.0, 1.0 / 3.0])
_SHELL_AREA = 4.0 * math.pi * (_SHELL_A ** 2)


def _shell_basis(r, deriv: bool = False):
    x = np.asarray(r)[..., None]
    s = np.sqrt(_SHELL_SIGMA) * np.array([1.0, -1.0])
    f = np.exp(s * x) / x
    fac = 1.0 - 1.0 / (s * x)
    if not deriv:
        return np.stack([f, f * fac], axis=-2)
    fp = f * (s - 1.0 / x)
    return np.stack([fp, fp * fac + f / (s * x * x)], axis=-2)


def _solve_dirichlet_shell(a, outer, *, adjoint: bool = False):
    inner = np.array([0.0 if adjoint else _SHELL_G_D, 0.0])
    left = _shell_basis(a)
    right = _shell_basis(_SHELL_B, deriv=True) + _SHELL_OUTER_H * _shell_basis(_SHELL_B)
    mat = np.stack([left, right], axis=1)
    rhs = np.stack([inner, outer], axis=1)
    coeff = np.linalg.solve(mat, rhs[..., None])[..., 0]
    return lambda r, deriv=False: np.einsum("...js,js->...j", _shell_basis(r, deriv), coeff)


def _shell_d_grad(du: np.ndarray, dl: np.ndarray) -> float:
    return float(-_SHELL_AREA * (_SHELL_W @ (du * dl)))


def run_analytic_shell_benchmark() -> dict[str, object]:
    """Verify exact analytical radius-gradient bias drop (7.08% -> 0.25%) and O(ell^2) order."""
    u = _solve_dirichlet_shell(_SHELL_A, _SHELL_LOAD, adjoint=False)
    lam = _solve_dirichlet_shell(_SHELL_A, u(_SHELL_B), adjoint=True)

    # Independent complex-step reference for J(a) = 2*pi*b^2 * W . u_a(b)^2
    cstep = 1e-22
    u_c = _solve_dirichlet_shell(_SHELL_A + 1j * cstep, _SHELL_LOAD, adjoint=False)(_SHELL_B)
    j_c = 2.0 * math.pi * (_SHELL_B ** 2) * (_SHELL_W @ (u_c * u_c))
    grad_complex = float(np.imag(j_c) / cstep)
    grad_hadamard = _shell_d_grad(u(_SHELL_A, True), lam(_SHELL_A, True))
    assert abs(grad_hadamard - grad_complex) / abs(grad_complex) < 1e-10

    h_sphere = np.full(2, 2.0 / _SHELL_A, dtype=np.float64)
    trace_u = np.array([_SHELL_G_D, 0.0], dtype=np.float64)
    trace_lam = np.zeros(2, dtype=np.float64)

    rows = []
    for ell in (0.002, 0.001, 0.0001):
        du = (u(_SHELL_A + ell) - trace_u) / ell
        dl = (lam(_SHELL_A + ell) - trace_lam) / ell
        hu = (u(_SHELL_A + 0.5 * ell) - trace_u) / (0.5 * ell)
        hl = (lam(_SHELL_A + 0.5 * ell) - trace_lam) / (0.5 * ell)

        # Apply production Eq. (19) helper mode-by-mode (monopole trace g_D, dipole trace 0)
        cu = np.empty(2, dtype=np.float64)
        for j in range(2):
            c_j, _, ng = apply_dirichlet_curvature_correction(
                np.array([du[j]]),
                ell,
                np.array([h_sphere[j]]),
                sigma=_SHELL_SIGMA,
                trace_val=float(trace_u[j]),
            )
            assert ng == 0
            cu[j] = c_j[0]
        cl, _, ng_l = apply_dirichlet_curvature_correction(
            dl, ell, h_sphere, sigma=_SHELL_SIGMA, trace_val=0.0
        )
        assert ng_l == 0

        g_raw = _shell_d_grad(du, dl)
        g_curv = _shell_d_grad(cu, cl)
        g_rich_fac = _shell_d_grad(2.0 * hu - du, 2.0 * hl - dl)
        g_rich_prod = 2.0 * _shell_d_grad(hu, hl) - g_raw

        def _entry(val: float) -> dict[str, float]:
            return {
                "value": float(val),
                "signed_error": float(val - grad_complex),
                "rel_error_pct": float(100.0 * abs(val - grad_complex) / abs(grad_complex)),
            }

        rows.append({
            "ell": float(ell),
            "curvature_denominator": float(1.0 - 0.5 * ell * (2.0 / _SHELL_A)),
            "raw": _entry(g_raw),
            "curvature": _entry(g_curv),
            "richardson_factors": _entry(g_rich_fac),
            "richardson_product": _entry(g_rich_prod),
        })

    orders = {
        k: float(math.log2(rows[0][k]["rel_error_pct"] / rows[1][k]["rel_error_pct"]))
        for k in ("raw", "curvature", "richardson_factors", "richardson_product")
    }
    return {
        "a": _SHELL_A,
        "b": _SHELL_B,
        "sigma": _SHELL_SIGMA,
        "g_D": _SHELL_G_D,
        "H_object": float(2.0 / _SHELL_A),
        "reference_complex_step": grad_complex,
        "reference_hadamard": grad_hadamard,
        "rows": rows,
        "orders_0p002_to_0p001": orders,
    }


# =============================================================================
# PART B: PROSPECTIVE MULTI-GEOMETRY 3D DIRICHLET METAL FD AUDIT
# =============================================================================

LOCKED_CASES: list[dict[str, object]] = [
    {"id": "E1", "axes": [0.056, 0.053, 0.059], "euler_deg": [0, 0, 0]},
    {"id": "E2", "axes": [0.081, 0.034, 0.105], "euler_deg": [9, -18, 8]},
    {"id": "E3", "axes": [0.047, 0.048, 0.124], "euler_deg": [-6, 11, -16]},
    {"id": "E4", "axes": [0.105, 0.036, 0.054], "euler_deg": [-15, -22, 12]},
    {"id": "N1", "axes": [0.072, 0.048, 0.086], "euler_deg": [5, 14, 4], "dent": [0.46, 0.37, [0.2, 1.0, 0.23]]},
    {"id": "N2", "axes": [0.081, 0.042, 0.096], "euler_deg": [-8, -4, 12], "dent": [0.58, 0.29, [1.0, -0.3, 0.14]]},
    {"id": "N3", "axes": [0.063, 0.054, 0.097], "euler_deg": [13, 18, -4], "dent": [0.55, 0.25, [0.08, -0.4, -1.0]]},
    {"id": "N4", "axes": [0.090, 0.037, 0.072], "euler_deg": [-6, 21, 11], "dent": [0.65, 0.17, [-0.5, -1.0, 0.33]]},
]

QUICK_CASE_IDS: tuple[str, ...] = ("E1", "N1")


def _diagnostic_target(scene: FourPhysicsScene) -> np.ndarray:
    xcoord: list[float] = []
    for f_idx, (nu, nv) in enumerate(scene.face_res):
        ux = scene.box_lo[0] + (scene.box_hi[0] - scene.box_lo[0]) * (np.arange(nu) + 0.5) / nu
        if f_idx < 2:
            xcoord.extend(np.full(nu * nv, scene.box_hi[0] if f_idx else scene.box_lo[0]))
        else:
            xcoord.extend(np.repeat(ux, nv))
    return 0.10 + 0.19 * np.sin((np.asarray(xcoord) - LETTER_CENTERS_X[0]) * (2.0 * np.pi / 0.36))


def _base_four_body_geometry(scene: FourPhysicsScene):
    split = {"I": 2, "C": 3, "M": 3, "L": 3}
    meshes, dirs = {}, {}
    for key, xc in zip(LETTER_NAMES, LETTER_CENTERS_X):
        unit, faces = make_icosphere(1.0, subdivisions=split[key])
        c = np.array([xc, 0.0, 0.0])
        rel = unit * np.array([0.071, 0.045, 0.094])
        if key == "L":
            bump = np.exp(-np.sum((unit - [0.0, -1.0, 0.0]) ** 2, axis=1) / 0.32)
            rel *= (1.0 - 0.42 * bump)[:, None]
        tx = np.zeros_like(rel)
        tx[:, 0] = 0.08
        dirs[f"{key}/scale"] = rel
        dirs[f"{key}/tx"] = tx
        meshes[key] = (rel + c, faces)
    return meshes, dirs


def _case_geometry(scene: FourPhysicsScene, spec: dict[str, object]):
    meshes, dirs = _base_four_body_geometry(scene)
    unit, f = make_icosphere(1.0, subdivisions=3)
    axes = np.asarray(spec["axes"], dtype=np.float64)
    ctr = np.array([LETTER_CENTERS_X[2], 0.0, 0.0], dtype=np.float64)
    rot = Rotation.from_euler("xyz", spec["euler_deg"], degrees=True).as_matrix()
    orders = ["M/scale", "M/tx"]
    scale = np.ones((len(unit), 1), dtype=np.float64)
    if "dent" in spec:
        depth, width, coord = spec["dent"]
        direction = np.asarray(coord, dtype=np.float64)
        direction /= np.linalg.norm(direction)
        phi = np.exp(-np.sum((unit - direction) ** 2, axis=1) / width)[:, None]
        scale -= depth * phi
        orders.append("M/dent")
        dirs["M/dent"] = (0.076 * phi * unit) @ rot.T
    rel = (unit * axes * scale) @ rot.T
    v = rel + ctr
    meshes["M"] = (v, f)
    dirs["M/scale"] = rel
    mode_vels = {k: dirs[k] for k in orders}
    hv = cotangent_mean_curvature(v, f)
    hull = ConvexHull(v)
    vol_ratio = float(signed_volume(v, f) / hull.volume)
    return meshes, mode_vels, orders, {
        "volume_over_hull": vol_ratio,
        "min_H": float(hv.min()),
        "max_H": float(hv.max()),
        "directions": orders,
    }


def _resolve_prior_mode(prior_arg: str, ckpt_dir: Path) -> tuple[str, Path | None, Path | None]:
    p_fno = resolve_checkpoint(ckpt_dir, "primal_fno.pt")
    a_fno = resolve_checkpoint(ckpt_dir, "adjoint_fno.pt")
    if prior_arg == "fno":
        if p_fno is None or a_fno is None:
            raise FileNotFoundError(
                f"FNO checkpoints not found in {ckpt_dir}. "
                "Link them with `setup_checkpoints.py --local-source ...` or pass `--prior fvm`."
            )
        return "fno", p_fno, a_fno
    if prior_arg == "auto":
        if p_fno is not None and a_fno is not None:
            return "fno", p_fno, a_fno
        return "fvm", None, None
    return prior_arg, None, None


def run_multishape_audit(
    *,
    case_ids: tuple[str, ...] | None = None,
    grad_reps: int = 16,
    fd_reps: int = 12,
    fd_walks: int = 64,
    walks_box: int = 24,
    walks_dir: int = 16,
    fvm_grid: tuple[int, int, int] = (108, 18, 36),
    ckpt_dir: Path = CHECKPOINTS_DIR,
    prior_mode: str = "auto",
    backend: str = "metal",
) -> dict[str, object]:
    """Run prospective multi-geometry Dirichlet curvature audit against paired FD references."""
    t0 = time.perf_counter()
    scene = FourPhysicsScene.canonical()
    assert scene.letter_for("dirichlet") == "M"
    target = _diagnostic_target(scene)
    areas = face_cell_areas(scene).ravel()
    dev = metal_device_info() if backend == "metal" else "CPU"

    resolved_prior, p_fno, a_fno = _resolve_prior_mode(prior_mode, ckpt_dir)
    fno_prior: FNO3DPrior | None = None
    if resolved_prior == "fno":
        assert p_fno is not None and a_fno is not None
        torch_dev = "mps" if (backend == "metal" and torch.backends.mps.is_available()) else "cpu"
        fno_prior = FNO3DPrior(scene, p_fno, a_fno, device=torch_dev)
        fno_prior.warmup()

    methods = ("native", resolved_prior) if resolved_prior in ("fno", "fvm") else ("native",)
    selected_cases = (
        LOCKED_CASES if case_ids is None else [c for c in LOCKED_CASES if c["id"] in set(case_ids)]
    )

    policy = CVPolicy(
        taylor=False,
        center_shell=True,
        analytic_neumann=True,
        curvature_correction=False,
        curvature_guard=0.25,
        paired_curvature=True,
    )
    ell = 0.002
    step_h = 0.02

    per_case: dict[str, dict[str, object]] = {}
    for spec in selected_cases:
        cid = str(spec["id"])
        idx = next(i for i, c in enumerate(LOCKED_CASES) if c["id"] == cid)
        tc0 = time.perf_counter()
        meshes, mode_vels, orders, ginfo = _case_geometry(scene, spec)
        v_m, f_m = meshes["M"]

        # 1. Independent paired central FD references (Raw MC + FVM-CV MC)
        fd_raw_means: list[float] = []
        fd_aux_means: list[float] = []
        fd_raw_ses: list[float] = []
        fd_aux_ses: list[float] = []
        for j, dname in enumerate(orders):
            v_p = v_m + step_h * mode_vels[dname]
            v_n = v_m - step_h * mode_vels[dname]
            sol_p, src_p, lvs_p = build_scene_lbvhs(scene, {**meshes, "M": (v_p, f_m)})
            sol_n, src_n, lvs_n = build_scene_lbvhs(scene, {**meshes, "M": (v_n, f_m)})
            sp_p, *_ = CoarseFVMOperator(scene, meshes=lvs_p, grid_shape=fvm_grid, solver="cg", backend=backend).solve_primal(rtol=1e-7)
            sp_n, *_ = CoarseFVMOperator(scene, meshes=lvs_n, grid_shape=fvm_grid, solver="cg", backend=backend).solve_primal(rtol=1e-7)
            prob_fd = ICMLProblem.from_scene(scene, eps_dir=2e-6, center_shell=True, analytic_neumann=True)
            diffs_raw: list[float] = []
            diffs_aux: list[float] = []
            for r in range(fd_reps):
                seed = 24_002_101 + 100_000 * idx + 1_000 * j + 17 * r
                tp = eval_box_faces_cv(
                    prob_fd, fd_walks, solid_mesh=sol_p, src_mesh=src_p, spline=sp_p,
                    seed=seed, stream=7, slot_src_mult=1, backend=backend,
                )
                tn = eval_box_faces_cv(
                    prob_fd, fd_walks, solid_mesh=sol_n, src_mesh=src_n, spline=sp_n,
                    seed=seed, stream=7, slot_src_mult=1, backend=backend,
                )
                if tp.bad_weights or tp.truncations or tn.bad_weights or tn.truncations:
                    raise RuntimeError("Invalid FD walk")
                yp, cp = tp.mean_y.ravel(), tp.mean_c.ravel()
                yn, cn = tn.mean_y.ravel(), tn.mean_c.ravel()
                lp_raw = float(0.5 * np.dot(areas, (yp - target) ** 2 - tp.var_y.ravel() / fd_walks))
                ln_raw = float(0.5 * np.dot(areas, (yn - target) ** 2 - tn.var_y.ravel() / fd_walks))
                lp_aux = float(0.5 * np.dot(areas, (yp - cp - target) ** 2 - tp.var_diff.ravel() / fd_walks))
                ln_aux = float(0.5 * np.dot(areas, (yn - cn - target) ** 2 - tn.var_diff.ravel() / fd_walks))
                diffs_raw.append((lp_raw - ln_raw) / (2.0 * step_h))
                diffs_aux.append((lp_aux - ln_aux) / (2.0 * step_h))
            dr = np.asarray(diffs_raw, dtype=np.float64)
            da = np.asarray(diffs_aux, dtype=np.float64)
            fd_raw_means.append(float(dr.mean()))
            fd_aux_means.append(float(da.mean()))
            fd_raw_ses.append(float(dr.std(ddof=1) / math.sqrt(fd_reps)) if fd_reps > 1 else 0.0)
            fd_aux_ses.append(float(da.std(ddof=1) / math.sqrt(fd_reps)) if fd_reps > 1 else 0.0)

        ref_raw = np.asarray(fd_raw_means, dtype=np.float64)
        ref_aux = np.asarray(fd_aux_means, dtype=np.float64)

        # 2. Paired gradient reps (uncorrected + curvature-corrected from identical walks)
        sol, src, parts = build_scene_lbvhs(scene, meshes)
        fvm_op = (
            CoarseFVMOperator(scene, meshes=parts, grid_shape=fvm_grid, solver="cg", backend=backend)
            if resolved_prior == "fvm"
            else None
        )
        fvm_sp_u = fvm_op.solve_primal(rtol=1e-7)[0] if fvm_op is not None else None

        samples: dict[str, dict[str, list[list[float]]]] = {
            m: {"finite": [], "curvature": []} for m in methods
        }
        total_guarded = 0
        for rep in range(grad_reps):
            seed = 32_001_001 + 100_000 * idx + 100 * rep
            seeds = AdjointSeeds((seed, 0), (seed + 1, 1), (seed + 2, 2))
            order = methods if rep % 2 == 0 else tuple(reversed(methods))
            for method in order:
                use_cv = method != "native"
                sp_u = sp_lam = None
                cache = None
                if method == "fno":
                    assert fno_prior is not None
                    sp_u, _, cache = fno_prior.predict_primal_spline(scene, parts, backend=backend)
                elif method == "fvm":
                    sp_u = fvm_sp_u

                obs = compute_unbiased_box_loss(
                    scene,
                    target,
                    solid_mesh=sol,
                    src_mesh=src,
                    walks_box=walks_box,
                    slot_src_mult=3,
                    use_cv=use_cv,
                    sp_u=sp_u,
                    seeds=seeds,
                    policy=policy,
                    backend=backend,
                )
                if obs["bad_weights"] or obs["truncations"]:
                    raise RuntimeError("Invalid box walk")

                if method == "fno":
                    assert fno_prior is not None and cache is not None
                    sp_lam, _, _ = fno_prior.predict_adjoint_spline(
                        scene, parts, obs["e_box"], cached_sdfs=cache["cached_sdfs"], backend=backend
                    )
                elif method == "fvm":
                    assert fvm_op is not None
                    sp_lam, *_ = fvm_op.solve_adjoint(obs["e_box"], rtol=1e-7)

                res = compute_dirichlet_gradient(
                    scene,
                    obs["e_box"],
                    vertices_dir=v_m,
                    faces_dir=f_m,
                    solid_mesh=sol,
                    src_mesh=src,
                    tri_offset=sol.part_offsets[2],
                    walks_lam=walks_dir,
                    walks_u=walks_dir,
                    ell=ell,
                    quad_order=2,
                    use_cv=use_cv,
                    sp_u=sp_u,
                    sp_lam=sp_lam,
                    mode_velocities=mode_vels,
                    seeds=seeds,
                    query_id_offset=300_000,
                    beta_max=1.0,
                    policy=policy,
                    backend=backend,
                )
                if res["bad_weights"] or res["truncations"] or res["invalid_samples"]:
                    raise RuntimeError(f"Invalid Dirichlet walk on {cid}")
                alt = res["alternate_curvature"]
                total_guarded = max(total_guarded, int(alt["curvature_guarded"]))
                vec_fin = [float(res["modes"][d]["total"]) for d in orders]
                vec_cur = [float(alt["modes"][d]["total"]) for d in orders]
                samples[method]["finite"].append(vec_fin)
                samples[method]["curvature"].append(vec_cur)

        case_stats: dict[str, object] = {
            "geometry": ginfo,
            "curvature_guarded_points": int(total_guarded),
            "fd_raw_mean": fd_raw_means,
            "fd_raw_se": fd_raw_ses,
            "fd_aux_mean": fd_aux_means,
            "fd_aux_se": fd_aux_ses,
            "methods": {},
        }
        for method in methods:
            a_fin = np.asarray(samples[method]["finite"], dtype=np.float64)
            a_cur = np.asarray(samples[method]["curvature"], dtype=np.float64)
            ddof = 1 if len(a_fin) > 1 else 0
            m_rec: dict[str, object] = {
                "mean_finite": a_fin.mean(axis=0).tolist(),
                "mean_curvature": a_cur.mean(axis=0).tolist(),
                "var_trace_common_finite": float(np.sum(a_fin[:, :2].var(axis=0, ddof=ddof))),
                "var_trace_common_curvature": float(np.sum(a_cur[:, :2].var(axis=0, ddof=ddof))),
            }
            for ref_name, ref_vec in (("raw_fd", ref_raw), ("fvm_cv_fd", ref_aux)):
                mse_fin_c = float(np.mean(np.sum((a_fin[:, :2] - ref_vec[:2]) ** 2, axis=1)))
                mse_cur_c = float(np.mean(np.sum((a_cur[:, :2] - ref_vec[:2]) ** 2, axis=1)))
                m_rec[f"common_{ref_name}_mse_finite"] = mse_fin_c
                m_rec[f"common_{ref_name}_mse_curvature"] = mse_cur_c
                m_rec[f"common_{ref_name}_ratio"] = float(mse_fin_c / max(mse_cur_c, 1e-30))
                if len(orders) == 3:
                    mse_fin_d = float(np.mean((a_fin[:, 2] - ref_vec[2]) ** 2))
                    mse_cur_d = float(np.mean((a_cur[:, 2] - ref_vec[2]) ** 2))
                    m_rec[f"dent_{ref_name}_mse_finite"] = mse_fin_d
                    m_rec[f"dent_{ref_name}_mse_curvature"] = mse_cur_d
                    m_rec[f"dent_{ref_name}_ratio"] = float(mse_fin_d / max(mse_cur_d, 1e-30))
            case_stats["methods"][method] = m_rec

        per_case[cid] = case_stats
        summary_parts = []
        for m in methods:
            mr = case_stats["methods"][m]
            summary_parts.append(
                f"{m}: RawFD={mr['common_raw_fd_ratio']:.2f}x, AuxFD={mr['common_fvm_cv_fd_ratio']:.2f}x"
            )
        print(
            f"[Curvature {cid}] ({time.perf_counter() - tc0:.1f}s) " + " | ".join(summary_parts),
            flush=True,
        )

    # Aggregate pooled, geometric-mean, and median ratios across all evaluated shapes
    aggregate: dict[str, object] = {}
    n_cases = len(per_case)
    for method in methods:
        agg_m: dict[str, object] = {}
        for ref_name in ("raw_fd", "fvm_cv_fd"):
            fins = [per_case[c]["methods"][method][f"common_{ref_name}_mse_finite"] for c in per_case]
            curs = [per_case[c]["methods"][method][f"common_{ref_name}_mse_curvature"] for c in per_case]
            rats = [per_case[c]["methods"][method][f"common_{ref_name}_ratio"] for c in per_case]
            geom_mean = float(math.exp(float(np.mean(np.log(np.maximum(rats, 1e-30))))))
            agg_m[f"common_{ref_name}"] = {
                "mean_mse_finite": float(np.mean(fins)),
                "mean_mse_curvature": float(np.mean(curs)),
                "pooled_mse_ratio": float(np.mean(fins) / max(np.mean(curs), 1e-30)),
                "geom_mean_per_shape_ratio": geom_mean,
                "median_per_shape_ratio": float(np.median(rats)),
                "wins": int(sum(r > 1.0 for r in rats)),
                "total_shapes": int(n_cases),
            }
            dent_cases = [c for c in per_case if f"dent_{ref_name}_ratio" in per_case[c]["methods"][method]]
            if dent_cases:
                dfins = [per_case[c]["methods"][method][f"dent_{ref_name}_mse_finite"] for c in dent_cases]
                dcurs = [per_case[c]["methods"][method][f"dent_{ref_name}_mse_curvature"] for c in dent_cases]
                drats = [per_case[c]["methods"][method][f"dent_{ref_name}_ratio"] for c in dent_cases]
                dgeom_mean = float(math.exp(float(np.mean(np.log(np.maximum(drats, 1e-30))))))
                agg_m[f"dent_{ref_name}"] = {
                    "mean_mse_finite": float(np.mean(dfins)),
                    "mean_mse_curvature": float(np.mean(dcurs)),
                    "pooled_mse_ratio": float(np.mean(dfins) / max(np.mean(dcurs), 1e-30)),
                    "geom_mean_per_shape_ratio": dgeom_mean,
                    "median_per_shape_ratio": float(np.median(drats)),
                    "wins": int(sum(r > 1.0 for r in drats)),
                    "total_shapes": int(len(dent_cases)),
                }
        aggregate[method] = agg_m

    return {
        "device": dev,
        "backend": backend,
        "prior": resolved_prior,
        "cases_evaluated": [str(c["id"]) for c in selected_cases],
        "grad_reps": int(grad_reps),
        "fd_reps": int(fd_reps),
        "fd_walks": int(fd_walks),
        "ell": ell,
        "step_h": step_h,
        "elapsed_s": float(time.perf_counter() - t0),
        "cases": per_case,
        "aggregate": aggregate,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--mode",
        choices=("quick", "full", "analytic"),
        default="quick",
        help="quick: analytic shell + 2 shapes (E1, N1); full: analytic shell + 8 shapes (App. D.1); analytic: Part A only",
    )
    ap.add_argument("--cpu-only", action="store_true", help="Alias for --mode analytic (Part A only)")
    ap.add_argument("--prior", choices=("auto", "fno", "fvm", "none"), default="auto")
    ap.add_argument("--ckpt-dir", type=Path, default=CHECKPOINTS_DIR)
    ap.add_argument("--backend", choices=("metal", "cpu"), default="metal")
    ap.add_argument("--grad-reps", type=int, default=None)
    ap.add_argument("--fd-reps", type=int, default=None)
    ap.add_argument("--fd-walks", type=int, default=None)
    ap.add_argument(
        "--out",
        type=Path,
        default=EXPERIMENT_DIR / "outputs" / "curvature" / "curvature_verification.json",
    )
    args = ap.parse_args()

    mode = "analytic" if args.cpu_only else args.mode

    print("=== Part A: Analytical 3D Dirichlet Spherical Shell ===", flush=True)
    analytic = run_analytic_shell_benchmark()
    print(f"Reference complex-step dJ/da = {analytic['reference_complex_step']:.10f}")
    print(f"Empirical orders (0.002 -> 0.001): {analytic['orders_0p002_to_0p001']}")
    for row in analytic["rows"]:
        print(
            f"  ell={row['ell']:<7g} | Raw={row['raw']['rel_error_pct']:.4f}% | "
            f"Curv={row['curvature']['rel_error_pct']:.4f}% | "
            f"RichFac={row['richardson_factors']['rel_error_pct']:.4f}%",
            flush=True,
        )

    payload: dict[str, object] = {"mode": mode, "analytic_shell": analytic}
    if mode != "analytic":
        if mode == "quick":
            case_ids: tuple[str, ...] | None = QUICK_CASE_IDS
            grad_reps = 4 if args.grad_reps is None else args.grad_reps
            fd_reps = 4 if args.fd_reps is None else args.fd_reps
            fd_walks = 16 if args.fd_walks is None else args.fd_walks
            fvm_grid = (72, 12, 24)
            label = "Quick 2-Shape (E1, N1)"
        else:
            case_ids = None
            grad_reps = 16 if args.grad_reps is None else args.grad_reps
            fd_reps = 12 if args.fd_reps is None else args.fd_reps
            fd_walks = 64 if args.fd_walks is None else args.fd_walks
            fvm_grid = (108, 18, 36)
            label = "Full 8-Shape (E1-E4, N1-N4)"

        print(f"\n=== Part B: {label} Dirichlet Curvature FD Audit ({args.backend}) ===", flush=True)
        payload["multishape_audit"] = run_multishape_audit(
            case_ids=case_ids,
            grad_reps=grad_reps,
            fd_reps=fd_reps,
            fd_walks=fd_walks,
            fvm_grid=fvm_grid,
            ckpt_dir=args.ckpt_dir,
            prior_mode=args.prior,
            backend=args.backend,
        )
        print("\nAggregate Summary:", json.dumps(payload["multishape_audit"]["aggregate"], indent=2), flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(args.out)
    print(f"Saved: {args.out}", flush=True)


if __name__ == "__main__":
    main()
