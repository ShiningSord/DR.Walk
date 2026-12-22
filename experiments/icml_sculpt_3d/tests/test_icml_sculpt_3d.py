"""Self-contained verification suite for Phase 1 (3D Four-Physics Inverse Sculpting).

Covers:
  1. Native Metal build & kernel smoke (Philox RNG, LBVH containment/SDF, BSpline3D exactness)
  2. Zero-bias estimator hygiene (opposite-fold cross-fitting, beta=0 raw parity, Eq. 19 curvature correction)
  3. Watertight mesh, isotropic remeshing, and LargeSteps + VectorAdam bounded-step invariants
  4. 1-step 4-physics gradient check (batched vs unbatched parity, 3-stream seed isolation, Fast-SDF autograd)
  5. Strict decoupling AST import check (drwalk <-> experiments isolation)
"""

from __future__ import annotations

import ast
import math
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import torch

from drwalk.cv_stats import (
    anytime_valid_stopping,
    catoni_m_estimator,
    empirical_bernstein_ci,
    estimate_beta_pilot,
    fit_beta,
    grad_u_stat,
    gradient_variance,
    kfold_crossfit_control,
    pilot_variance_upper,
    sample_split_cv,
    squared_loss_u_stat,
    student_t_ci,
)
from drwalk.fast_sdf import diff_mesh_sdf_on_grid, mps_lbvh_sdf, pullback_sdf_grad
from drwalk.viz_style import (
    ACCENT_OCHRE,
    INK,
    METHOD_COLORS,
    OUR_BLUE,
    PHYSICS_COLORS,
    apply_drw_style,
    drw_style_context,
    halo_effect,
    save_icml_figure,
)
from drwalk.mesh_opt import (
    LargeSteps,
    VectorAdam,
    count_crossing_triangle_pairs,
    count_dihedral_folds,
    count_self_intersections,
    mesh_topology_stats,
    remesh_isotropic,
    safe_apply_bounded_step,
)
from drwalk.metal import (
    BSpline3D,
    CVWalkTelemetry,
    I3_BC_DIRICHLET,
    I3_BC_NEUMANN,
    I3_BC_ROBIN,
    ICMLProblem,
    LBVH,
    build_scene_lbvhs,
    cross_fit_cv,
    ensure_metal_built,
    eval_box_faces,
    eval_box_faces_cv,
    eval_spline3,
    mesh_contains,
    mesh_signed_distance,
    metal_device_info,
    philox_test,
)
from drwalk.sobolev_lift import lift_spline3d

from experiments.icml_sculpt_3d.adjoint import (
    AdjointSeeds,
    CVPolicy,
    apply_dirichlet_curvature_correction,
    compute_four_physics_gradients,
    compute_four_physics_gradients_batched,
    compute_unbiased_box_loss,
)
from experiments.icml_sculpt_3d.models import (
    Adjoint3DFNO,
    Adjoint3DNet,
    BoxBoundaryEmbedOp,
    CoarseFVMOperator,
    EmptyBoxAdjointOperator,
    Primal3DFNO,
    Primal3DNet,
    cells_to_box_faces_np,
)
from experiments.icml_sculpt_3d.checkpoints.setup_checkpoints import (
    sha256_file,
    verify_checkpoint_sha256,
)
from experiments.icml_sculpt_3d.p_scaling import DATA_DIR as PSCALING_DATA_DIR
from experiments.icml_sculpt_3d.p_scaling.diff_sdf import diff_sdf as pscaling_diff_sdf
from experiments.icml_sculpt_3d.p_scaling.metal import (
    DiffWoSEstimator,
    LBVH as PScalingLBVH,
    ModeBEstimator,
    ensure_metal_built as ensure_pscaling_metal_built,
    metal_device_info as pscaling_metal_device_info,
    philox_test as pscaling_philox_test,
)
from experiments.icml_sculpt_3d.p_scaling.mode_a import profile_mode_a
from experiments.icml_sculpt_3d.p_scaling.models import AdjointOperator3D, PrimalOperator3D
from experiments.icml_sculpt_3d.p_scaling.physics import canonical_sphere, problem as pscaling_problem
from experiments.icml_sculpt_3d.render_figures import render_fig8c_pscaling
from experiments.icml_sculpt_3d.scene import (
    FourPhysicsScene,
    LETTER_NAMES,
    letter_safe_bounds,
    load_gt_meshes,
    load_init_meshes,
    load_mid_state_meshes,
    load_reference_observations,
    make_icosphere,
    verify_mesh_geometry,
)
from experiments.icml_sculpt_3d.verify_curvature import run_analytic_shell_benchmark

REPO_ROOT = Path(__file__).resolve().parents[3]


def _metal_available() -> bool:
    try:
        info = metal_device_info()
        return bool(info)
    except Exception:
        return False


def _active_backend() -> str:
    return "metal" if _metal_available() else "cpu"


# ---------------------------------------------------------------------------
# 1. Metal Build & Kernel Smoke Tests
# ---------------------------------------------------------------------------


def test_metal_dylibs_built_and_philox_parity() -> None:
    lib_metal = ensure_metal_built("metal")
    lib_remesh = ensure_metal_built("remesh")
    assert lib_metal.is_file()
    assert lib_remesh.is_file()

    counters = np.zeros((32, 4), dtype=np.uint32)
    counters[:, 0] = np.arange(32, dtype=np.uint32)
    cpu_vals = philox_test(counters, keys=(42, 1), backend="cpu")
    assert cpu_vals.shape == (32, 4)
    assert cpu_vals.dtype == np.uint32
    if _metal_available():
        gpu_vals = philox_test(counters, keys=(42, 1), backend="metal")
        np.testing.assert_array_equal(gpu_vals, cpu_vals)


def test_lbvh_containment_and_sdf_accuracy() -> None:
    backend = _active_backend()
    verts, faces = make_icosphere(0.055, subdivisions=3, center=(0.0, 0.0, 0.0))
    lv = LBVH.build(verts, faces, bc_type=I3_BC_ROBIN)
    assert lv.n_boundary_edges == 0

    pts = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.02, 0.0, 0.0],
            [0.10, 0.0, 0.0],
            [0.0, 0.08, 0.0],
        ],
        dtype=np.float32,
    )
    ins = mesh_contains(lv, pts, backend=backend)
    assert list(ins.astype(bool)) == [True, True, False, False]

    sdf = mesh_signed_distance(lv, pts, backend=backend)
    assert sdf[0] < -0.050
    assert sdf[1] < -0.030
    assert abs(float(sdf[2]) - (0.10 - 0.055)) < 2e-3
    assert abs(float(sdf[3]) - (0.08 - 0.055)) < 2e-3


def test_bspline3d_linear_polynomial_exactness() -> None:
    backend = _active_backend()
    scene = FourPhysicsScene()
    nx, ny, nz = 16, 8, 12
    xs = np.linspace(scene.box_lo[0], scene.box_hi[0], nx + 1)
    ys = np.linspace(scene.box_lo[1], scene.box_hi[1], ny + 1)
    zs = np.linspace(scene.box_lo[2], scene.box_hi[2], nz + 1)
    zz, yy, xx = np.meshgrid(zs, ys, xs, indexing="ij")
    nodal = 1.5 + 2.0 * xx - 3.0 * yy + 0.75 * zz
    sp = lift_spline3d(nodal, scene, alpha=0.0)
    assert isinstance(sp, BSpline3D)

    rng = np.random.default_rng(7)
    lo = np.array(scene.box_lo) + 0.02
    hi = np.array(scene.box_hi) - 0.02
    q = rng.uniform(lo, hi, size=(32, 3)).astype(np.float32)
    out = eval_spline3(sp, q, backend=backend)
    expected_v = 1.5 + 2.0 * q[:, 0] - 3.0 * q[:, 1] + 0.75 * q[:, 2]
    np.testing.assert_allclose(out[:, 0], expected_v, atol=2e-4)
    np.testing.assert_allclose(out[:, 1], 2.0, atol=5e-3)
    np.testing.assert_allclose(out[:, 2], -3.0, atol=5e-3)
    np.testing.assert_allclose(out[:, 3], 0.75, atol=5e-3)


# ---------------------------------------------------------------------------
# 2. Zero-Bias Estimator & Kernel Hygiene Checks
# ---------------------------------------------------------------------------


def test_cross_fit_uses_opposite_fold_and_beta_zero_parity() -> None:
    backend = _active_backend()
    scene = FourPhysicsScene()
    meshes = load_init_meshes(scene)
    solid_lv, src_lv, lvs = build_scene_lbvhs(scene, meshes)
    op = CoarseFVMOperator(scene, meshes=lvs, grid_shape=(36, 6, 12), solver="cg", backend=backend)
    sp_u, _, _, _ = op.solve_primal(rtol=1e-5)

    prob = ICMLProblem.from_scene(scene, center_shell=True, analytic_neumann=True)
    tel_raw = eval_box_faces(
        prob, 8, solid_mesh=solid_lv, src_mesh=src_lv, seed=9101, stream=0,
        slot_src_mult=3, slot_x_range=scene.source_slot_x_range, backend=backend,
    )
    tel_cv = eval_box_faces_cv(
        prob, 8, solid_mesh=solid_lv, src_mesh=src_lv, spline=sp_u, seed=9101, stream=0,
        slot_src_mult=3, slot_x_range=scene.source_slot_x_range, backend=backend,
    )
    cf0 = cross_fit_cv(tel_cv, fixed_beta=0.0)
    np.testing.assert_allclose(cf0["estimate"], tel_raw.mean, rtol=1e-5, atol=1e-5)

    # Synthetic opposite-fold verification: even queries (0::2) use beta fitted on odd queries (1::2).
    # Layout per query: [sum_y, sum_c, sum_y2, sum_c2, sum_yc, steps, trunc, bad]
    moments = np.zeros((2, 8), dtype=np.float64)
    # Query 0 (even): n=10, mean_y=1.0, mean_c=0.5, cov(y,c) = 0 -> beta_odd = 0
    moments[0, :5] = [10.0, 5.0, 15.0, 4.5, 5.0]
    # Query 1 (odd): n=10, mean_y=2.0, mean_c=0.0, cov(y,c) = (9 - 0)/9 = 1.0, var_c = 1.0 -> beta_even = 1.0
    moments[1, :5] = [20.0, 0.0, 50.0, 9.0, 9.0]
    tel_syn = CVWalkTelemetry(walks=10, moments=moments, elapsed_s=0.0)
    res = cross_fit_cv(tel_syn, beta_max=1.25)
    assert abs(float(res["beta_even"]) - 1.0) < 1e-12
    assert abs(float(res["beta_odd"]) - 0.0) < 1e-12
    # Even query gets beta_even=1.0 -> 1.0 - 1.0 * 0.5 = 0.5; odd query gets beta_odd=0.0 -> 2.0 - 0.0 = 2.0
    np.testing.assert_allclose(res["estimate"], np.array([0.5, 2.0]), atol=1e-12)


def test_dirichlet_curvature_correction_order_and_guard() -> None:
    # Exact 3D exterior screened-Poisson solution on sphere R: u(r) = g * (R/r) * exp(-lam*(r - R))
    R = 0.055
    sigma = 36.0
    lam = math.sqrt(sigma)
    g_d = 1.70
    h_obj = 2.0 / R
    dn_exact = -g_d * (lam + 1.0 / R)

    errs_raw = []
    errs_curv = []
    for ell in (0.004, 0.002, 0.001):
        u_plus = g_d * (R / (R + ell)) * math.exp(-lam * ell)
        dn_fd = np.array([(u_plus - g_d) / ell])
        dn_corr, _, n_g = apply_dirichlet_curvature_correction(
            dn_fd, ell, np.array([h_obj]), sigma=sigma, trace_val=g_d, max_guard=0.25
        )
        assert n_g == 0
        errs_raw.append(abs(float(dn_fd[0]) - dn_exact))
        errs_curv.append(abs(float(dn_corr[0]) - dn_exact))

    assert errs_curv[1] < 0.05 * errs_raw[1]
    # Halving ell should reduce curvature-corrected error by ~4x (O(ell^2))
    assert errs_curv[0] / errs_curv[1] > 3.5

    # Extreme curvature triggers guard fallback cleanly
    dn_in = np.array([-10.0])
    dn_guarded, inv_sc, n_g = apply_dirichlet_curvature_correction(
        dn_in, 0.01, np.array([200.0]), sigma=sigma, trace_val=0.0, max_guard=0.25
    )
    assert n_g == 1
    np.testing.assert_allclose(dn_guarded, dn_in)
    np.testing.assert_allclose(inv_sc, np.array([1.0]))


def test_cv_policy_clean_and_three_stream_seed_isolation() -> None:
    pol = CVPolicy.clean(curvature_correction=True)
    assert pol.center_shell is True
    assert pol.taylor is False
    assert pol.analytic_neumann is True
    assert pol.curvature_correction is True

    with pytest.raises(ValueError):
        AdjointSeeds(residual=(1, 0), adjoint=(1, 0), primal=(2, 2))


# ---------------------------------------------------------------------------
# 3. Watertight Mesh, Remeshing, and Geometry Pipeline Invariants
# ---------------------------------------------------------------------------


def test_canonical_assets_watertight_and_valid() -> None:
    scene = FourPhysicsScene()
    gt = load_gt_meshes(scene)
    init = load_init_meshes(scene)
    mid = load_mid_state_meshes()
    ref = load_reference_observations()

    assert len(ref["u_ref"]) == scene.total_box_cells == 5376
    assert np.isfinite(ref["u_ref"]).all()

    for label, mset in (("gt", gt), ("init", init), ("mid", mid)):
        for L in LETTER_NAMES:
            v, f = mset[L]
            info = verify_mesh_geometry(v, f, scene, min_clearance=0.014)
            assert info["watertight"], f"{label} {L} not watertight"
            assert info["euler"] == 2, f"{label} {L} euler={info['euler']}"
            assert info["outward_oriented"], f"{label} {L} inverted"
            assert info["n_fp32_degenerate"] == 0
            n_cross, _ = count_crossing_triangle_pairs(v, f)
            assert n_cross == 0


def test_isotropic_remesh_and_largesteps_preserve_watertightness() -> None:
    backend = _active_backend()
    scene = FourPhysicsScene()
    v, f = load_init_meshes(scene)["C"]

    v_r, f_r = remesh_isotropic(v, f, target_edge_len=0.020, n_iters=2, relax_weight=0.25)
    tp = mesh_topology_stats(v_r, f_r)
    assert tp["watertight"] and tp["euler"] == 2 and tp["volume"] > 0.0
    assert count_dihedral_folds(v_r, f_r, min_dihedral_dot=-0.85) == 0
    assert count_self_intersections(v_r, f_r, backend=backend) == 0

    ls = LargeSteps(v_r, f_r, lambda_ls=8.0, laplacian="cotangent")
    opt = VectorAdam(v_r.shape, lr=0.01)
    u0 = ls.to_differential(v_r)
    rng = np.random.default_rng(11)
    g_v = rng.normal(0.0, 0.05, size=v_r.shape)
    g_u = ls.gradient_to_differential(g_v)
    v_cand = ls.from_differential(u0 + opt.propose_step(g_u))
    lo, hi = letter_safe_bounds(scene, 1)
    v_new, eff_scale, _ = safe_apply_bounded_step(v_r, f_r, v_cand - v_r, lo, hi, max_disp=0.008, backend=backend)
    assert eff_scale > 0.0
    tp2 = mesh_topology_stats(v_new, f_r)
    assert tp2["watertight"] and tp2["euler"] == 2 and tp2["volume"] > 0.0


# ---------------------------------------------------------------------------
# 4. 1-Step 4-Physics Gradient Check, Operators, & Fast-SDF Autograd
# ---------------------------------------------------------------------------


def test_one_step_four_physics_gradients_and_batched_parity() -> None:
    backend = _active_backend()
    scene = FourPhysicsScene()
    meshes = load_init_meshes(scene)
    ref = load_reference_observations()
    solid_lv, src_lv, lvs = build_scene_lbvhs(scene, meshes)

    op = CoarseFVMOperator(scene, meshes=lvs, grid_shape=(36, 6, 12), solver="cg", backend=backend)
    sp_u, _, _, _ = op.solve_primal(rtol=1e-5)

    seeds = AdjointSeeds((5001, 0), (5002, 1), (5003, 2))
    policy = CVPolicy.clean(curvature_correction=True)
    box = compute_unbiased_box_loss(
        scene, ref["u_ref"], solid_mesh=solid_lv, src_mesh=src_lv,
        walks_box=8, use_cv=True, sp_u=sp_u, seeds=seeds, policy=policy, backend=backend,
    )
    assert np.isfinite(box["loss"]) and box["bad_weights"] == 0
    sp_lam, _, _, _ = op.solve_adjoint(box["e_box"], rtol=1e-5)

    kw = dict(
        meshes=meshes, solid_mesh=solid_lv, src_mesh=src_lv,
        walks_src=4, walks_robin_scalar=4, walks_robin_tan=4,
        walks_neumann_scalar=4, walks_neumann_tan=4, walks_dirichlet=4,
        batch_faces=None, rng=None, use_cv=True, sp_u=sp_u, sp_lam=sp_lam,
        seeds=seeds, policy=policy, backend=backend,
    )
    g_ref = compute_four_physics_gradients(scene, box["e_box"], **kw)
    g_bat = compute_four_physics_gradients_batched(scene, box["e_box"], surface_control=False, **kw)

    for L in LETTER_NAMES:
        gr = g_ref["grads"][L]
        gb = g_bat["grads"][L]
        assert gr.shape == meshes[L][0].shape
        assert np.isfinite(gr).all()
        assert float(np.linalg.norm(gr)) > 0.0
        np.testing.assert_allclose(gb, gr, rtol=1e-6, atol=1e-6)


def test_model_architectures_and_empty_box_operator_smoke() -> None:
    scene = FourPhysicsScene()
    empty_op = EmptyBoxAdjointOperator(scene, grid_shape=(108, 18, 36))
    embed_op = BoxBoundaryEmbedOp(scene, grid_shape=(108, 18, 36))
    e_box = np.ones(scene.total_box_cells, dtype=np.float64) * 0.1
    lam0, _ = empty_op.solve(e_box)
    shell, _ = embed_op.embed(e_box)
    assert lam0.shape == (108, 18, 36) and np.isfinite(lam0).all()
    assert shell.shape == (108, 18, 36) and np.isfinite(shell).all()

    # Check forward shape of small FNO and ResUNet instantiations on CPU
    x = torch.zeros((1, 7, 108, 18, 36), dtype=torch.float32)
    with torch.no_grad():
        y_fno = Primal3DFNO(width=8, modes=(4, 2, 4), n_layers=1, proj_width=16)(x)
        y_afno = Adjoint3DFNO(width=8, modes=(4, 2, 4), n_layers=1, proj_width=16)(x)
        y_res = Primal3DNet(widths=(4, 8, 8, 8), bottleneck_blocks=1)(x)
        y_ares = Adjoint3DNet(widths=(4, 8, 8, 8), bottleneck_blocks=1)(x)
    for y in (y_fno, y_afno, y_res, y_ares):
        assert tuple(y.shape) == (1, 108, 18, 36)
        assert torch.isfinite(y).all()


def test_fast_sdf_autograd_gradient_consistency() -> None:
    verts, faces = make_icosphere(0.055, subdivisions=2, center=(0.0, 0.0, 0.0))
    rng = np.random.default_rng(19)
    pts = rng.uniform(-0.12, 0.12, size=(64, 3)).astype(np.float32)
    weights = rng.normal(size=64).astype(np.float64)

    # Exact FP64 CPU autograd check via finite differences on a random direction
    v_t = torch.tensor(verts, dtype=torch.float64, requires_grad=True)
    phi = diff_mesh_sdf_on_grid(v_t, faces, pts, backend="cpu", check_metal=False)
    loss = torch.sum(phi * torch.tensor(weights, dtype=torch.float64))
    (grad_v,) = torch.autograd.grad(loss, v_t)
    grad_np = grad_v.detach().numpy()

    d = rng.normal(size=verts.shape)
    d /= np.linalg.norm(d)
    eps = 1e-6
    with torch.no_grad():
        lp = float(torch.sum(diff_mesh_sdf_on_grid(torch.tensor(verts + eps * d), faces, pts, backend="cpu", check_metal=False) * torch.tensor(weights)))
        lm = float(torch.sum(diff_mesh_sdf_on_grid(torch.tensor(verts - eps * d), faces, pts, backend="cpu", check_metal=False) * torch.tensor(weights)))
    fd = (lp - lm) / (2.0 * eps)
    ad = float(np.sum(grad_np * d))
    assert abs(fd - ad) / max(abs(fd), 1e-8) < 1e-4

    # If MPS shader compilation is available, verify GPU Fast-SDF matches exact autograd
    if torch.backends.mps.is_available() and hasattr(torch.mps, "compile_shader"):
        pts_mps = torch.tensor(pts, dtype=torch.float32, device="mps")
        phi_m, saved = mps_lbvh_sdf(verts, faces, pts_mps)
        g_mps = pullback_sdf_grad(torch.tensor(weights, dtype=torch.float32, device="mps"), saved).cpu().numpy()
        np.testing.assert_allclose(phi_m.cpu().numpy(), phi.detach().numpy(), atol=2e-4)
        rel_g = float(np.linalg.norm(g_mps - grad_np) / max(np.linalg.norm(grad_np), 1e-8))
        assert rel_g < 1e-3


# ---------------------------------------------------------------------------
# 5. Shared Core Statistical CV Primitives & Unified Style
# ---------------------------------------------------------------------------


def test_cv_stats_kfold_sample_split_catoni_and_ustats() -> None:
    rng = np.random.default_rng(2026)
    s_probes, n_walks = 6, 128
    c = rng.normal(0.0, 1.0, size=(s_probes, n_walks))
    eps = rng.normal(0.0, 0.25, size=(s_probes, n_walks))
    true_mu = np.linspace(0.5, 1.5, s_probes)
    y = true_mu[:, None] + 0.8 * c + eps

    # K-fold cross-fit strictly reduces variance and preserves unbiased mean
    corr_kf, beta_kf = kfold_crossfit_control(y, c, K=8, pooled=False)
    assert corr_kf.shape == y.shape
    assert beta_kf.shape == (s_probes, 8)
    assert np.all((beta_kf >= 0.0) & (beta_kf <= 1.0))
    assert float(corr_kf.var(axis=-1).mean()) < 0.25 * float(y.var(axis=-1).mean())

    corr_pool, beta_pool = kfold_crossfit_control(y, c, K=8, pooled=True)
    assert corr_pool.shape == y.shape
    assert beta_pool.shape == (8,)
    assert float(np.mean(beta_pool)) > 0.6

    # Sample-split CV uses strictly disjoint pilot prefix
    corr_ss, beta_ss = sample_split_cv(y, c, n_pilot=32)
    assert corr_ss.shape == (s_probes, n_walks - 32)
    assert beta_ss.shape == (s_probes,)
    np.testing.assert_allclose(beta_ss, estimate_beta_pilot(y[:, :32], c[:, :32]), atol=1e-12)
    np.testing.assert_allclose(fit_beta(y[:, :32], c[:, :32], pooled=False), beta_ss, atol=1e-6)

    # Catoni M-estimator, Student-t, pilot variance upper, empirical Bernstein, anytime stopping
    x = rng.normal(2.5, 0.5, size=256)
    v0_sq = pilot_variance_upper(x[:64], risk=0.01)
    assert float(v0_sq) > 0.0
    cat_m, cat_r, cat_lo, cat_hi = catoni_m_estimator(x[64:], v0_sq, alpha=0.05)
    assert cat_lo < 2.5 < cat_hi and cat_r > 0.0 and abs(float(cat_m) - 2.5) < 0.25

    t_m, t_r, t_lo, t_hi = student_t_ci(x, alpha=0.05)
    assert t_lo < t_m < t_hi and t_r > 0.0

    xb = rng.uniform(0.0, 1.0, size=256)
    eb_m, eb_r, eb_lo, eb_hi = empirical_bernstein_ci(xb, range_B=1.0, alpha=0.05)
    assert eb_lo < eb_m < eb_hi and eb_r > 0.0

    stop_res = anytime_valid_stopping(
        lambda k: rng.uniform(0.0, 1.0, size=k), range_B=1.0, tolerance=0.25, N_initial=32, N_max=4096
    )
    assert stop_res.reached_tolerance and stop_res.ci_radius <= 0.25

    # U-statistics for squared loss and gradient
    u_ref = np.zeros(s_probes)
    u_hat = np.ones((s_probes, 64)) + rng.normal(0.0, 0.2, size=(s_probes, 64))
    udot = np.ones((s_probes, 64, 3)) * 2.0 + rng.normal(0.0, 0.1, size=(s_probes, 64, 3))
    loss_u = squared_loss_u_stat(u_hat, u_ref)
    assert abs(loss_u - 0.5) < 0.15
    g_u = grad_u_stat(u_hat, udot, u_ref)
    assert g_u.shape == (s_probes, 3)
    gv = gradient_variance(u_hat, udot, u_ref)
    assert np.isfinite(gv) and gv > 0.0


def test_viz_style_exports_and_context() -> None:
    assert METHOD_COLORS["drwalk"] == OUR_BLUE
    assert PHYSICS_COLORS["source"]
    assert len(halo_effect(1.5)) == 1
    assert callable(save_icml_figure)
    with drw_style_context(base_font_size=8.0) as params:
        assert params["pdf.fonttype"] == 42
    apply_drw_style()


# ---------------------------------------------------------------------------
# 6. App. D.1 Analytic Curvature Verification & Fig. 8c p-Scaling Checks
# ---------------------------------------------------------------------------


def test_verify_curvature_analytic_shell_order() -> None:
    res = run_analytic_shell_benchmark()
    rows = res["rows"]
    orders = res["orders_0p002_to_0p001"]
    assert abs(rows[0]["raw"]["rel_error_pct"] - 7.08) < 0.15
    assert rows[0]["curvature"]["rel_error_pct"] < 0.30
    assert orders["raw"] < 1.15
    assert orders["curvature"] > 1.90


def test_pscaling_metal_engine_models_and_fig8c_render(tmp_path: Path) -> None:
    lib_path = ensure_pscaling_metal_built()
    assert lib_path.is_file()

    counters = np.zeros((32, 4), dtype=np.uint32)
    counters[:, 0] = np.arange(32, dtype=np.uint32)
    cpu_p = pscaling_philox_test(counters, keys=(7, 13), backend="cpu")
    assert cpu_p.shape == (32, 4)

    has_metal = False
    try:
        has_metal = bool(pscaling_metal_device_info())
    except Exception:
        has_metal = False
    backend = "metal" if has_metal else "cpu"
    if has_metal:
        gpu_p = pscaling_philox_test(counters, keys=(7, 13), backend="metal")
        np.testing.assert_array_equal(gpu_p, cpu_p)

    # Gradient smoke check on p=126 against locked spot_target.npz & reference_p126.npz
    with np.load(PSCALING_DATA_DIR / "spot_target.npz") as z_tgt:
        target_faces = z_tgt["faces"].astype(np.float32)
    with np.load(PSCALING_DATA_DIR / "reference_p126.npz") as z_ref:
        verts = z_ref["vertices"].astype(np.float64)
        faces = z_ref["faces"].astype(np.int64)
        g_ref = z_ref["gradient"].astype(np.float64)
    assert verts.size == 126
    lv = PScalingLBVH.build(verts, faces)
    assert lv.vertex_count == 42

    prob = pscaling_problem()
    est_mb = ModeBEstimator(
        verts, faces, target_faces, k=prob.k, sigma=prob.sigma, h=prob.h,
        N_box=32, N_pilot_box=0, N_pilot_u=0, N_eval_u=32, N_pilot_lam=0, N_eval_lam=32,
        quadrature_order=1, backend=backend,
    )
    res_mb = est_mb.estimate(seed=101)
    assert res_mb.grad_vertices.shape == verts.shape
    assert np.isfinite(res_mb.grad_vertices).all()
    assert float(np.sum(res_mb.grad_vertices * g_ref)) > 0.0

    est_dw = DiffWoSEstimator(
        verts, faces, target_faces, k=prob.k, sigma=prob.sigma, h=prob.h,
        N_wos=32, backend=backend,
    )
    res_dw = est_dw.estimate(seed=102)
    assert res_dw.grad_vertices.shape == verts.shape
    assert np.isfinite(res_dw.grad_vertices).all()

    # Model forward shape & diff_sdf CPU autograd smoke
    v_canon, f_canon = canonical_sphere(1)
    v_t = torch.tensor(v_canon, dtype=torch.float32, requires_grad=True)
    sdf_grid = pscaling_diff_sdf(v_t, f_canon, size=32)
    assert tuple(sdf_grid.shape) == (32, 32, 32) and torch.isfinite(sdf_grid).all()
    (gv_sdf,) = torch.autograd.grad(sdf_grid.square().mean(), v_t)
    assert gv_sdf.shape == v_t.shape and torch.isfinite(gv_sdf).all() and float(gv_sdf.norm()) > 0.0

    with torch.no_grad():
        p_net = PrimalOperator3D(k=prob.k, sigma=prob.sigma, h=prob.h)
        a_net = AdjointOperator3D(k=prob.k, sigma=prob.sigma, h=prob.h)
        sdf_in = sdf_grid.detach()[None, None]
        vol_p, box_p = p_net.volume_and_faces(sdf_in)
        vol_a = a_net(sdf_in, torch.from_numpy(target_faces[None]))
        assert tuple(vol_p.shape) == (1, 1, 32, 32, 32)
        assert tuple(box_p.shape) == (1, 6, 24, 24)
        assert tuple(vol_a.shape) == (1, 1, 32, 32, 32)
        assert torch.isfinite(vol_p).all() and torch.isfinite(vol_a).all()

    # Render Fig. 8c cleanly from locked pscaling_results.json
    pdf_path, png_path = render_fig8c_pscaling(tmp_path)
    assert pdf_path.is_file() and pdf_path.stat().st_size > 1000
    assert png_path.is_file() and png_path.stat().st_size > 1000


def test_pscaling_mode_a_metal_shader_compile_and_run() -> None:
    if not (torch.backends.mps.is_available() and hasattr(torch.mps, "compile_shader")):
        pytest.skip("Mode-A Metal shader profiling requires Apple Silicon MPS compile_shader")
    ensure_pscaling_metal_built()
    prob = pscaling_problem()
    verts, faces = canonical_sphere(1)
    assert verts.size == 126
    lv = PScalingLBVH.build(verts, faces)
    res = profile_mode_a(prob, verts, faces, lv, walks=4, probes=64, repeats=2)
    assert res["p"] == 126
    assert res["exact_site_channel_evaluations"] > 0
    assert math.isfinite(float(res["projected_time_s"])) and float(res["projected_time_s"]) > 0.0
    for op_name in ("value", "screened_volume_operator", "robin_operator"):
        entry = res["operator_times"][op_name]
        assert entry["observed_sites"] > 0
        assert math.isfinite(float(entry["projected_full_operator_s"])) and float(entry["projected_full_operator_s"]) > 0.0


def test_pscaling_canonical_sphere_ordering_parity() -> None:
    for lvl, p_dim in ((1, 126), (2, 486), (3, 1926), (4, 7686)):
        v, f = canonical_sphere(lvl)
        with np.load(PSCALING_DATA_DIR / f"reference_p{p_dim}.npz") as z:
            np.testing.assert_array_equal(v, z["vertices"].astype(np.float64))
            np.testing.assert_array_equal(f, z["faces"].astype(np.int64))


def test_checkpoint_setup_relative_source_invalid_only_and_sha_check(tmp_path: Path, monkeypatch) -> None:
    # 1. Invalid --only key must exit non-zero
    script = REPO_ROOT / "experiments" / "icml_sculpt_3d" / "checkpoints" / "setup_checkpoints.py"
    proc = subprocess.run(
        [sys.executable, str(script), "--only", "nonexistent_family", "--dest", str(tmp_path / "dst")],
        capture_output=True,
        text=True,
    )
    assert proc.returncode != 0

    # 2. verify_checkpoint_sha256 warns on mismatch and raises when strict=True
    fake = tmp_path / "primal_fno.pt"
    fake.write_bytes(b"corrupted-checkpoint-bytes")
    with pytest.warns(UserWarning, match="SHA-256 mismatch"):
        ok = verify_checkpoint_sha256(fake, canonical_name="primal_fno.pt", strict=False)
    assert ok is False
    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        verify_checkpoint_sha256(fake, canonical_name="primal_fno.pt", strict=True)

    # 3. Relative file path in --local-source must resolve to an absolute symlink target
    src_dir = tmp_path / "rel_src"
    src_dir.mkdir()
    fake_src = src_dir / "custom.pt"
    fake_src.write_bytes(b"mock-weights-payload")
    fake_sha = sha256_file(fake_src)
    dst_dir = tmp_path / "dest_ckpts"
    mock_manifest = {
        "checkpoints": {
            "mock.pt": {
                "family": "mockfam",
                "model_class": "MockNet",
                "sha256": fake_sha,
                "aliases": ["mock.pt", "custom.pt"],
                "url": "https://example.invalid/mock.pt",
            }
        }
    }
    monkeypatch.chdir(tmp_path)
    from experiments.icml_sculpt_3d.checkpoints import setup_checkpoints as sc_mod

    monkeypatch.setattr(sc_mod, "load_manifest", lambda: mock_manifest)
    monkeypatch.setattr(
        sys, "argv", ["setup_checkpoints.py", "--dest", str(dst_dir), "--local-source", "rel_src/custom.pt", "--verify"]
    )
    sc_mod.main()
    linked = dst_dir / "mock.pt"
    assert linked.is_symlink()
    assert linked.readlink().is_absolute()
    assert linked.resolve() == fake_src.resolve()


# ---------------------------------------------------------------------------
# 7. Strict Decoupling AST Import Check
# ---------------------------------------------------------------------------


def _imported_roots(py_file: Path) -> set[str]:
    tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
    mods: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                mods.add(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module:
            mods.add(node.module)
    return mods


def test_strict_decoupling_imports() -> None:
    # 1. drwalk core library must NEVER import from experiments.*
    for py in (REPO_ROOT / "drwalk").rglob("*.py"):
        for mod in _imported_roots(py):
            assert not mod.startswith("experiments"), f"Core library {py} illegally imports {mod}"

    # 2. Each experiment under experiments/<name>/ must NEVER import another experiment
    exp_root = REPO_ROOT / "experiments"
    for exp_dir in exp_root.iterdir():
        if not exp_dir.is_dir() or exp_dir.name.startswith("_"):
            continue
        for py in exp_dir.rglob("*.py"):
            for mod in _imported_roots(py):
                if mod.startswith("experiments."):
                    parts = mod.split(".")
                    if len(parts) >= 2:
                        assert parts[1] == exp_dir.name, (
                            f"Cross-experiment import detected: {py} imports {mod}"
                        )
