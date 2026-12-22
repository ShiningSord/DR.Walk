"""Verification suite for Suite 5: Spot Cow Robin (App. D.3) & DiffWoS/DWoSt Baselines (App. D.4)."""

from __future__ import annotations

import ast
from pathlib import Path
import subprocess

import numpy as np
import pytest

from experiments.spot_cow_and_baselines.spot_robin.adjoint import (
    L4_FACE_RES,
    L4_UREF_PATH,
    compute_l4_step_gradient,
    face_cell_areas,
    load_l4_init_mesh,
    make_l4_gt_scene,
    make_l4_init_scene,
)
from experiments.spot_cow_and_baselines.spot_robin.metal import (
    LBVH as RobinLBVH,
    MetalError,
    ensure_metal_built as ensure_robin_built,
    metal_device_info as robin_device_info,
)
from experiments.spot_cow_and_baselines.spot_robin.render_spot_cow import render_spot_cow_figures
from experiments.spot_cow_and_baselines.spot_robin.run_spot_robin import load_cached_uref
from experiments.spot_cow_and_baselines.spot_robin.scene import (
    DEFAULT_SPOT_ROBIN_OBJ,
    load_obj as load_robin_obj,
    verify_mesh_geometry,
)

from experiments.spot_cow_and_baselines.baselines.render_baselines import build_unified_figure
from experiments.spot_cow_and_baselines.baselines.track1_diffwos.mesh_pipeline import (
    load_spot_gt,
    make_initial_sphere,
)
from experiments.spot_cow_and_baselines.baselines.track1_diffwos.metal import (
    DirichletMetalError,
    ensure_metal_built as ensure_t1_built,
    sd_device_info,
)
from experiments.spot_cow_and_baselines.baselines.track1_diffwos.track1_dirichlet import (
    estimate_diffwos,
    estimate_drwalk_dirichlet,
    load_track1_target,
)
from experiments.spot_cow_and_baselines.baselines.track2_dwost_fish.bem_reference import solve_bem_2d
from experiments.spot_cow_and_baselines.baselines.track2_dwost_fish.engine import (
    ensure_lib_built as ensure_t2_built,
    step_drwalk_mfs_prior,
    step_drwalk_no_prior,
    step_dwost,
)
from experiments.spot_cow_and_baselines.baselines.track2_dwost_fish.fish_geometry import (
    build_fish_3dof,
    ring_probes,
)

SUITE_DIR = Path(__file__).resolve().parent.parent


def _active_robin_backend() -> str:
    try:
        robin_device_info()
        return "metal"
    except MetalError:
        return "cpu"


def _active_t1_backend() -> str:
    try:
        sd_device_info()
        return "metal"
    except DirichletMetalError:
        return "cpu"


def test_native_builds():
    """All three native engines compile cleanly with zero warnings."""
    lib_robin = ensure_robin_built()
    lib_t1 = ensure_t1_built()
    lib_t2 = ensure_t2_built()
    assert lib_robin.exists() and lib_robin.stat().st_size > 0
    assert lib_t1.exists() and lib_t1.stat().st_size > 0
    assert lib_t2.exists() and lib_t2.stat().st_size > 0
    for make_dir in (lib_robin.parent, lib_t1.parent, lib_t2.parent):
        res = subprocess.run(["make", "-C", str(make_dir), "all"], capture_output=True, text=True, check=True)
        assert "warning:" not in res.stderr.lower(), res.stderr


def test_spot_robin_scene_and_smoke_gradient():
    """Spot Robin GT/init meshes pass geometry checks and 1-step L4 joint adjoint is clean."""
    sc_gt = make_l4_gt_scene()
    sc_init = make_l4_init_scene()
    v_gt, f_gt = load_robin_obj(DEFAULT_SPOT_ROBIN_OBJ)
    info = verify_mesh_geometry(v_gt, f_gt, sc_gt)
    assert info["all_checks_pass"], info

    v_init, f_init = load_l4_init_mesh()
    mesh_init = RobinLBVH.build(v_init, f_init)
    u_ref, se_ref, _ = load_cached_uref(L4_UREF_PATH)
    areas_box = face_cell_areas(sc_gt, L4_FACE_RES, L4_FACE_RES)

    backend = _active_robin_backend()
    out = compute_l4_step_gradient(
        sc_init, v_init, f_init, mesh_init, u_ref, se_ref, areas_box,
        use_cv=True,
        walks_box=16, batch_faces=64, walks_scalar=4, walks_tan=4,
        walks_cyl_vol=4, walks_cyl_lat=8, walks_int_lam=8, walks_int_duz=8,
        fvm_grid=(20, 14, 4, 18),
        seed_base=42_000,
        backend=backend,
    )
    assert out["bad_weights"] == 0
    assert np.isfinite(out["g_vert_out"]).all()
    assert np.isfinite(out["g_phys_vec"]).all()
    assert out["g_vert_out"].shape == v_init.shape
    assert out["g_phys_vec"].shape == (6,)
    assert out["loss_unbiased"] > 0.0


def test_track1_diffwos_and_drwalk_smoke():
    """Track 1 DiffWoS, DR.Walk w/o prior, and DR.Walk + FVM prior return finite gradients."""
    backend = _active_t1_backend()
    gt_v, gt_f = load_spot_gt()
    v0, f0 = make_initial_sphere(subdivisions=2, radius=0.145)
    u_ref = load_track1_target(
        SUITE_DIR / "baselines" / "track1_diffwos" / "data" / "dirichlet_target.npz",
        gt_v, gt_f, backend=backend,
    )

    r_dw = estimate_diffwos(v0, f0, u_ref, N_wos=16, ell=0.002, seed=101, backend=backend)
    r_np = estimate_drwalk_dirichlet(
        v0, f0, u_ref, walks_box=16, walks_pri=16, walks_adj=16, Q_surface=128,
        use_fvm_prior=False, seed=102, backend=backend,
    )
    r_pr = estimate_drwalk_dirichlet(
        v0, f0, u_ref, walks_box=16, walks_pri=16, walks_adj=16, Q_surface=128,
        use_fvm_prior=True, fvm_grid_shape=(20, 14, 20), seed=103, backend=backend,
    )
    for res in (r_dw, r_np, r_pr):
        assert res.grad_vertices.shape == v0.shape
        assert np.isfinite(res.grad_vertices).all()
        assert np.linalg.norm(res.grad_vertices) > 0.0
        assert np.isfinite(res.loss_est)


def test_track2_dwost_fish_smoke():
    """Track 2 C++17 engine computes finite gradients for DWoSt, DR.Walk w/o prior, and DR.Walk + Prior."""
    probes = ring_probes(19, 0.80)
    dir_vecs = [(1.0, 0.0)]
    c_tgt = build_fish_3dof(0.0, 0.0, 1.0, n_seg=128)
    u_tgt = solve_bem_2d(c_tgt, dir_vecs[0], n_outer=96).eval_u(probes)[None, :]
    c_init = build_fish_3dof(0.20, 0.20, 0.71, n_seg=96)

    g_dw, info_dw = step_dwost(
        c_init, probes, u_tgt, dir_vecs,
        walks_probe=128, walks_grad=4, walks_d2n=8, walks_pass2=64, seed=201,
        return_cache=True,
    )
    g_np, info_np = step_drwalk_no_prior(
        c_init, probes, u_tgt, dir_vecs,
        walks_probe=128, walks_u=16, walks_lam=16, seed=202,
        return_cache=True,
    )
    g_pr, info_pr = step_drwalk_mfs_prior(
        c_init, probes, u_tgt, dir_vecs,
        n_in=16, n_out=16, walks_probe=128, walks_u=16, walks_lam=16, seed=203,
        return_cache=True,
    )
    for g, info in ((g_dw, info_dw), (g_np, info_np), (g_pr, info_pr)):
        assert g.shape == (3,)
        assert np.isfinite(g).all()
        assert np.linalg.norm(g) > 0.0
        assert "e_hat" in info and np.isfinite(info["e_hat"]).all()
        assert float(0.5 * np.mean(info["e_hat"] ** 2)) > 0.0


def test_render_fig11_and_fig12(tmp_path: Path):
    """Fig. 11a, Fig. 11b, and Fig. 12 render cleanly from locked strict-JSON lightweight data."""
    import json

    metrics_path = SUITE_DIR / "spot_robin" / "data" / "metrics.json"
    def _reject_nan(token: str) -> None:
        raise ValueError(f"Non-standard JSON constant {token!r} in {metrics_path}")

    parsed = json.loads(metrics_path.read_text(encoding="utf-8"), parse_constant=_reject_nan)
    json.dumps(parsed, allow_nan=False)

    out11 = render_spot_cow_figures(out_dir=tmp_path)
    for key in ("fig11a_pdf", "fig11a_png", "fig11b_pdf", "fig11b_png"):
        assert out11[key].exists() and out11[key].stat().st_size > 10_000

    out12 = build_unified_figure(out_dir=tmp_path)
    for key in ("pdf", "png"):
        assert out12[key].exists() and out12[key].stat().st_size > 10_000


def test_strict_ast_decoupling():
    """Zero cross-experiment imports across all Python files in spot_cow_and_baselines."""
    forbidden_roots = {
        "icml_sculpt_3d",
        "v100_heatsink_3d",
        "heat_diffusion_2d",
        "helmholtz_3d",
        "robin_sculpt_3d",
        "spot_baseline_bench",
        "sculpt_3d",
    }
    for py_file in sorted(SUITE_DIR.rglob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    parts = set(alias.name.split("."))
                    assert not (parts & forbidden_roots), f"Forbidden import {alias.name} in {py_file}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                parts = set(node.module.split("."))
                assert not (parts & forbidden_roots), f"Forbidden import from {node.module} in {py_file}"
                if node.module.startswith("experiments.") and not node.module.startswith("experiments.spot_cow_and_baselines"):
                    pytest.fail(f"Cross-experiment import {node.module} in {py_file}")
