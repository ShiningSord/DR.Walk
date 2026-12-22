"""Self-contained verification suite for Phase 3 (PDEBench 2D Darcy Benchmark).

Covers:
  1. Native Metal build (`libdrwalk_darcy2d.dylib`) & Philox4x32-10 bit-exact CPU/Metal parity
  2. Multiscale Darcy FVM (direct + Geometric MG-PCG) & continuous WoSt vs. exact analytic solution + zero-variance spline check
  3. Trend-preserving biharmonic Sobolev lift (`BSpline2D` interface continuity, 1000x flux kink, `BSplineGrid2D` Neumann harmonic lift)
  4. Cross-fitted control variates (`drwalk.cv_stats`) & heavy-tail Catoni 95% CI coverage
  5. HINTS Red-Black SOR, damped Jacobi, `ResidualFNO`, `NeuralCorrection`, and HINTS-FCG convergence
  6. End-to-end smoke runner (`run_smoke`) with automatic Metal/CPU detection
  7. Zero-torch/zero-HDF5 Fig. 7a-c publication figure rendering (`fig7a_darcy_debias`, `fig7b_darcy_ewc`, `fig7c_darcy_sobolev`)
  8. Strict AST decoupling check (zero cross-experiment or legacy `diff_reswost` imports)
"""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import torch

from drwalk.cv_stats import catoni_m_estimator_ci, kfold_crossfit_control, student_t_ci

from experiments.pdebench_darcy import SUITE_DIR
from experiments.pdebench_darcy.backend import (
    PreparedDarcyWalks,
    cpu_walks,
    ensure_metal_built,
    grid_geometry,
    heavy_tail_pilot_variance_upper,
    metal_available,
    metal_spline_eval,
    metal_walks,
    philox_words,
)
from experiments.pdebench_darcy.fvm import (
    BlockReadout,
    GeometricMG,
    assemble,
    cell_centers,
    norm,
    solve_direct,
    solve_pcg,
)
from experiments.pdebench_darcy.hints import (
    FCGConfig,
    HintsConfig,
    NeuralCorrection,
    RedBlackSOR,
    damped_jacobi,
    solve_hints,
    solve_hints_fcg,
)
from experiments.pdebench_darcy.models import FNO2d, ResidualFNO, ResidualOperator, UNet2d
from experiments.pdebench_darcy.problems import (
    ALL_DIRICHLET,
    BOTTOM,
    MIXED,
    TOP,
    DarcyGridScene,
    DarcyScene,
    benchmark_scene,
    canonical_reference_design,
    manufactured_scene,
    probe_points,
)
from experiments.pdebench_darcy.render_figures import render_all
from experiments.pdebench_darcy.run_darcy import bootstrap_intervals, run_smoke
from experiments.pdebench_darcy.sobolev_lift import BSpline2D, BSplineGrid2D, lift_prediction, lift_prediction_grid


def _exact_spline(scene: DarcyScene, exact, intervals: int = 16) -> BSpline2D:
    yy, xx = np.indices(scene.a.shape)
    t = np.linspace(0.0, 1.0, intervals + 1)
    x = scene.x[xx][..., None, None] + np.diff(scene.x)[xx][..., None, None] * t
    y = scene.y[yy][..., None, None] + np.diff(scene.y)[yy][..., None, None] * t[:, None]
    pts = np.stack(np.broadcast_arrays(x, y), axis=-1)
    return BSpline2D.from_nodes(scene.x, scene.y, exact(pts, xx[..., None, None], yy[..., None, None]), continuous=True)


def test_metal_dylib_build_and_philox_parity() -> None:
    lib_path = ensure_metal_built()
    assert lib_path.is_file()

    rng = np.random.default_rng(701)
    counters = rng.integers(0, 2**32, (512, 6), dtype=np.uint32)
    counters[0] = 0
    cpu = philox_words(counters, gpu=False)
    np.testing.assert_array_equal(cpu[0], [0x6627E8D5, 0xE169C58D, 0xBC57AC4C, 0x9B00DBD8])
    if metal_available():
        gpu = philox_words(counters, gpu=True)
        np.testing.assert_array_equal(cpu, gpu)


def test_manufactured_fvm_and_continuous_wost_zero_variance() -> None:
    pts = np.vstack((probe_points()[:8], [[0.50, 0.50], [0.50, 0.17], [0.25, 0.0]]))
    use_gpu = metal_available()
    walk_fn = metal_walks if use_gpu else cpu_walks

    for contrast in (4, 100, 1000):
        for mask in (ALL_DIRICHLET, MIXED):
            scene, exact = manufactured_scene(contrast, mask)
            matrix, rhs, stencil = assemble(scene, 128)
            u_dir, r_dir = solve_direct(matrix, rhs)
            assert r_dir < 1e-11
            assert float(np.max(np.abs(BlockReadout.prepare(scene, 128, pts)(u_dir) - exact(pts)))) < 2e-4

            u_pcg, r_pcg, status = solve_pcg(matrix, rhs, GeometricMG(scene, stencil).operator(), stencil=stencil)
            assert status == 0 and r_pcg < 1e-11
            assert float(np.max(np.abs(BlockReadout.prepare(scene, 128, pts)(u_pcg) - exact(pts)))) < 2e-4

            spline = _exact_spline(scene, exact)
            n_w = 512 if use_gpu else 64
            batch = walk_fn(scene, pts, n_w, spline, seed=112)
            assert not np.any(batch.status)
            zero_err = float(np.max(np.abs((batch.Y_base - batch.C_u) - exact(pts)[:, None])))
            assert zero_err < 2e-5

            if use_gpu and contrast == 4 and mask == MIXED:
                c_batch = cpu_walks(scene, pts, 128, spline, seed=112)
                g_batch = metal_walks(scene, pts, 128, spline, seed=112)
                delta = g_batch.Y_base.astype(np.float64) - c_batch.Y_base
                se = delta.std(axis=-1, ddof=1) / np.sqrt(128)
                assert bool(np.all(np.abs(delta.mean(axis=-1)) <= 5.0 * se + 2e-6))


def test_sobolev_lift_continuity_flux_kink_and_neumann_boundary() -> None:
    rng = np.random.default_rng(799)
    s, exact = manufactured_scene(1000, MIXED)
    cx, cy = cell_centers(128)
    clean = exact(np.stack((cx, cy), axis=-1))
    sp = lift_prediction(s, clean + rng.normal(0.0, 4e-4, clean.shape), dirichlet_trace=True, neumann_flux=True)

    # Continuity across interior material edge x = 0.5
    ys = rng.uniform(0.05, 0.95, 16)
    edge_pts = np.column_stack((np.full(16, 0.5), ys))
    left_blocks = [(1, min(3, int(4 * y))) for y in ys]
    right_blocks = [(2, min(3, int(4 * y))) for y in ys]
    val_l = sp.evaluate(edge_pts, left_blocks)
    val_r = sp.evaluate(edge_pts, right_blocks)
    assert float(np.max(np.abs(val_l[:, 0] - val_r[:, 0]))) < 1e-5
    if metal_available():
        ml = metal_spline_eval(s, sp, edge_pts, left_blocks)
        np.testing.assert_allclose(ml, val_l, atol=5e-5)

    # 1000x straight flux kink preservation
    axis = np.array([0.0, 0.5, 1.0])
    kink_scene = DarcyScene(np.array([[1.0, 1000.0]]), axis, np.array([0.0, 1.0]))
    field = 0.02 * (np.minimum(cx, 0.5) + 0.001 * np.maximum(cx - 0.5, 0.0)) + 0.001 * cy * cy
    kink = lift_prediction(kink_scene, field)
    line = np.stack((np.full(15, 0.5), rng.uniform(0.1, 0.9, 15)), axis=-1)
    a_ev = kink.evaluate(line, [(0, 0)] * len(line))
    b_ev = kink.evaluate(line, [(1, 0)] * len(line))
    np.testing.assert_allclose(a_ev[:, 1], 1000.0 * b_ev[:, 1], rtol=0.015, atol=2e-5)

    # Global uniform-grid BSplineGrid2D with mixed Neumann harmonic lift
    a_canon, _, _ = canonical_reference_design()
    sc_mix = benchmark_scene(a_canon, "mixed_neumann")
    mat, rhs, _ = assemble(sc_mix, 64)
    u64, _ = solve_direct(mat, rhs)
    sp_grid = lift_prediction_grid(sc_mix, u64, smooth_length=0.024)
    assert isinstance(sp_grid, BSplineGrid2D) and sp_grid.coefficients.shape == (67, 67)
    node = np.linspace(0.0, 1.0, 65)
    left_wall = np.column_stack((np.zeros(65), node))
    np.testing.assert_allclose(sp_grid.evaluate(left_wall)[:, 0], 0.0, atol=1e-6)
    keep = np.flatnonzero(sc_mix.a[-1, :-1] == sc_mix.a[-1, 1:]) + 1
    roof = np.column_stack((node[keep], np.ones(len(keep))))
    deriv = sp_grid.evaluate(roof)[:, 2]
    np.testing.assert_allclose(deriv * sc_mix.a[-1, keep], 0.25 * np.sin(np.pi * roof[:, 0]), atol=2e-5)

    # Grid geometry acceleration table check
    geom_tbl = grid_geometry(sc_mix)
    assert geom_tbl.n == 64 and geom_tbl.k_box.shape == (64, 64)


def test_crossfit_and_heavy_tail_catoni_coverage() -> None:
    rng = np.random.default_rng(593074)
    for j, (dist, truth) in enumerate((
        (rng.standard_normal, 0.0),
        (lambda sz: rng.standard_t(3, sz), 0.0),
        (lambda sz: rng.pareto(2.5, sz) + 1.0, 2.5 / 1.5),
    )):
        samples, pilot = dist((128, 512)), dist((128, 512))
        var_hi = heavy_tail_pilot_variance_upper(pilot, seed=j)
        assert bool(np.all(var_hi >= pilot.var(axis=-1, ddof=1)))
        lo, hi, _ = bootstrap_intervals(samples, pilot, seed=j)
        assert float(np.mean((lo <= truth) & (truth <= hi))) >= 0.94

    # Anti-correlated control variate clips beta to 0 via drwalk.cv_stats
    y = rng.normal(1.0, 0.5, size=(8, 128))
    c = -(y - 1.0) + rng.normal(0.0, 0.1, size=(8, 128))
    _, beta = kfold_crossfit_control(y, c, K=8, clip_max=150.0)
    np.testing.assert_array_equal(beta, 0.0)


def test_hints_smoother_and_neural_models() -> None:
    a_canon, _, _ = canonical_reference_design()
    scene = benchmark_scene(a_canon, "id_pdebench")
    matrix, rhs, stencil = assemble(scene, 64)

    # Native Red-Black SOR & damped Jacobi
    jac = damped_jacobi(stencil, rhs, np.zeros_like(rhs), 8)
    sor = RedBlackSOR(stencil, 1.5)
    packed = sor.pack(np.zeros_like(rhs))
    sor.sweep(packed, sor.rhs(rhs), 8)
    assert norm(jac) > 0.0 and norm(sor.unpack(packed)) > 0.0

    # Pure SOR convergence with grid-appropriate omega for n=64
    trace_sor = solve_hints(stencil, rhs, None, HintsConfig(omega=1.85), rtol=1e-4, max_sweeps=1000)
    assert trace_sor.relative_residual < 1e-4

    # Official architectures + ResidualFNO + HINTS-FCG convergence with lightweight synthetic ResidualOperator
    with torch.inference_mode():
        fno = FNO2d().eval()
        unet = UNet2d().eval()
        rfno = ResidualFNO().eval()
        x_in = torch.from_numpy(a_canon[None, ..., None]).float()
        grid = torch.zeros((1, 64, 64, 2), dtype=torch.float32)
        assert tuple(fno(x_in, grid).shape) == (1, 64, 64, 1, 1)
        assert tuple(unet(torch.from_numpy(a_canon[None, None]).float()).shape) == (1, 1, 64, 64)
        op = ResidualOperator(
            rfno,
            torch.zeros((1, 4, 1, 1), dtype=torch.float32),
            torch.ones((1, 4, 1, 1), dtype=torch.float32),
            0.01,
            {},
        )
        corr = NeuralCorrection(scene, 64, op)
        trace_fcg = solve_hints_fcg(matrix, stencil, rhs, corr, FCGConfig(2, 2, omega=1.4), rtol=1e-4, maxiter=120)
        assert trace_fcg.relative_residual < 1e-4


def test_smoke_runner_and_render_fig7(tmp_path: Path) -> None:
    backend = "metal" if metal_available() else "cpu"
    res = run_smoke(out_dir=tmp_path / "smoke", backend=backend)
    assert res["philox_reference_verified"] is True
    assert res["manufactured_zero_variance_max_err"] < 2e-5
    assert res["mg_pcg_128_relres"] < 1e-11
    assert (tmp_path / "smoke" / "smoke_summary.json").is_file()

    paths = render_all(tmp_path / "figs", strict_paper_check=True)
    for key in ("fig7a_pdf", "fig7a_png", "fig7b_pdf", "fig7b_png", "fig7c_pdf", "fig7c_png", "preview_png"):
        p = paths[key]
        assert p.is_file() and p.stat().st_size > 1000


def test_strict_decoupling_imports() -> None:
    for py in SUITE_DIR.rglob("*.py"):
        tree = ast.parse(py.read_text(encoding="utf-8"), filename=str(py))
        mods: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    mods.add(alias.name)
            elif isinstance(node, ast.ImportFrom) and node.module:
                mods.add(node.module)
        for mod in mods:
            if mod.startswith("experiments."):
                parts = mod.split(".")
                assert parts[1] == "pdebench_darcy", f"Cross-experiment import: {py} imports {mod}"
            assert not mod.startswith("diff_reswost"), f"Legacy import in {py}: {mod}"
            if py.name == "render_figures.py":
                assert not mod.startswith("torch") and not mod.startswith("h5py"), (
                    f"render_figures.py must not depend on {mod}"
                )
