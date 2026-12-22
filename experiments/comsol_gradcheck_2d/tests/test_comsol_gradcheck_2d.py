"""Self-contained verification suite for Phase 2 (2D COMSOL Moving-Boundary Gradient Check).

Covers:
  1. C++17 Walkin' Robin build (`libwost2d.dylib` & `libwost2d_blind.dylib`) & 50-digit kernel/geometry parity
  2. Cardinal cubic B-spline analytic derivatives & DCT-II biharmonic Sobolev filter checks
  3. 3-lobe & blind 4-lobe COMSOL P4-FEM reference, frozen manifest, and 1-line blind source isolation
  4. Fast paired 3-lobe & blind 4-lobe smoke walk evaluation (zero negative/overshoot/invalid steps)
  5. Zero-torch Fig. 6a-b publication figure rendering (`fig6a_adj_errors` & `fig6b_robin_curve`)
  6. Strict AST decoupling check (zero cross-experiment imports)
"""

from __future__ import annotations

import ast
import json
from pathlib import Path
import subprocess

import numpy as np
import torch

from experiments.comsol_gradcheck_2d import CPP_DIR, REF_DIR, SUITE_DIR
from experiments.comsol_gradcheck_2d.blind_cavity.verify_blind import (
    verify_blind_all,
    verify_blind_geometry,
    verify_source_isolation,
)
from experiments.comsol_gradcheck_2d.data2d import X, Y, curvature_bound, features, modes as convex_modes, volume
from experiments.comsol_gradcheck_2d.eval_gridreuse import run_smoke
from experiments.comsol_gradcheck_2d.prior import FNO2d
from experiments.comsol_gradcheck_2d.problem import PI, angles, geom_3lobe, geom_4lobe, load, rel, shape, source
from experiments.comsol_gradcheck_2d.render_figures import render_all
from experiments.comsol_gradcheck_2d.spline import evaluate as eval_spline, lift as lift_spline
from experiments.comsol_gradcheck_2d.verify import verify_all, verify_comsol_reference, verify_frozen_manifest
from experiments.comsol_gradcheck_2d.walks import check_kernels, ensure_cpp_built, estimate

REPO_ROOT = Path(__file__).resolve().parents[3]


def test_cpp_libraries_build_and_kernels_accurate() -> None:
    lib3 = ensure_cpp_built(blind=False)
    lib4 = ensure_cpp_built(blind=True)
    assert lib3.is_file() and lib4.is_file()

    k3 = check_kernels(blind=False, n_points=512)
    k4 = check_kernels(blind=True, n_points=512)
    assert k3["max_unsafe_excess"] == 0.0
    assert k4["max_unsafe_excess"] == 0.0
    assert k3["max_G_ratio_vs_50digits"] < 2e-13
    assert k4["radius_max_abs_vs_exhaustive"] < 2e-13


def test_spline_derivatives_and_sobolev_lift() -> None:
    # Polynomial of degree 3 is reproduced exactly by cardinal cubic B-spline with gamma=0
    grid_x = np.linspace(-1.2, 1.2, 97)
    gx, gy = np.meshgrid(grid_x, grid_x)
    poly = 0.3 + 0.5 * gx - 0.7 * gy + 0.4 * gx * gy + 0.2 * gx**2 - 0.3 * gy**2
    coeff = lift_spline(poly, gamma=0.0)

    pts_x = np.array([-0.5, -0.1, 0.25, 0.62])
    pts_y = np.array([-0.4, 0.35, -0.22, 0.51])
    u, ux, uy, op = eval_spline(coeff, pts_x, pts_y, sigma=4.0)

    u_ref = 0.3 + 0.5 * pts_x - 0.7 * pts_y + 0.4 * pts_x * pts_y + 0.2 * pts_x**2 - 0.3 * pts_y**2
    ux_ref = 0.5 + 0.4 * pts_y + 0.4 * pts_x
    uy_ref = -0.7 + 0.4 * pts_x - 0.6 * pts_y
    op_ref = 4.0 * u_ref - (0.4 - 0.6)

    np.testing.assert_allclose(u, u_ref, atol=1e-10)
    np.testing.assert_allclose(ux, ux_ref, atol=1e-8)
    np.testing.assert_allclose(uy, uy_ref, atol=1e-8)
    np.testing.assert_allclose(op, op_ref, atol=1e-6)

    # Positive Sobolev gamma damps high-frequency noise monotonically
    rng = np.random.default_rng(7)
    noisy = poly + 0.05 * rng.standard_normal(poly.shape)
    c0 = lift_spline(noisy, gamma=0.0)
    c16 = lift_spline(noisy, gamma=16.0)
    _, _, _, op0 = eval_spline(c0, pts_x, pts_y, sigma=4.0)
    _, _, _, op16 = eval_spline(c16, pts_x, pts_y, sigma=4.0)
    assert float(np.linalg.norm(op16 - op_ref)) < float(np.linalg.norm(op0 - op_ref))


def test_geometry_and_fno_forward_shape() -> None:
    t = angles(2048)
    for fn in (geom_3lobe, geom_4lobe):
        r, q, H, _, _, tx, ty = fn(t)
        assert float(r.min()) > 0.25 and float(r.max()) < 0.65
        assert float(H.min()) < 0.0 < float(H.max())
        assert abs(float(2.0 * PI * np.mean(H * q)) + 2.0 * PI) < 1e-12
        np.testing.assert_allclose(tx * tx + ty * ty, 1.0, atol=1e-14)

    # Convex training helper check
    assert curvature_bound(np.array([0.35, 0.02, -0.02, 0.01, 0.0])) > 0.02
    r3 = geom_3lobe(angles(512))[0]
    feat = features(r3, source(X, Y), load(angles(128)))
    assert feat.shape == (6, 97, 97) and np.isfinite(feat).all()

    with torch.inference_mode():
        net = FNO2d(width=24, modes=3, layers=4).eval()
        out = net(torch.from_numpy(feat)[None])
        assert tuple(out.shape) == (1, 97, 97) and torch.isfinite(out).all()


def test_frozen_manifest_comsol_and_blind_cavity_verification() -> None:
    digests = verify_frozen_manifest()
    assert len(digests) >= 12
    rep3 = verify_all(n_kernel_points=256)
    assert rep3["all_checks_pass"] is True

    iso = verify_source_isolation()
    assert iso["cpp_only_radius_changed"] is True
    assert iso["java_only_radius_changed"] is True
    geo4 = verify_blind_geometry()
    assert geo4["H_sign_changes"] >= 2

    rep4 = verify_blind_all(n_kernel_points=256)
    assert rep4["all_checks_pass"] is True


def test_smoke_eval_3lobe_and_blind_4lobe(tmp_path: Path) -> None:
    summary = run_smoke(out_dir=tmp_path / "smoke", threads=4)
    assert summary["kernel_3lobe_max_err"] < 2e-13
    assert summary["kernel_4lobe_max_err"] < 2e-13
    # DR.Walk dramatically beats Vanilla WoSt even at tiny smoke walk counts
    assert summary["three_lobe"]["psi_mse_ratio"] > 5.0
    assert summary["three_lobe"]["lam_mse_ratio"] > 5.0
    assert summary["four_lobe"]["psi_mse_ratio"] > 5.0
    assert summary["four_lobe"]["lam_mse_ratio"] > 5.0


def test_render_fig6_zero_torch(tmp_path: Path) -> None:
    paths = render_all(tmp_path / "figs")
    for key in ("fig6a_pdf", "fig6a_png", "fig6b_pdf", "fig6b_png", "preview_png"):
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
                assert parts[1] == "comsol_gradcheck_2d", f"Cross-experiment import: {py} imports {mod}"
            assert not mod.startswith("diff_reswost"), f"Legacy import in {py}: {mod}"
            if py.name == "render_figures.py":
                assert not mod.startswith("torch"), "render_figures.py must not depend on torch"
