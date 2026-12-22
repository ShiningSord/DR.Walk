"""Self-contained verification suite for Suite 6 (Real-Lab KTC 2023 EIT).

Covers:
  1. Native Metal build & Philox4x32-10 bit-exact CPU/GPU parity
  2. Exact homogeneous DiskCEM continuum convergence, symmetry, and gradient lookup
  3. Exact zero-variance Q1 manufactured check & zero bias under corrupted OOD prior
  4. CEM forward & cyclic 3-stream adjoint gradient parity vs central finite differences
  5. Purely convolutional EITOperator & differentiable SurrogateCEM SPD floor autograd
  6. Zenodo 10986692 SHA-256 inventory & manifest check (official archives only)
  7. End-to-end synthetic fallback smoke test
  8. Fig. 14 publication figure render & zero Type-3 font check
  9. Strict AST import decoupling check
"""

from __future__ import annotations

import ast
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch
from scipy import stats
from torch import nn

from drwalk.cv_stats import student_t_ci

from experiments.ktc2023_eit import DATA_SUMMARY_PATH, SUITE_DIR
from experiments.ktc2023_eit.assets.setup_assets import load_manifest
from experiments.ktc2023_eit.backend import (
    PILOT_STREAM,
    MetalCEM,
    MetalEngine,
    active_mask,
    ensure_metal_built,
    fit_beta,
    metal_available,
)
from experiments.ktc2023_eit.ktc_data import (
    DEFAULT_DATA_DIR,
    SALINE_REFERENCE,
    SHA256,
    SURROGATE_SHA256,
    DiskCEM,
    KTCFEM,
    calibrate_saline,
    diagnose_saline_drift,
    has_ktc_data,
    inventory,
    load_target,
    official_modules,
    scoring_function,
)
from experiments.ktc2023_eit.models import (
    EITOperator,
    SurrogateCEM,
    SyntheticCEM,
    circle_phantom,
    dihedral_augment,
    resolve_device,
    synthetic_circles,
    synthetic_patterns,
)
from experiments.ktc2023_eit.render_figures import load_and_verify, render_fig14_recon_gallery
from experiments.ktc2023_eit.run_ktc_eit import main as run_ktc_main


def _require_metal() -> MetalEngine:
    if not metal_available():
        pytest.skip("Apple Metal GPU unavailable in current execution environment")
    return MetalEngine()


@pytest.fixture(scope="module")
def gpu() -> MetalEngine:
    return _require_metal()


# ---------------------------------------------------------------------------
# 1. Metal Build & Philox4x32-10 Parity
# ---------------------------------------------------------------------------


def test_metal_build_and_philox_parity() -> None:
    lib_path = ensure_metal_built()
    assert lib_path.is_file()
    if not metal_available():
        pytest.skip("Apple Metal GPU unavailable for runtime Philox parity check")
    eng = MetalEngine(lib_path)
    assert eng.device.name.startswith("Apple ")
    assert eng.device.threadgroup_memory >= 16384
    assert eng.device.simd_width == 32

    rng = np.random.default_rng(2627)
    counters = rng.integers(0, 2**32, (4096, 6), dtype=np.uint32)
    counters[0] = 0
    counters[-1] = np.iinfo(np.uint32).max
    gpu_words = eng.philox_words(counters, gpu=True)
    cpu_words = eng.philox_words(counters, gpu=False)
    np.testing.assert_array_equal(gpu_words, cpu_words)
    np.testing.assert_array_equal(gpu_words[0], [0x6627E8D5, 0xE169C58D, 0xBC57AC4C, 0x9B00DBD8])


# ---------------------------------------------------------------------------
# 2. Homogeneous DiskCEM Fourier-Galerkin Solver (Pure CPU/SciPy)
# ---------------------------------------------------------------------------


def test_homogeneous_disk_cem_properties_and_lookup() -> None:
    inj, mpat = synthetic_patterns()
    for z in (5e-3, 1e-6):
        disk = DiskCEM(z=z, aliases=120)
        continuum = DiskCEM(z=z, aliases=240).measure(inj, mpat)
        u0 = disk.measure(inj, mpat)
        np.testing.assert_allclose(disk.Y0, disk.Y0.T, atol=1e-14)
        np.testing.assert_allclose(disk.Y0.sum(axis=1), 0.0, atol=1e-14)
        rel_err = np.linalg.norm(u0 - continuum) / np.linalg.norm(continuum)
        assert rel_err < 5e-3

    rng = np.random.default_rng(99)
    radius = 0.94 * rng.random(2048) ** 0.13
    theta = rng.uniform(0, 2 * np.pi, len(radius))
    xy = np.column_stack((radius * np.cos(theta), radius * np.sin(theta)))
    disk = DiskCEM(z=1e-6, aliases=120)
    assert float(np.max(np.abs(disk.gradient_lookup()(xy) - disk.grad_psi0(xy)))) < 1e-5

    varying = DiskCEM(z=1e-4 * np.linspace(0.8, 1.2, 32), aliases=48)
    assert np.linalg.eigvalsh(varying.Y0)[1] > 0
    np.testing.assert_allclose(varying.Y0.sum(axis=0), 0.0, atol=1e-13)


# ---------------------------------------------------------------------------
# 3. Exact Zero-Variance Q1 Control & Unbiasedness Under Corrupted OOD Prior
# ---------------------------------------------------------------------------


def test_exact_q1_zero_variance_and_corrupted_prior_unbiasedness(gpu: MetalEngine) -> None:
    g = 4
    t = np.linspace(-1, 1, g + 1)
    x, y = np.meshgrid(t, t)
    a_minus, a_plus, b, c = coefficients = (0.5, 0.125, 0.25, 0.0625)
    nodes = np.where(x < 0, a_minus, a_plus) * x + b * y + c
    control = np.broadcast_to(nodes[..., None], (g + 1, g + 1, 32))
    sigma = np.where(x[:-1, :-1] < 0, 1.0, 4.0) * np.where(y[:-1, :-1] < 0, 1.0, 2.0)
    points = np.array([[0.125, 0.25], [-0.25, -0.125], [0.0, 0.0]])
    expected = np.where(points[:, 0] < 0, a_minus, a_plus) * points[:, 0] + b * points[:, 1] + c
    projector = np.zeros((len(points), 32))
    projector[:, 0] = 1.0
    settings = dict(walks=4096, streams=4, seed=531, control=control, manufactured=coefficients)

    res_pt = gpu.point_walks(points, sigma, 29.0, projection=projector, **settings)
    point = res_pt.raw[..., 0] - res_pt.raw[..., 1]
    np.testing.assert_allclose(point.mean(axis=(0, 2)), expected, atol=1e-6)
    assert float(np.max(point.std(axis=2))) < 1e-6

    for axis in (0, 1):
        proj_g = np.zeros((2, 2, 32))
        proj_g[:, axis, 0] = 1.0
        res_g = gpu.grad_walks(points[:2], sigma, 29.0, projection=proj_g, **settings)
        samples = res_g.raw[..., 0] - res_g.raw[..., 1]
        expected_grad = np.array([a_plus, a_minus]) if axis == 0 else np.full(2, b)
        np.testing.assert_allclose(samples.mean(axis=(0, 2)), expected_grad, atol=1e-6)
        assert float(samples.std(axis=2).max()) < 1e-6

    # Stiff contact + high contrast (1024x)
    high = np.where(x[:-1, :-1] < 0, 1.0, 1024.0)
    gentle = a_minus / 1024.0
    values = np.where(x < 0, a_minus, gentle) * x + b * y + c
    trial = gpu.point_walks(
        points,
        np.broadcast_to(high, (g, g)),
        145000.0,
        walks=2048,
        seed=286,
        manufactured=(a_minus, gentle, b, c),
        projection=projector,
        control=np.broadcast_to(values[..., None], (g + 1, g + 1, 32)),
    )
    assert trial.stats.truncated_walks == 0
    assert float((trial.raw[..., 0] - trial.raw[..., 1]).std(axis=2).max()) < 1e-6

    # Corrupted OOD prior: centered control expectation must remain 0 within 95% Student-t CI
    a, b2, c2 = 0.5, -0.25, 0.125
    truth = a * x + b2 * y + c2
    bad = -20.0 * truth + 8.0 * (np.cos(5 * x + 3 * y) + np.sin(3 * x - 4 * y))
    bad_ctrl = np.broadcast_to(bad[..., None], (g + 1, g + 1, 32))
    pts2 = np.array([[-0.25, 0.125], [0.375, -0.25]])
    proj2 = np.zeros((2, 32))
    proj2[:, 0] = [0.6, 0.4]
    res_bad = gpu.point_walks(
        pts2,
        np.ones((g, g)),
        29.0,
        control=bad_ctrl,
        projection=proj2,
        walks=4096,
        streams=32,
        seed=9009,
        manufactured=(a, a, b2, c2),
    )
    delta = -res_bad.raw[..., 1].astype(float).mean(axis=2).sum(axis=1)
    _, _, low, high_ci = student_t_ci(delta, alpha=0.05)
    assert float(low) <= 0.0 <= float(high_ci)
    assert res_bad.stats.truncated_walks == 0

    # Cost-gated pilot beta check (drwalk.cv_stats backed)
    rng = np.random.default_rng(1820)
    base = rng.normal(size=(2, 5000))
    pilot = fit_beta(np.stack((base, np.stack((2.0 * base[0], -20.0 * base[1]))), axis=-1), 1.5)
    np.testing.assert_allclose(pilot.beta, [0.5, 0.0])


# ---------------------------------------------------------------------------
# 4. CEM Forward & Cyclic 3-Stream Adjoint Checks
# ---------------------------------------------------------------------------


def test_cem_forward_adjoint_and_pilot_streams(gpu: MetalEngine, monkeypatch: pytest.MonkeyPatch) -> None:
    inj, mpat = synthetic_patterns()
    z = 5e-3
    disk = DiskCEM(z=z)
    fem = SyntheticCEM(disk, refinement=4)
    model = MetalCEM(z=z, injections=inj, mpat=mpat, engine=gpu)

    g = 16
    sigma = np.full((g, g), SALINE_REFERENCE)
    resistive = np.zeros_like(sigma, dtype=bool)
    conductive = resistive.copy()
    resistive[6:8, 4:6] = True
    conductive[9:11, 9:11] = True
    sigma[resistive] *= 0.25
    sigma[conductive] *= 4.0
    theta = np.log(sigma / SALINE_REFERENCE)

    # Forward voltage parity vs interface-aligned 64x64 cut-cell SyntheticCEM (< 1% on dU and Uel)
    u0 = disk.measure(inj, mpat)
    _, fem_du = fem.solve(theta, inj, mpat)
    fem_u = u0 + fem_du

    res_int = model.forward(sigma, order=8, walks=32768, seed=10711, integration="interface")
    assert res_int.stats.truncated_walks == 0
    assert float(np.linalg.norm(res_int.dU - fem_du) / np.linalg.norm(fem_du)) < 0.01

    res_vol = model.forward(sigma, order=2, walks=16384, seed=62593, integration="volume")
    assert res_vol.stats.truncated_walks == 0
    assert float(np.linalg.norm(res_vol.Uel - fem_u) / np.linalg.norm(fem_u)) < 0.01

    # Adjoint gradient parity vs central finite differences on SyntheticCEM
    observed = u0 + 0.5 * fem_du
    parameters = resistive | conductive
    directions = [resistive, conductive]
    delta = 1e-3 * SALINE_REFERENCE

    def loss_for(sig_arr: np.ndarray) -> float:
        th = np.log(sig_arr / SALINE_REFERENCE)
        _, du = fem.solve(th, inj, mpat)
        return 0.5 * float(np.linalg.norm(u0 + du - observed) ** 2)

    fd = np.array([(loss_for(sigma + delta * d) - loss_for(sigma - delta * d)) / (2 * delta) for d in directions])
    adjoint = model.adjoint(sigma, observed, parameter_mask=parameters, walks=16384, order=4, seed=823)
    adj = np.array([adjoint.gradient[d].sum() for d in directions])
    cosine = float(adj @ fd / (np.linalg.norm(adj) * np.linalg.norm(fd)))
    rel_grad_err = float(np.linalg.norm(adj - fd) / np.linalg.norm(fd))
    assert cosine > 0.99
    assert rel_grad_err < 0.06
    assert adjoint.forward.stats.truncated_walks == 0

    # Background scalar derivative exactness
    homogeneous = np.full_like(sigma, SALINE_REFERENCE)
    observed_bg = DiskCEM(SALINE_REFERENCE * 1.15, z).measure(inj, mpat)
    quiet = model.adjoint(homogeneous, observed_bg, parameter_mask=np.zeros_like(parameters), background=True)
    bg_delta = 1e-4 * SALINE_REFERENCE

    def exact_loss(s: float) -> float:
        return 0.5 * float(np.linalg.norm(DiskCEM(s, z).measure(inj, mpat) - observed_bg) ** 2)

    bg_fd = (exact_loss(SALINE_REFERENCE + bg_delta) - exact_loss(SALINE_REFERENCE - bg_delta)) / (2 * bg_delta)
    assert quiet.background_gradient == pytest.approx(bg_fd, rel=2e-5)

    # Calibrated cached pilot stream isolation check
    x = np.linspace(-1, 1, 17)[None, :, None]
    direction = np.where(np.arange(32) % 2 == 0, 0.015, -0.015)
    control = np.broadcast_to(x * direction, (17, 17, 32)).copy()
    dispatches = []
    orig_grad_walks = gpu.grad_walks

    def spy(*args, **kwargs):
        dispatches.append((kwargs.get("first_stream", 0), kwargs.get("streams", 1)))
        return orig_grad_walks(*args, **kwargs)

    monkeypatch.setattr(gpu, "grad_walks", spy)
    settings = {
        "reference": model.reference,
        "parameter_mask": resistive,
        "walks": 64,
        "seed": 79011,
        "order": 2,
        "control": control,
        "cost_ratio": 3.0,
    }
    pilot = model.adjoint(sigma, np.zeros_like(model.reference), beta="pilot", pilot_walks=64, **settings)
    assert dispatches == [(PILOT_STREAM, 1), (0, 3)]
    assert pilot.pilot is not None and pilot.pilot.cost_ratio == 3.0
    dispatches.clear()
    cached = model.adjoint(sigma, np.zeros_like(model.reference), beta=pilot.pilot.beta, **settings)
    assert dispatches == [(0, 3)]
    np.testing.assert_array_equal(cached.gradient, pilot.gradient)


# ---------------------------------------------------------------------------
# 5. Surrogate EITOperator & SurrogateCEM Forward / Autograd
# ---------------------------------------------------------------------------


def test_surrogate_forward_purely_convolutional_and_spd_floor(monkeypatch: pytest.MonkeyPatch) -> None:
    dev = resolve_device("auto")
    torch.manual_seed(1234)
    operator = EITOperator().to(dev).eval().requires_grad_(False)
    assert {type(layer) for layer in list(operator.modules())[1:]} == {
        nn.Conv2d,
        nn.GELU,
        nn.AdaptiveAvgPool2d,
        nn.Sequential,
    }

    # Verify forward pass never calls linear solvers
    def forbid_solver(*args, **kwargs):
        pytest.fail("EITOperator illegally called a numerical linear solver")

    monkeypatch.setattr(torch.linalg, "solve", forbid_solver)
    monkeypatch.setattr(torch.linalg, "solve_ex", forbid_solver)
    theta = torch.zeros((2, 16, 16), device=dev)
    theta[1, 6:9, 8:11] = -1.0
    with torch.inference_mode():
        v = operator(theta)
    assert tuple(v.shape) == (2, 17, 17, 32)
    assert torch.count_nonzero(v[0]).item() == 0
    assert torch.count_nonzero(v[1]).item() > 0
    assert torch.count_nonzero(v[:, ~operator.domain[0, ..., 0]]).item() == 0
    assert float(v.sum(dim=-1).abs().max().item()) < 1e-6

    # Restore torch.linalg.solve_ex and test SurrogateCEM + SPD eigenvalue floor + autograd
    monkeypatch.undo()
    disk = DiskCEM()
    inj, mpat = synthetic_patterns()
    cem = SurrogateCEM(operator, disk, inj, mpat, order=2).to(dev)
    inputs = synthetic_circles(2, seed=71987)
    th = torch.as_tensor(inputs, dtype=torch.float32, device=dev).requires_grad_(True)
    alpha = torch.tensor([1.0, 1.04], device=dev, requires_grad=True)
    loss = cem(th, alpha).square().sum()
    grad_th, grad_a = torch.autograd.grad(loss, (th, alpha))
    assert torch.isfinite(grad_th).all().item() and torch.isfinite(grad_a).all().item()
    with torch.no_grad():
        eps = 0.002
        num = (
            cem((1 + eps) * th, alpha).square().sum() - cem((1 - eps) * th, alpha).square().sum()
        ) / (2 * eps)
        np.testing.assert_allclose(float((grad_th * th).sum().item()), float(num.item()), rtol=0.02, atol=1e-5)

    # Repeated indefinite eigenvalues handled differentiably
    th0 = torch.zeros((1, 16, 16), device=dev, requires_grad=True)
    diagonal = torch.arange(31, device=dev, dtype=torch.float32).clamp_min(1.0) - 2.0

    def indefinite(x, _):
        return torch.diag_embed(diagonal + x[:, 7, 7, None] * (diagonal + 2.0) / 32)

    monkeypatch.setattr(cem, "admittance", indefinite)
    voltages = cem.voltages(th0, cem.operator(th0))
    (g_indef,) = torch.autograd.grad(voltages.square().mean(), th0)
    assert torch.isfinite(voltages).all().item()
    assert torch.isfinite(g_indef).all().item() and float(g_indef[0, 7, 7].abs().item()) > 0.0

    # D4 dihedral symmetry check on SyntheticCEM
    fem = SyntheticCEM(disk)
    f0, _ = fem.solve(inputs[0], inj, mpat)
    orbit, aug = dihedral_augment(inputs[:1], f0[None])
    np.testing.assert_allclose(fem.solve(orbit[3], inj, mpat)[0], aug[3], atol=4e-9, rtol=0.0)


# ---------------------------------------------------------------------------
# 6. Zenodo 10986692 SHA-256 Verifier (Official Archives Only)
# ---------------------------------------------------------------------------


def test_zenodo_manifest_and_inventory_without_external_repo(tmp_path: Path) -> None:
    manifest = load_manifest()
    assert manifest["zenodo_record"] == "10986692"
    assets = manifest["assets"]
    assert set(assets.keys()) == set(SHA256.keys()) | {
        "eit_surrogate_g16.pt",
    }
    for name, expected_sha in SHA256.items():
        assert assets[name]["sha256"] == expected_sha
        assert "zenodo.org/records/10986692" in assets[name]["url"]
    assert assets["eit_surrogate_g16.pt"]["sha256"] == SURROGATE_SHA256

    # Verify inventory() on a clean dir with ONLY the 4 Zenodo archive files (zero git subprocess calls)
    for name in SHA256:
        (tmp_path / name).write_bytes(f"dummy-{name}".encode("utf-8"))
    unverified = inventory(tmp_path, verify=False)
    assert set(unverified.keys()) == set(SHA256.keys())
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        inventory(tmp_path, verify=True)

    # If real KTC 2023 data are staged at DEFAULT_DATA_DIR, verify official FEM & scoring too
    if has_ktc_data(DEFAULT_DATA_DIR):
        assert inventory(DEFAULT_DATA_DIR, verify=True) == SHA256
        train = load_target(1, root=DEFAULT_DATA_DIR)
        _, _, ktc_mod = official_modules(DEFAULT_DATA_DIR)
        reconstructed = np.roll(train.ground_truth, (7, 13), axis=(0, 1))
        assert abs(scoring_function(train.ground_truth, reconstructed) - ktc_mod.scoringFunction(train.ground_truth, reconstructed)) < 1e-12
        assert abs(calibrate_saline(DEFAULT_DATA_DIR) - SALINE_REFERENCE) < 1e-6
        drift = diagnose_saline_drift(4, root=DEFAULT_DATA_DIR)
        assert drift.drift_corr > 0.98 and 0.078 < drift.drift_fraction < 0.088


# ---------------------------------------------------------------------------
# 7. Synthetic Fallback End-to-End Smoke Test
# ---------------------------------------------------------------------------


def test_synthetic_fallback_smoke_run(tmp_path: Path) -> None:
    if not metal_available():
        pytest.skip("Apple Metal GPU unavailable for end-to-end smoke run")
    run_ktc_main(
        [
            "--mode",
            "smoke",
            "--synthetic-fallback",
            "--data-dir",
            str(tmp_path / "empty_data"),
            "--out-dir",
            str(tmp_path / "smoke_out"),
            "--budget",
            "0.35",
        ]
    )
    out_json = tmp_path / "smoke_out" / "ktc2023_smoke_results.json"
    assert out_json.is_file()
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["mode"] == "synthetic_smoke"
    for method in ("pure_neural", "vanilla_diffwos", "fixed_beta1", "diff_reswost"):
        assert method in payload["canonical"]["runs"]
        final = payload["canonical"]["runs"][method][0]["checkpoints"][-1]
        assert np.isfinite(final["fem_active_residual"])
        assert np.isfinite(final["ktc_ssim"])


# ---------------------------------------------------------------------------
# 8. Fig. 14 Publication Figure Render & Zero Type-3 Font Check
# ---------------------------------------------------------------------------


def test_render_fig14_from_locked_summary(tmp_path: Path) -> None:
    assert DATA_SUMMARY_PATH.is_file()
    assert DATA_SUMMARY_PATH.stat().st_size < 1_500_000
    data = load_and_verify(DATA_SUMMARY_PATH, verify_locked=True)
    pdf_path, png_path = render_fig14_recon_gallery(data, out_dir=tmp_path)
    assert pdf_path.is_file() and pdf_path.stat().st_size > 10_000
    assert png_path.is_file() and png_path.stat().st_size > 10_000

    pdffonts = shutil.which("pdffonts")
    if pdffonts is not None:
        out = subprocess.check_output([pdffonts, str(pdf_path)], text=True)
        assert "Type 3" not in out, f"Type-3 font detected in {pdf_path}:\n{out}"


# ---------------------------------------------------------------------------
# 9. Strict AST Import Decoupling Check
# ---------------------------------------------------------------------------


def _imported_modules(py_file: Path) -> set[str]:
    tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
    mods: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                mods.add(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module:
            mods.add(node.module)
    return mods


def test_strict_ast_decoupling() -> None:
    forbidden_prefixes = ("diff_reswost_bench", "drw_palette", "drw_style")
    for py in SUITE_DIR.rglob("*.py"):
        for mod in _imported_modules(py):
            for bad in forbidden_prefixes:
                assert not mod.startswith(bad), f"Forbidden legacy import {mod} in {py}"
            if mod.startswith("experiments."):
                parts = mod.split(".")
                if len(parts) >= 2:
                    assert parts[1] == "ktc2023_eit", f"Cross-experiment import {mod} in {py}"
