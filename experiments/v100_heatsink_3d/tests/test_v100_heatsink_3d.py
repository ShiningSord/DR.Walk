"""Self-contained verification suite for Suite 4 (3D V100 Copper Heatsink Inverse Design).

Covers:
  1. Native Metal build (libheatsink3d_metal.dylib) & spline/LBVH kernel smoke
  2. Exact V100 15-macro 249 W floorplan & Q1 FEM reference sanity
  3. Watertight 15-fin & 15x15-pin parametric CAD meshes + strict copper volume ceiling constraints
  4. 1-step Moving-Robin shape gradient & cross-fit Metal-vs-COMSOL parity smoke check
  5. Publication figure rendering (Fig. 9a, Fig. 9b, Fig. 13)
  6. Strict AST decoupling check (zero cross-experiment imports)
"""

from __future__ import annotations

import ast
import json
from pathlib import Path

import numpy as np

from experiments.v100_heatsink_3d import DATA_DIR, SUITE_DIR
from experiments.v100_heatsink_3d.common import (
    build_obs_symmetry_maps,
    compute_fin_step,
    compute_pin_step,
    symmetrize_fin_params,
    symmetrize_pin_params,
)
from experiments.v100_heatsink_3d.eval_parity import evaluate_design
from experiments.v100_heatsink_3d.fem_oracle import HeatsinkSpec, solve_fem_heatsink
from experiments.v100_heatsink_3d.heatsink_adjoint import BottomObsGrid
from experiments.v100_heatsink_3d.metal import (
    ensure_metal_built,
    metal_device_info,
)
from experiments.v100_heatsink_3d.parametric_fins import (
    FinDesignConfig,
    FinParams,
    build_fin_lbvh,
    compute_fin_geometry,
    project_fin_params,
)
from experiments.v100_heatsink_3d.parametric_pins import (
    PinDesignConfig,
    PinParams,
    build_pin_lbvh,
    compute_pin_geometry,
    project_pin_params,
)
from experiments.v100_heatsink_3d.render_figures import render_all_v100_figures
from experiments.v100_heatsink_3d.v100_floorplan import (
    SPREADER_LX,
    SPREADER_LY,
    get_v100_macros,
    verify_floorplan,
)
from experiments.v100_heatsink_3d.verify_comsol import check_constraints

REPO_ROOT = Path(__file__).resolve().parents[3]


def _active_backend() -> str:
    try:
        return "metal" if bool(metal_device_info()) else "cpu"
    except Exception:
        return "cpu"


# ---------------------------------------------------------------------------
# 1. Native Metal Build & Floorplan Verification
# ---------------------------------------------------------------------------


def test_metal_dylib_built() -> None:
    lib_path = ensure_metal_built()
    assert lib_path.is_file()


def test_v100_floorplan_and_fem_oracle() -> None:
    macros = get_v100_macros(SPREADER_LX, SPREADER_LY)
    assert len(macros) == 15
    info = verify_floorplan(macros, SPREADER_LX, SPREADER_LY)
    assert abs(info["gpu_w"] - 201.0) < 1e-12
    assert abs(info["hbm_w"] - 48.0) < 1e-12
    assert abs(info["total_w"] - 249.0) < 1e-12
    assert abs(info["raster_integrated_w"] - 249.0) < 1e-10

    # Coarse flat 3 mm spreader FEM energy balance smoke check
    spec = HeatsinkSpec(h0=0.003, h_min=0.003, h_max=0.015, lse_tau=2.0)
    sol = solve_fem_heatsink(lambda x, y: np.full_like(x, 0.003), spec, nx=12, ny=12, nz=4, rtol=1e-8)
    assert abs(sol.power_in_w - 249.0) < 1e-6
    assert abs(sol.power_out_w - 249.0) < 1e-3
    assert sol.rel_residual < 1e-7
    m = sol.active_metrics()
    assert 85.0 < m["t_max_c"] < 105.0


# ---------------------------------------------------------------------------
# 2. Watertight Parametric Fin & Pin Meshes + Copper Volume Ceiling Constraints
# ---------------------------------------------------------------------------


def test_parametric_fin_and_pin_watertight_meshes_and_volume_ceiling() -> None:
    # Uniform classical 15-fin FPFHS
    fin_cfg = FinDesignConfig(
        n_fin=15, h_min=0.0030, h_base_max=0.0065, h_max=0.0150, h_fin_min=0.0030,
        w_min=0.0010, w_max=0.0026, g_min=0.0010, g_wall=0.0010,
        my_modes=5, kbx=5, kby=5, ktx=7, kty=7, ny_seg=12, nz_wall=2, n_chan=2, n_crest=1,
    )
    p_fin = symmetrize_fin_params(FinParams.uniform_fpfhs(fin_cfg), fin_cfg)
    g_fin = compute_fin_geometry(p_fin, fin_cfg)
    assert abs(g_fin.volume_cm3 - 21.60) < 1e-3
    assert abs(g_fin.area_ratio - 7.00) < 1e-2
    assert g_fin.min_gap_mm >= 1.0 - 1e-3
    m_fin = build_fin_lbvh(g_fin)
    assert m_fin.interior_tri_count == len(g_fin.faces_int)
    # Interior triangles must have zero open boundary edges (all 3 neighbors valid)
    adj_fin = m_fin.triangles["adjacent"][: m_fin.interior_tri_count]
    assert int(np.sum(adj_fin < 0)) == 0

    # Strict copper volume ceiling projection test
    p_heavy = p_fin.copy()
    p_heavy.w_modes[:, 0] = 0.0022
    p_proj = project_fin_params(p_heavy, fin_cfg, optimize_htop=True, max_volume_cm3=20.40)
    g_proj = compute_fin_geometry(p_proj, fin_cfg)
    assert g_proj.volume_cm3 <= 20.40 + 1e-2
    assert g_proj.min_gap_mm >= 1.0 - 1e-3

    # Uniform classical 15x15 PFHS
    pin_cfg = PinDesignConfig(
        nx_pin=15, ny_pin=15, h_base=0.0030, h_pin_min=0.0050, h_max=0.0150,
        w_min=0.0012, w_max=0.0030, g_min=0.0010, g_wall=0.0010,
        kwx=7, kwy=7, khx=7, khy=7, nz_wall=2,
    )
    p_pin = symmetrize_pin_params(PinParams.uniform_pfhs(pin_cfg), pin_cfg)
    g_pin = compute_pin_geometry(p_pin, pin_cfg)
    assert abs(g_pin.volume_cm3 - 21.60) < 1e-3
    assert abs(g_pin.area_ratio - 7.00) < 1e-2
    m_pin = build_pin_lbvh(g_pin)
    assert m_pin.interior_tri_count == len(g_pin.faces_int)
    adj_pin = m_pin.triangles["adjacent"][: m_pin.interior_tri_count]
    assert int(np.sum(adj_pin < 0)) == 0

    p_pin_heavy = p_pin.copy()
    p_pin_heavy.w_modes[0, 0] = 0.0028
    p_pin_proj = project_pin_params(p_pin_heavy, pin_cfg, max_volume_cm3=21.05)
    g_pin_proj = compute_pin_geometry(p_pin_proj, pin_cfg)
    assert g_pin_proj.volume_cm3 <= 21.05 + 1e-2
    assert g_pin_proj.min_gap_x_mm >= 1.0 - 1e-3
    assert g_pin_proj.min_gap_y_mm >= 1.0 - 1e-3


def test_locked_final_designs_satisfy_all_constraints() -> None:
    chk_fin = check_constraints("fin", DATA_DIR / "drwalk_15fin_final.npz", DATA_DIR / "drwalk_15fin_final.json")
    assert chk_fin["all_ok"] is True
    assert float(chk_fin["vol_cm3"]) <= 21.60
    assert abs(float(chk_fin["vol_cm3"]) - 20.40) < 0.05

    chk_pin = check_constraints("pin", DATA_DIR / "drwalk_15x15pin_final.npz", DATA_DIR / "drwalk_15x15pin_final.json")
    assert chk_pin["all_ok"] is True
    assert float(chk_pin["vol_cm3"]) <= 21.60
    assert abs(float(chk_pin["vol_cm3"]) - 21.05) < 0.05

    # Verify COMSOL Java verifiers are present and non-empty
    assert (SUITE_DIR / "comsol_verify" / "VerifyDRWalkFins.java").stat().st_size > 10_000
    assert (SUITE_DIR / "comsol_verify" / "VerifyDRWalkPins.java").stat().st_size > 10_000


# ---------------------------------------------------------------------------
# 3. 1-Step Moving-Robin Gradient & Parity Smoke Check
# ---------------------------------------------------------------------------


def test_one_step_gradients_and_parity_smoke() -> None:
    backend = _active_backend()
    spec = HeatsinkSpec(h0=0.006, h_min=0.003, h_max=0.015, lse_tau=2.0)
    obs = BottomObsGrid.build(spec, res_x=24, res_y=24)
    obs_sym_maps = build_obs_symmetry_maps(obs)
    prob_kw = dict(flat_radius_bot=0.15, flat_radius_top=0.06, max_steps=32768)

    # 1-step 15-fin Moving-Robin gradient
    fin_cfg = FinDesignConfig(
        n_fin=15, h_min=0.0030, h_base_max=0.0065, h_max=0.0150, h_fin_min=0.0030,
        w_min=0.0010, w_max=0.0026, g_min=0.0010, g_wall=0.0010,
        my_modes=5, kbx=5, kby=5, ktx=5, kty=5, ny_seg=10, nz_wall=2, n_chan=2, n_crest=1,
    )
    p_fin = symmetrize_fin_params(FinParams.uniform_fpfhs(fin_cfg), fin_cfg)
    res_fin = compute_fin_step(
        p_fin, fin_cfg, spec, obs, obs_sym_maps,
        tau_opt=1.25, walks_bot=32, walks_top_adj=16, walks_top_pri=16,
        seeds=(9101, 9102, 9103), problem_kwargs=prob_kw, backend=backend,
    )
    g_fin = res_fin["grad_params"]
    assert np.isfinite(g_fin.c_modes).all()
    assert np.isfinite(g_fin.ht_modes).all()
    assert float(np.linalg.norm(g_fin.ht_modes)) > 0.0
    assert 55.0 < 45.0 + float(res_fin["tmax_k"]) < 72.0

    # 1-step 15x15-pin Moving-Robin gradient
    pin_cfg = PinDesignConfig(
        nx_pin=15, ny_pin=15, h_base=0.0030, h_pin_min=0.0050, h_max=0.0150,
        w_min=0.0012, w_max=0.0030, g_min=0.0010, g_wall=0.0010,
        kwx=5, kwy=5, khx=5, khy=5, nz_wall=2,
    )
    p_pin = symmetrize_pin_params(PinParams.uniform_pfhs(pin_cfg), pin_cfg)
    res_pin = compute_pin_step(
        p_pin, pin_cfg, spec, obs, obs_sym_maps,
        tau_opt=1.25, walks_bot=32, walks_top_adj=16, walks_top_pri=16,
        seeds=(9201, 9202, 9203), problem_kwargs=prob_kw, backend=backend,
    )
    g_pin = res_pin["grad_params"]
    assert np.isfinite(g_pin.cx).all() and np.isfinite(g_pin.h_modes).all()
    assert float(np.linalg.norm(g_pin.h_modes)) > 0.0
    assert 55.0 < 45.0 + float(res_pin["tmax_k"]) < 72.0

    # Fast 64-walk parity smoke check against locked COMSOL 6.2 P2-FEM grids
    comsol_bundle = json.loads((DATA_DIR / "v100_matched_pairs_comsol.json").read_text(encoding="utf-8"))
    comsol_grids = np.load(DATA_DIR / "v100_matched_pairs_comsol.npz")
    par_fin = evaluate_design(
        kind="fin", name="drwalk_15fin_final", comsol_key="drwalk_15fin_matched",
        data_dir=DATA_DIR, comsol_meta=comsol_bundle["drwalk_15fin_matched"],
        comsol_grid=comsol_grids["drwalk_15fin_matched"],
        spec_std=spec, obs=obs, obs_sym_maps=obs_sym_maps, prob_kw=prob_kw,
        walks=64, seed=20261219, backend=backend,
    )
    assert par_fin["bad_weights"] == 0
    assert abs(float(par_fin["metal2048_sym_minus_comsol_tmax_k"])) < 1.5
    assert float(par_fin["var_reduction"]) > 1.0


# ---------------------------------------------------------------------------
# 4. Publication Figure Rendering
# ---------------------------------------------------------------------------


def test_render_v100_figures(tmp_path: Path) -> None:
    out = render_all_v100_figures(tmp_path)
    for stem in ("fig9a_v100_chip", "fig9b_fins_pair", "fig13_pins_pair"):
        pdf_p, png_p = out[stem]
        assert pdf_p.is_file() and pdf_p.stat().st_size > 2000
        assert png_p.is_file() and png_p.stat().st_size > 2000


# ---------------------------------------------------------------------------
# 5. Strict Decoupling AST Import Check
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
    for py in SUITE_DIR.rglob("*.py"):
        for mod in _imported_roots(py):
            if mod.startswith("experiments."):
                parts = mod.split(".")
                assert len(parts) >= 2 and parts[1] == "v100_heatsink_3d", (
                    f"Cross-experiment import detected: {py} imports {mod}"
                )
            assert not mod.startswith("v100_heatsink_3d"), (
                f"Legacy non-package import in {py}: {mod}"
            )
