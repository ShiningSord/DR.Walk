#!/usr/bin/env python3
"""Automated Paper-Parity Auditor for DR.Walk Full 6-Suite Reproduction.

Reads reproduced JSON/NPZ outputs under ``--out-dir`` (default: ``outputs/full_repro``),
compares every freshly reproduced metric against the locked paper values from Sections 5.1-5.4,
Appendices C-E, and Tables 3-10, audits all 22 re-rendered publication PDFs for existence,
non-empty byte size, and zero Type-3 fonts (via ``pdffonts`` when installed), and writes:

  - ``<out-dir>/PAPER_PARITY_REPORT.md``
  - ``<out-dir>/paper_parity_report.json``

Strictly standalone: zero cross-experiment Python imports (reads only JSON/NPZ output files).
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]

# Expected publication PDFs in <out-dir>/figures/ (15 experiment figures + 7 method schematics = 22 PDFs)
EXPECTED_FIGURES: list[tuple[str, str, str]] = [
    ("Suite 1", "Fig. 1 (Teaser)", "fig1_teaser.pdf"),
    ("Suite 1", "Fig. 8(b) (Prior Spectrum)", "fig8b_prior_spectrum.pdf"),
    ("Suite 1", "Fig. 8(c) (3D p-Scaling)", "fig8c_3d_pscaling.pdf"),
    ("Suite 2", "Fig. 6(a) (2D Adjoint Error Maps)", "fig6a_adj_errors.pdf"),
    ("Suite 2", "Fig. 6(b) (2D Moving-Robin Curve)", "fig6b_robin_curve.pdf"),
    ("Suite 3", "Fig. 7(a) (Darcy Physical L2 Debias)", "fig7a_darcy_debias.pdf"),
    ("Suite 3", "Fig. 7(b) (Darcy EWC & Crash Guard)", "fig7b_darcy_ewc.pdf"),
    ("Suite 3", "Fig. 7(c) (Darcy Sobolev ell-Sweep)", "fig7c_darcy_sobolev.pdf"),
    ("Suite 4", "Fig. 9(a) (V100 249 W Chip Stack)", "fig9a_v100_chip.pdf"),
    ("Suite 4", "Fig. 9(b) (V100 Matched 15-Fin Pair)", "fig9b_fins_pair.pdf"),
    ("Suite 4", "Fig. 13 (V100 Matched 15x15-Pin Pair)", "fig13_pins_pair.pdf"),
    ("Suite 5", "Fig. 11(a) (Spot Cow 4-Target Showcase)", "fig11a_spot_cow_showcase.pdf"),
    ("Suite 5", "Fig. 11(b) (Spot Cow Snell Refraction)", "fig11b_spot_cow_refraction.pdf"),
    ("Suite 5", "Fig. 12 (DiffWoS & DWoSt Baselines)", "fig12_baselines.pdf"),
    ("Suite 6", "Fig. 14 (Real-Lab KTC 2023 Gallery)", "fig14_ktc_recon_gallery.pdf"),
    ("Schematics", "Fig. 2(a) (WoSt Schematic)", "fig2a_wost.pdf"),
    ("Schematics", "Fig. 2(b) (Residual CV Schematic)", "fig2b_residual_cv.pdf"),
    ("Schematics", "Fig. 3 (DR.Walk Pipeline)", "fig3_pipeline.pdf"),
    ("Schematics", "Fig. 4(a) (Interface C0 Lift)", "fig3a_interface_c0.pdf"),
    ("Schematics", "Fig. 4(b) (Biharmonic Lift)", "fig3b_biharmonic_lift.pdf"),
    ("Schematics", "Fig. 5(a) (Frozen Load Table)", "fig4a_frozen_load.pdf"),
    ("Schematics", "Fig. 5(b) (Moving-Robin Cancellation)", "fig4b_moving_robin.pdf"),
]


@dataclass
class ParityRow:
    suite: str
    section: str
    metric: str
    paper_str: str
    repro_str: str
    delta_str: str
    status: str  # PASS | WITHIN MC TOL | CHECK | PENDING
    paper_val: Any = None
    repro_val: Any = None
    note: str = ""


def _load_json(path: Path | None) -> dict[str, Any] | None:
    if path is None or not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _get(obj: Any, *keys: Any, default: Any = None) -> Any:
    cur = obj
    for k in keys:
        if cur is None:
            return default
        if isinstance(cur, dict):
            cur = cur.get(k, None)
        elif isinstance(cur, (list, tuple)) and isinstance(k, int) and -len(cur) <= k < len(cur):
            cur = cur[k]
        else:
            return default
    return default if cur is None else cur


def _fmt_val(val: Any, fmt: str) -> str:
    if val is None:
        return "—"
    if isinstance(val, bool):
        return "PASS" if val else "FAIL"
    f = float(val)
    if fmt == "sci2":
        return f"{f:.2e}"
    if fmt == "sci3":
        return f"{f:.3e}"
    if fmt == "pct2":
        return f"{f:.2f}%"
    if fmt == "pct1":
        return f"{f:.1f}%"
    if fmt == "x2":
        return f"{f:.2f}x"
    if fmt == "x1":
        return f"{f:.1f}x"
    if fmt == "x0":
        return f"{f:,.0f}x"
    if fmt == "f4":
        return f"{f:.4f}"
    if fmt == "f3":
        return f"{f:.3f}"
    if fmt == "f2":
        return f"{f:.2f}"
    if fmt == "f1":
        return f"{f:.1f}"
    if fmt == "f5":
        return f"{f:.5f}"
    if fmt == "signed2":
        return f"{f:+.2f}"
    if fmt == "signed2k":
        return f"{f:+.2f} K"
    if fmt == "degc2":
        return f"{f:.2f} C"
    if fmt == "cm3":
        return f"{f:.2f} cm^3"
    if fmt == "mm2":
        return f"{f:.2f} mm"
    if fmt == "ms2":
        return f"{f:.2f} ms"
    if fmt == "ms1":
        return f"{f:.1f} ms"
    if fmt == "s2":
        return f"{f:.2f} s"
    if fmt == "int":
        return f"{int(round(f))}"
    return str(val)


def _eval_num(
    suite: str,
    section: str,
    metric: str,
    paper: float,
    repro: float | None,
    *,
    fmt: str = "f4",
    mode: str = "rel",
    pass_tol: float = 0.05,
    mc_tol: float = 0.25,
    paper_label: str | None = None,
    note: str = "",
) -> ParityRow:
    p_str = paper_label if paper_label is not None else _fmt_val(paper, fmt)
    if repro is None or (isinstance(repro, float) and not math.isfinite(repro)):
        return ParityRow(suite, section, metric, p_str, "—", "—", "PENDING", paper, None, note)

    r = float(repro)
    r_str = _fmt_val(r, fmt)
    diff = r - paper

    if mode == "abs":
        err = abs(diff)
        delta_str = f"{diff:+.4f}" if abs(diff) < 10 else f"{diff:+.2f}"
        if fmt in ("pct1", "pct2"):
            delta_str = f"{diff:+.2f} pp"
        elif fmt in ("degc2", "signed2k"):
            delta_str = f"{diff:+.2f} K"
        elif fmt == "mm2":
            delta_str = f"{diff:+.2f} mm"
        elif fmt == "cm3":
            delta_str = f"{diff:+.2f} cm^3"
        if err <= pass_tol:
            st = "PASS"
        elif err <= mc_tol:
            st = "WITHIN MC TOL"
        else:
            st = "CHECK"
    elif mode == "rel":
        denom = max(abs(paper), 1e-30)
        rel = abs(diff) / denom
        delta_str = f"{100.0 * diff / denom:+.1f}%"
        if rel <= pass_tol:
            st = "PASS"
        elif rel <= mc_tol:
            st = "WITHIN MC TOL"
        else:
            st = "CHECK"
    elif mode == "factor":
        # Symmetric multiplicative ratio max(r/p, p/r)
        if r <= 0.0 or paper <= 0.0:
            ratio = float("inf")
            delta_str = "sign/zero!"
            st = "CHECK"
        else:
            ratio = r / paper
            sym = max(ratio, 1.0 / ratio)
            delta_str = f"{ratio:.2f}x"
            if sym <= pass_tol:
                st = "PASS"
            elif sym <= mc_tol:
                st = "WITHIN MC TOL"
            else:
                st = "CHECK"
    elif mode == "le":
        # Pass if repro <= pass_tol; MC tol if repro <= mc_tol
        delta_str = f"<= {pass_tol:g}"
        if r <= pass_tol:
            st = "PASS"
        elif r <= mc_tol:
            st = "WITHIN MC TOL"
        else:
            st = "CHECK"
    elif mode == "ge":
        delta_str = f">= {pass_tol:g}"
        if r >= pass_tol:
            st = "PASS"
        elif r >= mc_tol:
            st = "WITHIN MC TOL"
        else:
            st = "CHECK"
    elif mode == "abs_le":
        # E.g. |raw4k z| <= 2.5
        delta_str = f"|val|={abs(r):.2f}"
        if abs(r) <= pass_tol:
            st = "PASS"
        elif abs(r) <= mc_tol:
            st = "WITHIN MC TOL"
        else:
            st = "CHECK"
    elif mode == "exact":
        delta_str = f"{diff:+.2e}"
        st = "PASS" if abs(diff) <= pass_tol else "CHECK"
    else:
        raise ValueError(f"Unknown mode: {mode}")

    return ParityRow(suite, section, metric, p_str, r_str, delta_str, st, paper, r, note)


def _eval_bool(
    suite: str,
    section: str,
    metric: str,
    expected: bool,
    repro: bool | None,
    *,
    paper_label: str = "True",
    repro_label: str | None = None,
    note: str = "",
) -> ParityRow:
    if repro is None:
        return ParityRow(suite, section, metric, paper_label, "—", "—", "PENDING", expected, None, note)
    ok = bool(repro) == bool(expected)
    r_str = repro_label if repro_label is not None else ("True" if repro else "False")
    return ParityRow(suite, section, metric, paper_label, r_str, "match" if ok else "mismatch", "PASS" if ok else "CHECK", expected, bool(repro), note)


# =============================================================================
# SUITE 1: 3D Four-Physics Sculpting, Ablation, Curvature, and p-Scaling
# =============================================================================


def audit_suite1(out_dir: Path, *, verify_locked: bool = False) -> list[ParityRow]:
    rows: list[ParityRow] = []
    s = "Suite 1"
    s1_dir = out_dir / "icml_sculpt_3d"

    # 1A. Tab. 3: 16-repeat 9-arm channel split ablation
    abl = _load_json(s1_dir / "ablation" / "channel_ablation_summary.json")
    tab3_specs = [
        ("fixed_quadrature", "000", "joint", "fno_box", "0% Fixed: FNO box-only Joint VR", 1.07, "x2", 1.15, 1.35),
        ("fixed_quadrature", "000", "joint", "fno_primal", "0% Fixed: FNO primal-only Joint VR", 4.50, "x2", 1.20, 1.50),
        ("fixed_quadrature", "000", "joint", "fno_adjoint", "0% Fixed: FNO adjoint-only Joint VR", 4.84, "x2", 1.20, 1.50),
        ("fixed_quadrature", "000", "joint", "fno_fixed", "0% Fixed: FNO Dual (fixed b=1) Joint VR", 304.1, "x1", 1.25, 1.65),
        ("fixed_quadrature", "000", "joint", "fno_dual", "0% Fixed: FNO Dual (DR.Walk) Joint VR", 309.6, "x1", 1.25, 1.65),
        ("fixed_quadrature", "000", "L", "fno_dual", "0% Fixed: FNO Dual Letter L (Neumann) VR", 1259.0, "x0", 1.30, 1.80),
        ("fixed_quadrature", "000", "joint", "unet_dual", "0% Fixed: ResUNet Dual Joint VR", 299.6, "x1", 1.25, 1.65),
        ("fixed_quadrature", "000", "joint", "fvm_dual", "0% Fixed: Coarse FVM Dual Joint VR", 402.1, "x1", 1.25, 1.65),
        ("fixed_quadrature", "050", "joint", "fno_primal", "50% Fixed: FNO primal-only Joint VR", 71.19, "x2", 1.25, 1.65),
        ("fixed_quadrature", "050", "joint", "fno_adjoint", "50% Fixed: FNO adjoint-only Joint VR", 2.65, "x2", 1.20, 1.50),
        ("fixed_quadrature", "050", "joint", "fno_dual", "50% Fixed: FNO Dual (DR.Walk) Joint VR", 402.4, "x1", 1.25, 1.65),
        ("fixed_quadrature", "050", "joint", "unet_dual", "50% Fixed: ResUNet Dual Joint VR", 721.3, "x1", 1.25, 1.65),
        ("fixed_quadrature", "050", "joint", "fvm_dual", "50% Fixed: Coarse FVM Dual Joint VR", 1540.0, "x0", 1.30, 1.80),
        ("resampled_quadrature", "000", "joint", "fno_dual", "0% Resampled: FNO Dual Joint VR", 2.37, "x2", 1.25, 1.60),
        ("resampled_quadrature", "050", "joint", "fno_dual", "50% Resampled: FNO Dual Joint VR", 117.1, "x1", 1.30, 1.75),
    ]
    for proto, tag, blk, arm, label, ref, fmt, ptol, mctol in tab3_specs:
        val = _get(abl, proto, tag, "blocks", blk, arm, "variance_gain")
        rows.append(_eval_num(s, "Tab. 3", label, ref, val, fmt=fmt, mode="factor", pass_tol=ptol, mc_tol=mctol))

    # 1B. Tab. 4: 360 s 6-method benchmark
    e360 = _load_json(s1_dir / "bench_360s" / "eval_results.json")
    models360 = _get(e360, "models")
    tab4_360 = [
        ("pure_fno", "Pure 3D FNO (360s)", 1.19e-3, 0.7618, 6.08, ("fno_mirage_ratio", 26.9)),
        ("pure_resunet", "Pure 3D ResUNet (360s)", 3.42e-4, 0.8331, 4.44, ("resunet_mirage_ratio", 9.22)),
        ("no_prior", "Ours w/o prior (360s)", 1.81e-4, 0.7531, 6.44, None),
        ("drwalk_fno", "DR.Walk + 3D FNO (360s)", 7.41e-6, 0.8810, 3.43, None),
        ("drwalk_resunet", "DR.Walk + ResUNet (360s)", 5.76e-6, 0.8921, 3.18, None),
        ("drwalk_fvm", "DR.Walk + Coarse FVM (360s)", 3.54e-6, 0.8972, 3.12, None),
    ]
    for mkey, label, mse_ref, iou_ref, cd_ref, mirage in tab4_360:
        m = _get(models360, mkey)
        rows.append(_eval_num(s, "Tab. 4 (360s)", f"{label} Blind MSE", mse_ref, _get(m, "true_mse_unbiased"), fmt="sci2", mode="factor", pass_tol=1.50, mc_tol=2.50))
        rows.append(_eval_num(s, "Tab. 4 (360s)", f"{label} IoU_128", iou_ref, _get(m, "iou", "mean"), fmt="f4", mode="abs", pass_tol=0.015, mc_tol=0.030))
        rows.append(_eval_num(s, "Tab. 4 (360s)", f"{label} CD (mm)", cd_ref, _get(m, "chamfer_l1_mm"), fmt="mm2", mode="abs", pass_tol=0.35, mc_tol=0.75))
        if mirage is not None:
            mk, mref = mirage
            rows.append(_eval_num(s, "Tab. 4 (360s)", f"{label} Mirage Ratio", mref, _get(m, mk), fmt="x1", mode="factor", pass_tol=1.40, mc_tol=2.20))
        z_val = _get(m, "raw4k_z") if _get(m, "raw4k_z") is not None else _get(m, "raw_audit_z")
        rows.append(_eval_num(s, "Tab. 4 (360s)", f"{label} raw4k |z| <= 2.5", 0.0, z_val, fmt="signed2", mode="abs_le", pass_tol=2.5, mc_tol=3.0, paper_label="|z| <= 2.5"))
    if models360 is not None and "drwalk_fno" in models360 and "pure_fno" in models360:
        gain_vs_fno = float(models360["pure_fno"]["true_mse_unbiased"]) / max(float(models360["drwalk_fno"]["true_mse_unbiased"]), 1e-15)
        rows.append(_eval_num(s, "Sec. 5.3", "DR.Walk+FNO vs Pure FNO MSE Gain (360s)", 160.0, gain_vs_fno, fmt="x1", mode="ge", pass_tol=100.0, mc_tol=50.0, paper_label="160x"))
    else:
        rows.append(_eval_num(s, "Sec. 5.3", "DR.Walk+FNO vs Pure FNO MSE Gain (360s)", 160.0, None, fmt="x1", paper_label="160x"))
    if models360 is not None:
        all_wt = all(bool(m.get("all_watertight_genus0")) and int(m.get("total_self_intersections", 1)) == 0 for m in models360.values())
        rows.append(_eval_bool(s, "Tab. 4 (360s)", "All 6 final meshes watertight genus-0, 0 SI", True, all_wt))
    else:
        rows.append(_eval_bool(s, "Tab. 4 (360s)", "All 6 final meshes watertight genus-0, 0 SI", True, None))

    # 1C. Tab. 4: 720 s 3-method extended benchmark
    e720 = _load_json(s1_dir / "bench_720s" / "eval_results.json")
    models720 = _get(e720, "models")
    tab4_720 = [
        ("pure_fno", "Pure 3D FNO (720s)", 1.57e-3, 0.7297, 7.01, ("fno_mirage_ratio", 19.3)),
        ("no_prior", "Ours w/o prior (720s)", 7.20e-5, 0.7980, 5.25, None),
        ("drwalk_fno", "DR.Walk + 3D FNO (720s)", 6.94e-6, 0.8857, 3.34, None),
    ]
    for mkey, label, mse_ref, iou_ref, cd_ref, mirage in tab4_720:
        m = _get(models720, mkey)
        rows.append(_eval_num(s, "Tab. 4 (720s)", f"{label} Blind MSE", mse_ref, _get(m, "true_mse_unbiased"), fmt="sci2", mode="factor", pass_tol=1.50, mc_tol=2.50))
        rows.append(_eval_num(s, "Tab. 4 (720s)", f"{label} IoU_128", iou_ref, _get(m, "iou", "mean"), fmt="f4", mode="abs", pass_tol=0.015, mc_tol=0.030))
        rows.append(_eval_num(s, "Tab. 4 (720s)", f"{label} CD (mm)", cd_ref, _get(m, "chamfer_l1_mm"), fmt="mm2", mode="abs", pass_tol=0.35, mc_tol=0.75))
        if mirage is not None:
            mk, mref = mirage
            rows.append(_eval_num(s, "Tab. 4 (720s)", f"{label} Mirage Ratio", mref, _get(m, mk), fmt="x1", mode="factor", pass_tol=1.40, mc_tol=2.20))

    # 1D. App. D.1: Prospective Dirichlet curvature correction
    curv = _load_json(s1_dir / "curvature" / "curvature_verification.json")
    an = _get(curv, "analytic_shell")
    row0 = _get(an, "rows", 0)
    rows.append(_eval_num(s, "App. D.1 Curv", "Analytic shell raw bias (ell=0.002)", 7.08, _get(row0, "raw", "rel_error_pct"), fmt="pct2", mode="abs", pass_tol=0.05, mc_tol=0.10))
    rows.append(_eval_num(s, "App. D.1 Curv", "Analytic shell curv bias (ell=0.002)", 0.25, _get(row0, "curvature", "rel_error_pct"), fmt="pct2", mode="abs", pass_tol=0.05, mc_tol=0.10))
    rows.append(_eval_num(s, "App. D.1 Curv", "Analytic shell empirical order (raw)", 0.96, _get(an, "orders_0p002_to_0p001", "raw"), fmt="f2", mode="abs", pass_tol=0.03, mc_tol=0.05))
    rows.append(_eval_num(s, "App. D.1 Curv", "Analytic shell empirical order (curv)", 2.00, _get(an, "orders_0p002_to_0p001", "curvature"), fmt="f2", mode="abs", pass_tol=0.03, mc_tol=0.05))
    agg = _get(curv, "multishape_audit", "aggregate")
    raw_agg = _get(agg, "native", "common_raw_fd") or _get(agg, "raw", "common_raw_fd")
    rows.append(_eval_num(s, "App. D.1 Curv", "8-shape raw walks wins", 8.0, _get(raw_agg, "wins"), fmt="int", mode="ge", pass_tol=8.0, mc_tol=7.0, paper_label="8/8"))
    rows.append(_eval_num(s, "App. D.1 Curv", "8-shape raw pooled MSE ratio", 2.82, _get(raw_agg, "pooled_mse_ratio"), fmt="x2", mode="factor", pass_tol=1.25, mc_tol=1.60))
    rows.append(_eval_num(s, "App. D.1 Curv", "8-shape FNO wins (raw FD)", 8.0, _get(agg, "fno", "common_raw_fd", "wins"), fmt="int", mode="ge", pass_tol=8.0, mc_tol=7.0, paper_label="8/8"))
    rows.append(_eval_num(s, "App. D.1 Curv", "8-shape FNO pooled MSE ratio (raw FD)", 20.3, _get(agg, "fno", "common_raw_fd", "pooled_mse_ratio"), fmt="x1", mode="factor", pass_tol=1.35, mc_tol=2.00))
    rows.append(_eval_num(s, "App. D.1 Curv", "8-shape FNO pooled MSE ratio (FVM-CV FD)", 101.1, _get(agg, "fno", "common_fvm_cv_fd", "pooled_mse_ratio"), fmt="x1", mode="factor", pass_tol=1.35, mc_tol=2.20))

    # 1E. Fig. 8c: 3D Mode-B p-scaling
    ps_path = s1_dir / "pscaling" / "pscaling_results.json"
    if verify_locked and not ps_path.is_file():
        ps_path = REPO_ROOT / "experiments" / "icml_sculpt_3d" / "p_scaling" / "data" / "pscaling_results.json"
    ps = _load_json(ps_path)
    ps_sum = _get(ps, "summary")
    t_drw_126 = _get(ps, "cases", "1", "fixed_walk_timing", "diff_reswost_mode_b", "median_wall_s")
    t_drw_7686 = _get(ps, "cases", "4", "fixed_walk_timing", "diff_reswost_mode_b", "median_wall_s")
    t_ma_7686 = _get(ps, "cases", "4", "forward_diff_reswost_mode_a", "projected_time_s")
    t_fd_7686 = _get(ps, "cases", "4", "finite_differences", "full_gradient_time_s")
    sp_ma = (t_ma_7686 / t_drw_7686) if (t_ma_7686 and t_drw_7686) else None
    sp_fd = (t_fd_7686 / t_drw_7686) if (t_fd_7686 and t_drw_7686) else None
    rows.append(_eval_num(s, "Fig. 8(c)", "DR.Walk Mode-B wall time p=126", 0.49, t_drw_126, fmt="s2", mode="le", pass_tol=0.60, mc_tol=0.80))
    rows.append(_eval_num(s, "Fig. 8(c)", "DR.Walk Mode-B wall time p=7686", 0.84, t_drw_7686, fmt="s2", mode="le", pass_tol=1.05, mc_tol=1.35))
    rows.append(_eval_num(s, "Fig. 8(c)", "Runtime growth 61x mesh refinement", 1.71, _get(ps_sum, "max_over_min_fixed_time", "diff_reswost_mode_b"), fmt="x2", mode="factor", pass_tol=1.15, mc_tol=1.35))
    rows.append(_eval_num(s, "Fig. 8(c)", "Log-log wall-time slope", 0.129, _get(ps_sum, "wall_time_loglog_slopes", "diff_reswost_mode_b"), fmt="f3", mode="abs", pass_tol=0.03, mc_tol=0.06))
    rows.append(_eval_num(s, "Fig. 8(c)", "Speedup vs Forward Sens. O(p) at p=7686", 46.0, sp_ma, fmt="x1", mode="ge", pass_tol=35.0, mc_tol=25.0))
    rows.append(_eval_num(s, "Fig. 8(c)", "Speedup vs Central FD at p=7686", 3680.0, sp_fd, fmt="x0", mode="ge", pass_tol=2800.0, mc_tol=2000.0))
    rows.append(_eval_bool(s, "Fig. 8(c)", "All 4 resolutions equal-1s MSE wins", True, _get(ps_sum, "all_equal_wall_mse_wins")))
    rows.append(_eval_bool(s, "Fig. 8(c)", "All 4 resolutions projection unbiasedness", True, _get(ps_sum, "all_projection_checks_pass")))

    return rows


# =============================================================================
# SUITE 2: 2D COMSOL Moving-Robin Gradient Verification (Sec. 5.1, App. C.2)
# =============================================================================


def audit_suite2(out_dir: Path, *, verify_locked: bool = False) -> list[ParityRow]:
    rows: list[ParityRow] = []
    s = "Suite 2"
    s2_dir = out_dir / "comsol_gradcheck_2d"
    ref_dir = REPO_ROOT / "experiments" / "comsol_gradcheck_2d" / "references"

    bm3_path = s2_dir / "3lobe_gridreuse_k16" / "benchmark_gridreuse_k16.json"
    ewc_path = s2_dir / "ewc_timing.json"
    bm4_path = s2_dir / "4lobe_gridreuse_k16" / "benchmark_gridreuse_k16.json"
    c3_path = s2_dir / "comsol_3lobe" / "comsol.json"
    c4_path = s2_dir / "comsol_4lobe" / "blind_comsol.json"

    if verify_locked:
        if not bm3_path.is_file():
            bm3_path = ref_dir / "benchmark_gridreuse.json"
        if not ewc_path.is_file():
            ewc_path = ref_dir / "ewc_timing.json"
        if not c3_path.is_file():
            c3_path = ref_dir / "comsol.json"
        if not c4_path.is_file():
            c4_path = ref_dir / "blind_comsol.json"

    bm3 = _load_json(bm3_path)
    ewc = _load_json(ewc_path)
    bm4 = _load_json(bm4_path)
    c3 = _load_json(c3_path)
    c4 = _load_json(c4_path)

    # 3-lobe 16-seed paired stats
    lam3_vr = _get(bm3, "lambda", "mse_ratio")
    psi3_vr = _get(bm3, "psi", "mse_ratio")
    lam3_rms = _get(bm3, "lambda", "DR.Walk", "rms_rel")
    psi3_rms = _get(bm3, "psi", "DR.Walk", "rms_rel")
    trunc_van = _get(bm3, "truncation_bias", "vanilla_psi")
    trunc_drw = _get(bm3, "truncation_bias", "drw_psi_cond_mean")
    rows.append(_eval_num(s, "Sec. 5.1 (3-lobe)", "Adjoint lambda 16-seed MSE VR", 89.6, lam3_vr, fmt="x1", mode="rel", pass_tol=0.05, mc_tol=0.15))
    rows.append(_eval_num(s, "Sec. 5.1 (3-lobe)", "Adjoint lambda DR.Walk RMS error", 1.50, None if lam3_rms is None else 100.0 * lam3_rms, fmt="pct2", mode="abs", pass_tol=0.10, mc_tol=0.25))
    rows.append(_eval_num(s, "Sec. 5.1 (3-lobe)", "Moving-Robin psi 16-seed MSE VR", 39.3, psi3_vr, fmt="x1", mode="rel", pass_tol=0.08, mc_tol=0.20))
    rows.append(_eval_num(s, "Sec. 5.1 (3-lobe)", "Moving-Robin psi DR.Walk RMS error", 2.10, None if psi3_rms is None else 100.0 * psi3_rms, fmt="pct2", mode="abs", pass_tol=0.15, mc_tol=0.35))
    rows.append(_eval_num(s, "App. C.2 (3-lobe)", "Tangential FD truncation (Vanilla -> DR.Walk)", 0.39, None if trunc_drw is None else 100.0 * trunc_drw, fmt="pct2", mode="abs", pass_tol=0.03, mc_tol=0.08, note="" if trunc_van is None else f"Vanilla={100.0*trunc_van:.2f}%"))

    # EWC wall-clock ratio
    ewc_ratio = _get(ewc, "ewc_wall_ratio_online1")
    if ewc_ratio is None:
        ewc_ratio = _get(ewc, "standalone_3lobe_v2b_k16", "ewc_wall_ratio_online1")
    ewc_lam3 = (lam3_vr / ewc_ratio) if (lam3_vr and ewc_ratio) else None
    ewc_psi3 = (psi3_vr / ewc_ratio) if (psi3_vr and ewc_ratio) else None
    rows.append(_eval_num(s, "App. C.2 (EWC)", "Standalone EWC wall overhead ratio", 1.13, ewc_ratio, fmt="x2", mode="rel", pass_tol=0.10, mc_tol=0.22))
    rows.append(_eval_num(s, "App. C.2 (EWC)", "3-lobe standalone EWC (adjoint lambda)", 79.5, ewc_lam3, fmt="x1", mode="rel", pass_tol=0.12, mc_tol=0.25))
    rows.append(_eval_num(s, "App. C.2 (EWC)", "3-lobe standalone EWC (shape psi)", 34.9, ewc_psi3, fmt="x1", mode="rel", pass_tol=0.12, mc_tol=0.25))

    # Blind 4-lobe 16-seed paired stats
    lam4_vr = _get(bm4, "lambda", "mse_ratio")
    psi4_vr = _get(bm4, "psi", "mse_ratio")
    lam4_rms = _get(bm4, "lambda", "DR.Walk", "rms_rel")
    psi4_rms = _get(bm4, "psi", "DR.Walk", "rms_rel")
    rows.append(_eval_num(s, "Sec. 5.1 (4-lobe)", "Blind 4-lobe adjoint lambda MSE VR", 82.5, lam4_vr, fmt="x1", mode="rel", pass_tol=0.08, mc_tol=0.20))
    rows.append(_eval_num(s, "Sec. 5.1 (4-lobe)", "Blind 4-lobe adjoint DR.Walk RMS", 1.60, None if lam4_rms is None else 100.0 * lam4_rms, fmt="pct2", mode="abs", pass_tol=0.12, mc_tol=0.30))
    rows.append(_eval_num(s, "Sec. 5.1 (4-lobe)", "Blind 4-lobe shape psi MSE VR", 33.3, psi4_vr, fmt="x1", mode="rel", pass_tol=0.10, mc_tol=0.25))
    rows.append(_eval_num(s, "Sec. 5.1 (4-lobe)", "Blind 4-lobe shape DR.Walk RMS", 2.30, None if psi4_rms is None else 100.0 * psi4_rms, fmt="pct2", mode="abs", pass_tol=0.15, mc_tol=0.35))

    # Independent COMSOL 6.2 P4-FEM verification (3-lobe & 4-lobe)
    rows.append(_eval_num(s, "App. C.2 COMSOL", "3-lobe COMSOL P4 13-dir shape FD rel err", 1.86e-6, _get(c3, "max_shape_rel", "0.001"), fmt="sci2", mode="le", pass_tol=5e-6, mc_tol=2e-5, paper_label="1.86e-6"))
    rows.append(_eval_num(s, "App. C.2 COMSOL", "3-lobe COMSOL P4 3-dir source FD rel err", 1.85e-9, _get(c3, "max_source_rel"), fmt="sci2", mode="le", pass_tol=1e-8, mc_tol=1e-7, paper_label="1.85e-9"))
    om3 = _get(c3, "omission_rel")
    rows.append(_eval_num(s, "App. C.2 COMSOL", "3-lobe tangential coupling norm share", 71.0, None if om3 is None else 100.0 * om3, fmt="pct1", mode="abs", pass_tol=0.2, mc_tol=0.5))
    rows.append(_eval_num(s, "App. C.2 COMSOL", "4-lobe COMSOL P4 13-dir shape FD rel err", 8.11e-6, _get(c4, "max_shape_rel", "0.001"), fmt="sci2", mode="le", pass_tol=2e-5, mc_tol=5e-5, paper_label="8.11e-6"))
    rows.append(_eval_num(s, "App. C.2 COMSOL", "4-lobe COMSOL P4 3-dir source FD rel err", 3.28e-7, _get(c4, "max_source_rel"), fmt="sci2", mode="le", pass_tol=1e-6, mc_tol=5e-6, paper_label="3.28e-7"))

    return rows


# =============================================================================
# SUITE 3: PDEBench 2D Darcy Ablations (Sec. 5.2, Fig. 7, App. E.1, Tabs. 7-8)
# =============================================================================


def audit_suite3(out_dir: Path, *, verify_locked: bool = False) -> list[ParityRow]:
    rows: list[ParityRow] = []
    s = "Suite 3"
    d_path = out_dir / "pdebench_darcy" / "darcy_full_results.json"
    if verify_locked and not d_path.is_file():
        d_path = REPO_ROOT / "experiments" / "pdebench_darcy" / "references" / "darcy_summary.json"
    d = _load_json(d_path)

    # Sec. 5.2 / Fig. 7a: Pure vs DR.Walk relative L2 errors & 627x error drop
    b1 = _get(d, "B1")
    err_specs = [
        ("id_pdebench", "unet", "ID 10x U-Net Pure L2", 8.56, "ID 10x U-Net DR.Walk L2", 0.23),
        ("id_pdebench", "fno", "ID 10x FNO Pure L2", 14.36, "ID 10x FNO DR.Walk L2", 0.24),
        ("inhomogeneous_source", "unet", "Spatial OOD U-Net Pure L2", 66.34, "Spatial OOD U-Net DR.Walk L2", 0.53),
        ("contrast_1000", "unet", "1000x Contrast U-Net Pure L2", 270.50, "1000x Contrast U-Net DR.Walk L2", 0.43),
        ("contrast_1000", "fno", "1000x Contrast FNO Pure L2", 113.09, "1000x Contrast FNO DR.Walk L2", 0.43),
        ("mixed_neumann", "unet", "Mixed Neumann U-Net Pure L2", 58.61, "Mixed Neumann U-Net DR.Walk L2", 0.32),
    ]
    for reg, mod, plbl, pref, dlbl, dref in err_specs:
        pv = _get(b1, reg, "pure", mod, "relative_l2")
        dv = _get(b1, reg, "cross_instance_mc", f"adaptive_{mod}", "relative_l2")
        rows.append(_eval_num(s, "Sec. 5.2 / Fig. 7a", plbl, pref, None if pv is None else 100.0 * pv, fmt="pct2", mode="rel", pass_tol=0.02, mc_tol=0.05))
        rows.append(_eval_num(s, "Sec. 5.2 / Fig. 7a", dlbl, dref, None if dv is None else 100.0 * dv, fmt="pct2", mode="abs", pass_tol=0.05, mc_tol=0.15))

    p_1000_u = _get(b1, "contrast_1000", "pure", "unet", "relative_l2")
    d_1000_u = _get(b1, "contrast_1000", "cross_instance_mc", "adaptive_unet", "relative_l2")
    drop_1000 = (p_1000_u / d_1000_u) if (p_1000_u and d_1000_u) else None
    rows.append(_eval_num(s, "Sec. 5.2 / Fig. 7a", "1000x Contrast U-Net L2 error drop", 627.0, drop_1000, fmt="x0", mode="ge", pass_tol=450.0, mc_tol=300.0, paper_label="627x"))

    # Fig. 7c: Sobolev ell* selection & peak median VR
    sob = _get(d, "sobolev")
    ell_u = _get(sob, "smooth_length_by_model", "unet")
    ell_f = _get(sob, "smooth_length_by_model", "fno")
    cal_u = _get(sob, "independent_ID_calibration", "unet", str(ell_u)) if ell_u is not None else None
    cal_f = _get(sob, "independent_ID_calibration", "fno", str(ell_f)) if ell_f is not None else None
    med_u = sorted(cal_u)[len(cal_u) // 2] if isinstance(cal_u, list) and cal_u else None
    med_f = sorted(cal_f)[len(cal_f) // 2] if isinstance(cal_f, list) and cal_f else None
    if isinstance(cal_u, list) and len(cal_u) % 2 == 0 and cal_u:
        su = sorted(cal_u)
        med_u = 0.5 * (su[len(su) // 2 - 1] + su[len(su) // 2])
    if isinstance(cal_f, list) and len(cal_f) % 2 == 0 and cal_f:
        sf = sorted(cal_f)
        med_f = 0.5 * (sf[len(sf) // 2 - 1] + sf[len(sf) // 2])
    rows.append(_eval_num(s, "Fig. 7(c)", "Sobolev optimal ell* (U-Net)", 0.024, ell_u, fmt="f3", mode="abs", pass_tol=0.003, mc_tol=0.006))
    rows.append(_eval_num(s, "Fig. 7(c)", "Sobolev optimal ell* (FNO)", 0.024, ell_f, fmt="f3", mode="abs", pass_tol=0.003, mc_tol=0.006))
    rows.append(_eval_num(s, "Fig. 7(c)", "Peak Sobolev median VR (U-Net)", 4.11, med_u, fmt="x2", mode="rel", pass_tol=0.10, mc_tol=0.22))
    rows.append(_eval_num(s, "Fig. 7(c)", "Peak Sobolev median VR (FNO)", 3.32, med_f, fmt="x2", mode="rel", pass_tol=0.10, mc_tol=0.22))

    # Tab. 7: B1 EWC, Catoni HW, Catoni 95% coverage across all 4 regimes x 2 models
    tab7_specs = [
        ("id_pdebench", "unet", "ID 10x (U-Net)", 2.91, 3.07, 0.53, 100.0),
        ("id_pdebench", "fno", "ID 10x (FNO)", 2.53, 2.66, 0.57, 99.9),
        ("inhomogeneous_source", "unet", "Spatial OOD (U-Net)", 1.09, 1.24, 0.86, 100.0),
        ("inhomogeneous_source", "fno", "Spatial OOD (FNO)", 1.08, 1.20, 0.87, 100.0),
        ("contrast_1000", "unet", "1000x Contrast (U-Net)", 0.078, 0.95, 1.01, 99.8),
        ("contrast_1000", "fno", "1000x Contrast (FNO)", 0.439, 0.95, 1.01, 99.8),
        ("mixed_neumann", "unet", "Mixed Neumann (U-Net)", 1.14, 1.70, 0.72, 100.0),
        ("mixed_neumann", "fno", "Mixed Neumann (FNO)", 1.19, 1.73, 0.70, 100.0),
    ]
    for reg, mod, lbl, fix_ewc, drw_ewc, hw_ref, cov_ref in tab7_specs:
        cm = _get(b1, reg, "cross_instance_mc")
        rows.append(_eval_num(s, "Tab. 7 (B1)", f"{lbl} Fixed b=1 EWC", fix_ewc, _get(cm, f"fixed_{mod}", "equal_wall_clock_speedup"), fmt="x2", mode="factor", pass_tol=1.18, mc_tol=1.40))
        rows.append(_eval_num(s, "Tab. 7 (B1)", f"{lbl} DR.Walk EWC", drw_ewc, _get(cm, f"adaptive_{mod}", "equal_wall_clock_speedup"), fmt="x2", mode="factor", pass_tol=1.18, mc_tol=1.40))
        rows.append(_eval_num(s, "Tab. 7 (B1)", f"{lbl} Catoni HW ratio", hw_ref, _get(cm, f"adaptive_{mod}", "catoni_half_width_ratio_vs_vanilla"), fmt="x2", mode="abs", pass_tol=0.05, mc_tol=0.12))
        cov_v = _get(cm, f"adaptive_{mod}", "catoni_coverage95")
        rows.append(_eval_num(s, "Tab. 7 (B1)", f"{lbl} Catoni 95% Cov.", cov_ref, None if cov_v is None else 100.0 * cov_v, fmt="pct1", mode="ge", pass_tol=95.0, mc_tol=93.0, paper_label=f"{cov_ref:.1f}%"))

    # Tab. 8: B2 512^2 at 1% tolerance (query_counts index: q=1->0, q=16->2, q=64->3; tol 0.01 -> index 2)
    b2_512 = _get(d, "B2", "512")
    def _b2_grid_ms(solver: str, q_val: int) -> float | None:
        qs = _get(b2_512, "query_counts")
        tols = _get(b2_512, "relative_tolerances")
        if not qs or not tols or q_val not in qs or 0.01 not in tols:
            return None
        qi = qs.index(q_val)
        ti = tols.index(0.01)
        v = _get(b2_512, "grid_solvers", solver, "end_to_end", qi, ti)
        return None if v is None else 1000.0 * float(v)

    def _b2_reswost_ms(model: str, q_val: int) -> float | None:
        qs = _get(b2_512, "query_counts")
        tols = _get(b2_512, "relative_tolerances")
        if not qs or not tols or q_val not in qs or 0.01 not in tols:
            return None
        qi = qs.index(q_val)
        ti = tols.index(0.01)
        cell = _get(b2_512, "reswost", model, qi, ti)
        if not isinstance(cell, dict):
            return None
        sec = cell.get("end_to_end_seconds", cell.get("total_seconds", cell.get("phase_seconds")))
        return None if sec is None else 1000.0 * float(sec)

    b2_specs = [
        ("512^2 MG-PCG (q=1)", 13.88, _b2_grid_ms("mg_pcg", 1)),
        ("512^2 Optimal SOR (q=16)", 406.2, _b2_grid_ms("optimal_sor", 16)),
        ("512^2 HINTS-FCG (q=16)", 110.7, _b2_grid_ms("hints_fcg", 16)),
        ("512^2 Direct Sparse LU (q=1)", 680.6, _b2_grid_ms("direct", 1)),
        ("512^2 DR.Walk + U-Net eval-only (q=1)", 14.8, _b2_reswost_ms("unet", 1)),
        ("512^2 DR.Walk + U-Net eval-only (q=16)", 46.3, _b2_reswost_ms("unet", 16)),
        ("512^2 DR.Walk + FNO eval-only (q=1)", 15.1, _b2_reswost_ms("fno", 1)),
        ("512^2 DR.Walk + FNO eval-only (q=16)", 48.6, _b2_reswost_ms("fno", 16)),
    ]
    for lbl, ref_ms, got_ms in b2_specs:
        rows.append(_eval_num(s, "Tab. 8 (B2)", lbl, ref_ms, got_ms, fmt="ms1", mode="factor", pass_tol=1.35, mc_tol=2.00))

    return rows


# =============================================================================
# SUITE 4: 3D NVIDIA V100 Copper Heatsink (Sec. 5.4, Fig. 9, Fig. 13, Tab. 9)
# =============================================================================


def audit_suite4(out_dir: Path, *, verify_locked: bool = False) -> list[ParityRow]:
    rows: list[ParityRow] = []
    s = "Suite 4"
    s4_dir = out_dir / "v100_heatsink_3d"
    data_dir = REPO_ROOT / "experiments" / "v100_heatsink_3d" / "data"

    bundle_path = s4_dir / "bundle" / "v100_matched_pairs_comsol.json"
    parity_path = s4_dir / "metal2048_parity.json"
    if verify_locked:
        if not bundle_path.is_file():
            bundle_path = data_dir / "v100_matched_pairs_comsol.json"
        if not parity_path.is_file():
            parity_path = data_dir / "metal2048_parity.json"

    bundle = _load_json(bundle_path)
    parity = _load_json(parity_path)

    fin = _get(bundle, "drwalk_15fin_matched")
    pin = _get(bundle, "drwalk_15x15pin_matched")
    rows.append(_eval_num(s, "Tab. 9 (15-Fin)", "COMSOL 6.2 15-Fin T_max", 59.29, _get(fin, "tmax_c"), fmt="degc2", mode="abs", pass_tol=0.15, mc_tol=0.35))
    rows.append(_eval_num(s, "Tab. 9 (15-Fin)", "COMSOL 6.2 15-Fin delta T_max vs FPFHS-15", -3.86, _get(fin, "delta_tmax_vs_matched_k"), fmt="signed2k", mode="abs", pass_tol=0.15, mc_tol=0.35))
    rows.append(_eval_num(s, "Tab. 9 (15-Fin)", "COMSOL 6.2 15-Fin T_LSE", 56.50, _get(fin, "lse_c"), fmt="degc2", mode="abs", pass_tol=0.15, mc_tol=0.35))
    rows.append(_eval_num(s, "Tab. 9 (15-Fin)", "COMSOL 6.2 15-Fin base spread Delta T", 9.78, _get(fin, "delta_t_k"), fmt="f2", mode="abs", pass_tol=0.30, mc_tol=0.70))
    rows.append(_eval_num(s, "Tab. 9 (15-Fin)", "COMSOL 6.2 15-Fin Cu volume", 20.40, _get(fin, "vol_cm3"), fmt="cm3", mode="abs", pass_tol=0.25, mc_tol=0.60))
    rows.append(_eval_num(s, "Tab. 9 (15-Fin)", "COMSOL 6.2 15-Fin energy balance P_out", 249.0, _get(fin, "pout_w"), fmt="f2", mode="abs", pass_tol=0.05, mc_tol=0.20, paper_label="249.00 W"))
    rows.append(_eval_bool(s, "Tab. 9 (15-Fin)", "15-Fin engineering constraints all_ok", True, _get(fin, "constraints", "all_ok")))

    rows.append(_eval_num(s, "Tab. 9 (15x15-Pin)", "COMSOL 6.2 15x15-Pin T_max", 60.25, _get(pin, "tmax_c"), fmt="degc2", mode="abs", pass_tol=0.15, mc_tol=0.35))
    rows.append(_eval_num(s, "Tab. 9 (15x15-Pin)", "COMSOL 6.2 15x15-Pin delta T_max vs PFHS-15x15", -3.63, _get(pin, "delta_tmax_vs_matched_k"), fmt="signed2k", mode="abs", pass_tol=0.15, mc_tol=0.35))
    rows.append(_eval_num(s, "Tab. 9 (15x15-Pin)", "COMSOL 6.2 15x15-Pin T_LSE", 56.87, _get(pin, "lse_c"), fmt="degc2", mode="abs", pass_tol=0.15, mc_tol=0.35))
    rows.append(_eval_num(s, "Tab. 9 (15x15-Pin)", "COMSOL 6.2 15x15-Pin base spread Delta T", 11.30, _get(pin, "delta_t_k"), fmt="f2", mode="abs", pass_tol=0.35, mc_tol=0.75))
    rows.append(_eval_num(s, "Tab. 9 (15x15-Pin)", "COMSOL 6.2 15x15-Pin Cu volume", 21.05, _get(pin, "vol_cm3"), fmt="cm3", mode="abs", pass_tol=0.25, mc_tol=0.60))
    rows.append(_eval_num(s, "Tab. 9 (15x15-Pin)", "COMSOL 6.2 15x15-Pin energy balance P_out", 249.0, _get(pin, "pout_w"), fmt="f2", mode="abs", pass_tol=0.05, mc_tol=0.20, paper_label="249.00 W"))
    rows.append(_eval_bool(s, "Tab. 9 (15x15-Pin)", "15x15-Pin engineering constraints all_ok", True, _get(pin, "constraints", "all_ok")))

    fin_diff = _get(parity, "drwalk_15fin_final", "metal2048_minus_comsol_tmax_k")
    pin_diff = _get(parity, "drwalk_15x15pin_final", "metal2048_minus_comsol_tmax_k")
    rows.append(_eval_num(s, "Sec. 5.4 Parity", "15-Fin |Metal 2048w - COMSOL T_max|", 0.10, None if fin_diff is None else abs(fin_diff), fmt="f3", mode="le", pass_tol=0.20, mc_tol=0.35, paper_label="0.10 K"))
    rows.append(_eval_num(s, "Sec. 5.4 Parity", "15x15-Pin |Metal 2048w - COMSOL T_max|", 0.08, None if pin_diff is None else abs(pin_diff), fmt="f3", mode="le", pass_tol=0.20, mc_tol=0.35, paper_label="0.08 K"))

    return rows


# =============================================================================
# SUITE 5: Spot Cow Robin (Tab. 5) & DiffWoS / DWoSt Baselines (Tab. 6)
# =============================================================================


def _snell_ratio_from_npz(npz_path: Path) -> tuple[float | None, float | None]:
    if not npz_path.is_file():
        return None, None
    try:
        import numpy as np

        with np.load(npz_path, allow_pickle=False) as xz:
            x = xz["x_coords"]
            z0, z1 = xz["z0_coords"], xz["z1_coords"]
            z_int = float(xz["z_int"])
            par = xz["reswost_360_params"]
            cx, cy, rc, k1 = float(par[1]), float(par[2]), float(par[3]), float(par[4])
            hw = float(np.sqrt(max(0.0, rc * rc - cy * cy)))
            u0 = xz["reswost_360_u0"].astype(np.float64)
            u1 = xz["reswost_360_u1"].astype(np.float64)
            u_int = xz["reswost_360_u_int"].astype(np.float64)
            h = 0.010
            u_m = np.array([np.interp(z_int - h, z0, u0[i]) for i in range(len(x))], dtype=np.float64)
            u_p = np.array([np.interp(z_int + h, z1, u1[i]) for i in range(len(x))], dtype=np.float64)
            dm = (u_int - u_m) / h
            dp = (u_p - u_int) / h
            sf = (np.abs(x - cx) > hw + 0.02) & (np.abs(x) < 0.39) & (dp > 0.4) & np.isfinite(dm) & np.isfinite(dp)
            meas = float(np.sum(dm[sf] * dp[sf]) / np.sum(dp[sf] ** 2))
            exact = 1.0 / k1
            return meas, exact
    except Exception:
        return None, None


def audit_suite5(out_dir: Path, *, verify_locked: bool = False) -> list[ParityRow]:
    rows: list[ParityRow] = []
    s = "Suite 5"
    s5_dir = out_dir / "spot_cow_and_baselines"
    s5_base = REPO_ROOT / "experiments" / "spot_cow_and_baselines"

    # 5A. Tab. 5: Spot Cow Robin
    sr_metrics_path = s5_dir / "spot_robin" / "metrics.json"
    sr_xz_path = s5_dir / "spot_robin" / "xz_slices.npz"
    if verify_locked:
        if not sr_metrics_path.is_file():
            sr_metrics_path = s5_base / "spot_robin" / "data" / "metrics.json"
        if not sr_xz_path.is_file():
            sr_xz_path = s5_base / "spot_robin" / "data" / "xz_slices.npz"
    sr = _load_json(sr_metrics_path)

    def _find_lbl(seq: Any, lbl: str) -> dict | None:
        if not isinstance(seq, list):
            return None
        for item in seq:
            if isinstance(item, dict) and item.get("label") == lbl:
                return item
        return seq[-1] if seq else None

    v100 = _find_lbl(_get(sr, "blind_scores", "vanilla_l4"), "vanilla_l4_100")
    r100 = _find_lbl(_get(sr, "blind_scores", "reswost_l4"), "reswost_l4_100")
    c720 = _find_lbl(_get(sr, "blind_scores", "reswost_l4_ceiling"), "reswost_l4_ceiling")
    v_loss = _get(v100, "loss_cv", "unbiased")
    r_loss = _get(r100, "loss_cv", "unbiased")
    c_loss = _get(c720, "loss_cv", "unbiased")
    gain_360 = (v_loss / r_loss) if (v_loss and r_loss) else None

    rows.append(_eval_num(s, "Tab. 5 (Spot Robin)", "Ours w/o prior (360s) Blind J", 2.69e-4, v_loss, fmt="sci2", mode="factor", pass_tol=1.50, mc_tol=2.50))
    rows.append(_eval_num(s, "Tab. 5 (Spot Robin)", "Ours w/o prior (360s) IoU_128", 0.7074, _get(v100, "iou_128"), fmt="f4", mode="abs", pass_tol=0.02, mc_tol=0.04))
    rows.append(_eval_num(s, "Tab. 5 (Spot Robin)", "DR.Walk L4 (360s) Blind J", 6.01e-6, r_loss, fmt="sci2", mode="factor", pass_tol=1.50, mc_tol=2.50))
    rows.append(_eval_num(s, "Tab. 5 (Spot Robin)", "DR.Walk L4 (360s) loss gain vs w/o prior", 44.7, gain_360, fmt="x1", mode="ge", pass_tol=30.0, mc_tol=15.0, paper_label="44.7x"))
    rows.append(_eval_num(s, "Tab. 5 (Spot Robin)", "DR.Walk L4 (360s) IoU_128", 0.8626, _get(r100, "iou_128"), fmt="f4", mode="abs", pass_tol=0.015, mc_tol=0.030))
    rows.append(_eval_num(s, "Tab. 5 (Spot Robin)", "DR.Walk L4 (720s) Blind J", 1.32e-6, c_loss, fmt="sci2", mode="factor", pass_tol=1.60, mc_tol=3.00))
    rows.append(_eval_num(s, "Tab. 5 (Spot Robin)", "DR.Walk L4 (720s) IoU_128", 0.8681, _get(c720, "iou_128"), fmt="f4", mode="abs", pass_tol=0.015, mc_tol=0.030))
    rows.append(_eval_num(s, "Tab. 5 (Spot Robin)", "DR.Walk L4 (720s) q_cyl (GT 115)", 114.9, _get(c720, "scene_params", "q_cyl"), fmt="f1", mode="rel", pass_tol=0.02, mc_tol=0.05))
    rows.append(_eval_num(s, "Tab. 5 (Spot Robin)", "DR.Walk L4 (720s) k1 (GT 0.40)", 0.410, _get(c720, "scene_params", "k1"), fmt="f3", mode="abs", pass_tol=0.015, mc_tol=0.030))
    rows.append(_eval_num(s, "Tab. 5 (Spot Robin)", "DR.Walk L4 (720s) h_cow (GT 30)", 32.01, _get(c720, "scene_params", "h_cow"), fmt="f2", mode="rel", pass_tol=0.06, mc_tol=0.12))
    snell_meas, snell_exact = _snell_ratio_from_npz(sr_xz_path)
    rows.append(_eval_num(s, "App. D.3 Snell", "Snell refraction dz_u-/dz_u+ (360s)", 2.48, snell_meas, fmt="x2", mode="rel", pass_tol=0.04, mc_tol=0.08, note="" if snell_exact is None else f"exact k2/k1={snell_exact:.2f}x"))

    # 5B. Tab. 6 Track 1: 3D Moving-Dirichlet Spot Cow vs DiffWoS (600s)
    t1_path = s5_dir / "track1_diffwos" / "spot_sculpt_results.json"
    if verify_locked and not t1_path.is_file():
        t1_path = s5_base / "baselines" / "track1_diffwos" / "data" / "spot_sculpt_results.json"
    t1 = _load_json(t1_path)
    t1_d = _get(t1, "track1_dirichlet")
    t1_dw_mse = _get(t1_d, "t1_diffwos", "blind_eval", "blind_pde_mse")
    t1_np_mse = _get(t1_d, "t1_drwalk_no_prior", "blind_eval", "blind_pde_mse")
    t1_pr_mse = _get(t1_d, "t1_drwalk_prior", "blind_eval", "blind_pde_mse")
    t1_gain = (t1_dw_mse / t1_pr_mse) if (t1_dw_mse and t1_pr_mse and t1_pr_mse > 0) else None

    rows.append(_eval_num(s, "Tab. 6 (Track 1)", "DiffWoS (600s) Blind MSE", 1.21e-6, t1_dw_mse, fmt="sci2", mode="factor", pass_tol=1.50, mc_tol=2.50))
    rows.append(_eval_num(s, "Tab. 6 (Track 1)", "DiffWoS (600s) IoU_128", 0.8526, _get(t1_d, "t1_diffwos", "geometry", "iou_128"), fmt="f4", mode="abs", pass_tol=0.015, mc_tol=0.030))
    rows.append(_eval_num(s, "Tab. 6 (Track 1)", "DR.Walk w/o prior (600s) Blind MSE", 9.70e-7, t1_np_mse, fmt="sci2", mode="factor", pass_tol=1.50, mc_tol=2.50))
    rows.append(_eval_num(s, "Tab. 6 (Track 1)", "DR.Walk w/o prior (600s) IoU_128", 0.8691, _get(t1_d, "t1_drwalk_no_prior", "geometry", "iou_128"), fmt="f4", mode="abs", pass_tol=0.015, mc_tol=0.030))
    rows.append(_eval_num(s, "Tab. 6 (Track 1)", "DR.Walk + FVM (600s) Blind MSE", 6.62e-8, t1_pr_mse, fmt="sci2", mode="factor", pass_tol=1.60, mc_tol=3.00))
    rows.append(_eval_num(s, "Tab. 6 (Track 1)", "DR.Walk + FVM (600s) IoU_128", 0.8876, _get(t1_d, "t1_drwalk_prior", "geometry", "iou_128"), fmt="f4", mode="abs", pass_tol=0.015, mc_tol=0.030))
    rows.append(_eval_num(s, "Tab. 6 (Track 1)", "DR.Walk + FVM vs DiffWoS MSE Gain", 18.3, t1_gain, fmt="x1", mode="ge", pass_tol=10.0, mc_tol=5.0, paper_label="18.3x"))

    # 5C. Tab. 6 Track 2: 2D Insulating Neumann Fish vs DWoSt
    t2a_path = s5_dir / "track2_dwost_fish" / "track2_fish_fd_audit.json"
    t2o_path = s5_dir / "track2_dwost_fish" / "track2_fish_opt.json"
    if verify_locked:
        if not t2a_path.is_file():
            t2a_path = s5_base / "baselines" / "track2_dwost_fish" / "data" / "track2_fish_fd_audit.json"
        if not t2o_path.is_file():
            t2o_path = s5_base / "baselines" / "track2_dwost_fish" / "data" / "track2_fish_opt.json"
    t2a = _load_json(t2a_path)
    t2o = _load_json(t2o_path)

    # Track 2A (3-DOF)
    o2a_dw = _get(t2o, "track2a_3dof", "methods", "dwost")
    o2a_np = _get(t2o, "track2a_3dof", "methods", "drwalk_no_prior")
    o2a_pr = _get(t2o, "track2a_3dof", "methods", "drwalk_prior")
    l2a_gain = (_get(o2a_dw, "final_bem_loss_median") / _get(o2a_pr, "final_bem_loss_median")) if (_get(o2a_dw, "final_bem_loss_median") and _get(o2a_pr, "final_bem_loss_median")) else None
    rows.append(_eval_num(s, "Tab. 6 (Track 2A)", "DWoSt 3-DOF med BEM loss", 3.30e-7, _get(o2a_dw, "final_bem_loss_median"), fmt="sci2", mode="factor", pass_tol=1.50, mc_tol=2.50))
    rows.append(_eval_num(s, "Tab. 6 (Track 2A)", "DR.Walk+Prior 3-DOF med BEM loss", 6.60e-9, _get(o2a_pr, "final_bem_loss_median"), fmt="sci2", mode="factor", pass_tol=1.60, mc_tol=3.00))
    rows.append(_eval_num(s, "Tab. 6 (Track 2A)", "DR.Walk+Prior 3-DOF loss gain vs DWoSt", 49.9, l2a_gain, fmt="x1", mode="ge", pass_tol=30.0, mc_tol=15.0, paper_label="49.9x"))
    rows.append(_eval_num(s, "Tab. 6 (Track 2A)", "DR.Walk+Prior 3-DOF med IoU", 0.9963, _get(o2a_pr, "final_iou_median"), fmt="f4", mode="abs", pass_tol=0.005, mc_tol=0.015))
    rows.append(_eval_num(s, "Tab. 6 (Track 2A)", "3-DOF ET-VR (DR.Walk w/o prior)", 47.5, _get(t2a, "track2a_3dof", "methods", "drwalk_no_prior", "equal_time_gain_vs_dwost"), fmt="x1", mode="factor", pass_tol=1.30, mc_tol=1.75))
    rows.append(_eval_num(s, "Tab. 6 (Track 2A)", "3-DOF ET-VR (DR.Walk + Prior)", 1259.0, _get(t2a, "track2a_3dof", "methods", "drwalk_prior", "equal_time_gain_vs_dwost"), fmt="x0", mode="factor", pass_tol=1.35, mc_tol=1.85))

    # Track 2B (21-DOF, 210s)
    o2b_dw = _get(t2o, "track2b_21dof", "methods", "dwost")
    o2b_pr = _get(t2o, "track2b_21dof", "methods", "drwalk_prior")
    l2b_gain = (_get(o2b_dw, "final_bem_loss_median") / _get(o2b_pr, "final_bem_loss_median")) if (_get(o2b_dw, "final_bem_loss_median") and _get(o2b_pr, "final_bem_loss_median")) else None
    rows.append(_eval_num(s, "Tab. 6 (Track 2B)", "DWoSt 21-DOF med BEM loss", 3.99e-4, _get(o2b_dw, "final_bem_loss_median"), fmt="sci2", mode="factor", pass_tol=1.50, mc_tol=2.50))
    rows.append(_eval_num(s, "Tab. 6 (Track 2B)", "DWoSt 21-DOF med IoU", 0.8269, _get(o2b_dw, "final_iou_median"), fmt="f4", mode="abs", pass_tol=0.02, mc_tol=0.04))
    rows.append(_eval_num(s, "Tab. 6 (Track 2B)", "DR.Walk+Prior 21-DOF med BEM loss", 4.67e-6, _get(o2b_pr, "final_bem_loss_median"), fmt="sci2", mode="factor", pass_tol=1.60, mc_tol=3.00))
    rows.append(_eval_num(s, "Tab. 6 (Track 2B)", "DR.Walk+Prior 21-DOF med IoU", 0.9239, _get(o2b_pr, "final_iou_median"), fmt="f4", mode="abs", pass_tol=0.015, mc_tol=0.030))
    rows.append(_eval_num(s, "Tab. 6 (Track 2B)", "DR.Walk+Prior 21-DOF loss gain vs DWoSt", 85.4, l2b_gain, fmt="x1", mode="ge", pass_tol=40.0, mc_tol=20.0, paper_label="85.4x"))
    rows.append(_eval_num(s, "Tab. 6 (Track 2B)", "21-DOF ET-VR (DR.Walk w/o prior)", 25.6, _get(t2a, "track2b_21dof", "methods", "drwalk_no_prior", "equal_time_gain_vs_dwost"), fmt="x1", mode="factor", pass_tol=1.30, mc_tol=1.75))
    rows.append(_eval_num(s, "Tab. 6 (Track 2B)", "21-DOF ET-VR (DR.Walk + Prior)", 664.0, _get(t2a, "track2b_21dof", "methods", "drwalk_prior", "equal_time_gain_vs_dwost"), fmt="x0", mode="factor", pass_tol=1.35, mc_tol=1.85))

    return rows


# =============================================================================
# SUITE 6: Real-Laboratory KTC 2023 Saline-Tank EIT (App. E.3, Fig. 14, Tab. 10)
# =============================================================================


def _sample_std(vals: list[float]) -> float | None:
    if len(vals) < 2:
        return None
    mu = sum(vals) / len(vals)
    return math.sqrt(sum((v - mu) ** 2 for v in vals) / (len(vals) - 1))


def audit_suite6(out_dir: Path, *, verify_locked: bool = False) -> list[ParityRow]:
    rows: list[ParityRow] = []
    s = "Suite 6"
    k_path = out_dir / "ktc2023_eit" / "ktc2023_full_results.json"
    if verify_locked and not k_path.is_file():
        k_path = REPO_ROOT / "experiments" / "ktc2023_eit" / "data" / "ktc2023_summary.json"
    k = _load_json(k_path)

    # train_data1 3-seed statistics
    can_runs = _get(k, "canonical", "runs")
    def _seed_vals(method: str, field: str) -> list[float]:
        runs = _get(can_runs, method)
        if not isinstance(runs, list):
            return []
        return [float(r["checkpoints"][-1][field]) for r in runs if r.get("checkpoints")]

    def _mean(vals: list[float]) -> float | None:
        return (sum(vals) / len(vals)) if vals else None

    pn_fem = _seed_vals("pure_neural", "fem_active_residual")
    van_fem = _seed_vals("vanilla_diffwos", "fem_active_residual")
    drw_fem = _seed_vals("diff_reswost", "fem_active_residual")
    pn_ssim = _seed_vals("pure_neural", "ktc_ssim")
    drw_ssim = _seed_vals("diff_reswost", "ktc_ssim")
    drw_dice = _seed_vals("diff_reswost", "inclusion_dice")

    van_std = _sample_std(van_fem)
    drw_std = _sample_std(drw_fem)
    std_ratio = (van_std / drw_std) if (van_std is not None and drw_std is not None and drw_std > 0) else None
    ssim_gain = (_mean(drw_ssim) - _mean(pn_ssim)) if (_mean(drw_ssim) is not None and _mean(pn_ssim) is not None) else None

    rows.append(_eval_num(s, "Tab. 10 (train_data1)", "Pure Neural Active FEM (3-seed mean)", 0.2100, _mean(pn_fem), fmt="f4", mode="abs", pass_tol=0.005, mc_tol=0.015))
    rows.append(_eval_num(s, "Tab. 10 (train_data1)", "Vanilla DiffWoS Active FEM (3-seed mean)", 0.2633, _mean(van_fem), fmt="f4", mode="abs", pass_tol=0.015, mc_tol=0.030))
    rows.append(_eval_num(s, "Tab. 10 (train_data1)", "DR.Walk Active FEM (3-seed mean)", 0.2212, _mean(drw_fem), fmt="f4", mode="abs", pass_tol=0.010, mc_tol=0.020))
    rows.append(_eval_num(s, "Tab. 10 (train_data1)", "DR.Walk 3-seed FEM std", 0.0014, drw_std, fmt="f4", mode="le", pass_tol=0.0040, mc_tol=0.0080, paper_label="0.0014"))
    rows.append(_eval_num(s, "Tab. 10 (train_data1)", "3-seed FEM std drop vs Vanilla", 12.85, std_ratio, fmt="x2", mode="ge", pass_tol=4.0, mc_tol=2.0, paper_label="12.85x"))
    rows.append(_eval_num(s, "Tab. 10 (train_data1)", "DR.Walk KTC SSIM (3-seed mean)", 0.7815, _mean(drw_ssim), fmt="f4", mode="abs", pass_tol=0.025, mc_tol=0.050, note="" if ssim_gain is None else f"{ssim_gain:+.3f} vs Pure Neural"))
    rows.append(_eval_num(s, "Tab. 10 (train_data1)", "DR.Walk Inclusion Dice (3-seed mean)", 0.8287, _mean(drw_dice), fmt="f4", mode="abs", pass_tol=0.020, mc_tol=0.040))

    # train_data4 saline drift
    drift_ck = _get(k, "saline_drift", "experiment", "runs", "diff_reswost", 0, "checkpoints", -1)
    rows.append(_eval_num(s, "Tab. 10 (train_data4)", "DR.Walk blind saline gain alpha_hat", 1.0752, _get(drift_ck, "alpha"), fmt="f4", mode="abs", pass_tol=0.008, mc_tol=0.015))
    rows.append(_eval_num(s, "Tab. 10 (train_data4)", "DR.Walk Active FEM", 0.1034, _get(drift_ck, "fem_active_residual"), fmt="f4", mode="abs", pass_tol=0.005, mc_tol=0.015))

    # L4_d1 (6 occluded electrodes)
    l4_drw = _get(k, "gallery", "L4_d1", "runs", "diff_reswost", 0, "checkpoints", -1)
    rows.append(_eval_num(s, "Tab. 10 (L4_d1)", "DR.Walk Active FEM", 0.2517, _get(l4_drw, "fem_active_residual"), fmt="f4", mode="abs", pass_tol=0.015, mc_tol=0.030))
    rows.append(_eval_num(s, "Tab. 10 (L4_d1)", "DR.Walk KTC SSIM", 0.7544, _get(l4_drw, "ktc_ssim"), fmt="f4", mode="abs", pass_tol=0.030, mc_tol=0.060))
    rows.append(_eval_num(s, "Tab. 10 (L4_d1)", "DR.Walk Inclusion Dice", 0.7979, _get(l4_drw, "inclusion_dice"), fmt="f4", mode="abs", pass_tol=0.025, mc_tol=0.050))

    # L6_d3 (10 occluded electrodes)
    l6_pn = _get(k, "gallery", "L6_d3", "runs", "pure_neural", 0, "checkpoints", -1)
    l6_drw = _get(k, "gallery", "L6_d3", "runs", "diff_reswost", 0, "checkpoints", -1)
    rows.append(_eval_num(s, "Tab. 10 (L6_d3)", "Pure Neural occluded-arc FEM", 0.6507, _get(l6_pn, "fem_occluded_only_residual"), fmt="f4", mode="abs", pass_tol=0.020, mc_tol=0.050))
    rows.append(_eval_num(s, "Tab. 10 (L6_d3)", "DR.Walk occluded-arc FEM", 0.3467, _get(l6_drw, "fem_occluded_only_residual"), fmt="f4", mode="abs", pass_tol=0.025, mc_tol=0.060))
    rows.append(_eval_num(s, "Tab. 10 (L6_d3)", "DR.Walk Active FEM", 0.1971, _get(l6_drw, "fem_active_residual"), fmt="f4", mode="abs", pass_tol=0.015, mc_tol=0.030))
    rows.append(_eval_num(s, "Tab. 10 (L6_d3)", "DR.Walk Inclusion Dice", 0.6951, _get(l6_drw, "inclusion_dice"), fmt="f4", mode="abs", pass_tol=0.030, mc_tol=0.060))

    # Corrupted -2x prior circuit breaker
    cor = _get(k, "corrupted_prior", "results")
    fix_vr = _get(cor, "fixed_beta1", "variance_reduction")
    fix_explosion = (1.0 / fix_vr) if (fix_vr is not None and fix_vr > 0) else None
    drw_gate = _get(cor, "diff_reswost", "gate_open_rate")
    drw_diff = _get(cor, "diff_reswost", "maximum_paired_gradient_difference")
    drw_vratio = _get(cor, "diff_reswost", "variance_reduction")
    rows.append(_eval_num(s, "Tab. 10 (Corrupt -2x)", "Fixed b=1 variance explosion", 11239.0, fix_explosion, fmt="x0", mode="ge", pass_tol=1000.0, mc_tol=500.0, paper_label="11,239x"))
    rows.append(_eval_num(s, "Tab. 10 (Corrupt -2x)", "DR.Walk pilot gate open rate", 0.0, None if drw_gate is None else 100.0 * drw_gate, fmt="pct1", mode="exact", pass_tol=1e-12, paper_label="0.0%"))
    rows.append(_eval_num(s, "Tab. 10 (Corrupt -2x)", "DR.Walk bitwise max|Delta g|", 0.0, drw_diff, fmt="sci2", mode="exact", pass_tol=0.0, paper_label="0"))
    rows.append(_eval_num(s, "Tab. 10 (Corrupt -2x)", "DR.Walk rel. variance ratio vs Vanilla", 1.0, drw_vratio, fmt="x2", mode="exact", pass_tol=1e-9, paper_label="1.00x"))

    return rows


# =============================================================================
# FIGURE INVENTORY & TYPE-3 FONT AUDIT
# =============================================================================


def audit_figures(figures_dir: Path) -> list[dict[str, Any]]:
    pdffonts_bin = shutil.which("pdffonts")
    records: list[dict[str, Any]] = []
    for suite, label, fname in EXPECTED_FIGURES:
        pdf_path = figures_dir / fname
        if not pdf_path.is_file():
            records.append({
                "suite": suite,
                "label": label,
                "filename": fname,
                "exists": False,
                "size_bytes": 0,
                "type3_fonts": None,
                "status": "PENDING",
            })
            continue
        sz = pdf_path.stat().st_size
        type3: int | None = None
        if pdffonts_bin:
            proc = subprocess.run([pdffonts_bin, str(pdf_path)], capture_output=True, text=True)
            if proc.returncode == 0:
                type3 = sum(1 for ln in proc.stdout.splitlines()[2:] if "Type 3" in ln)
        ok = (sz > 1000) and (type3 is None or type3 == 0)
        records.append({
            "suite": suite,
            "label": label,
            "filename": fname,
            "exists": True,
            "size_bytes": sz,
            "type3_fonts": type3,
            "status": "PASS" if ok else "CHECK",
        })
    return records


# =============================================================================
# MARKDOWN & JSON REPORT RENDERER
# =============================================================================


def _format_duration(seconds: float | None) -> str:
    if seconds is None:
        return "—"
    sec = int(round(seconds))
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    if h > 0:
        return f"{h}h {m:02d}m {s:02d}s"
    if m > 0:
        return f"{m}m {s:02d}s"
    return f"{seconds:.1f}s"


def build_markdown(
    rows: list[ParityRow],
    figures: list[dict[str, Any]],
    timings: dict[str, Any] | None,
    *,
    out_dir: Path,
    verify_locked: bool,
) -> str:
    counts = {"PASS": 0, "WITHIN MC TOL": 0, "CHECK": 0, "PENDING": 0}
    for r in rows:
        counts[r.status] = counts.get(r.status, 0) + 1
    fig_pass = sum(1 for f in figures if f["status"] == "PASS")
    fig_check = sum(1 for f in figures if f["status"] == "CHECK")
    fig_pending = sum(1 for f in figures if f["status"] == "PENDING")

    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    lines: list[str] = [
        "# DR.Walk Full 6-Suite Paper-Parity Audit Report",
        "",
        f"- **Generated:** `{now_utc}`",
        f"- **Output Directory:** `{out_dir}`",
        f"- **Mode:** `{'LOCKED REFERENCE SELF-TEST' if verify_locked else 'LIVE REPRODUCTION AUDIT'}`",
        f"- **Metric Summary ({len(rows)} checks):** "
        f"**{counts['PASS']} PASS**, **{counts['WITHIN MC TOL']} WITHIN MC TOL**, "
        f"**{counts['CHECK']} CHECK**, **{counts['PENDING']} PENDING**",
        f"- **Figure Inventory ({len(figures)} PDFs):** "
        f"**{fig_pass} PASS**, **{fig_check} CHECK**, **{fig_pending} PENDING**",
        "",
    ]

    if timings and isinstance(timings.get("stages"), dict) and timings["stages"]:
        lines.extend([
            "## Wall-Clock Timings",
            "",
            "| Stage | Status | Wall Clock |",
            "| :--- | :---: | :---: |",
        ])
        total_s = 0.0
        for st_name, info in timings["stages"].items():
            sec = info.get("elapsed_s") if isinstance(info, dict) else None
            st_flag = info.get("status", "ok") if isinstance(info, dict) else "ok"
            if isinstance(sec, (int, float)):
                total_s += float(sec)
            lines.append(f"| `{st_name}` | `{st_flag}` | {_format_duration(sec)} |")
        lines.append(f"| **Total Recorded** | — | **{_format_duration(total_s)}** |")
        lines.append("")

    # Group rows by suite
    suite_order = ["Suite 1", "Suite 2", "Suite 3", "Suite 4", "Suite 5", "Suite 6"]
    suite_titles = {
        "Suite 1": "Suite 1 — 3D Four-Physics Sculpting, Ablations, Curvature & p-Scaling (Sec. 5.3, Tabs. 3–4, App. D.1–D.2)",
        "Suite 2": "Suite 2 — 2D COMSOL Moving-Robin Gradient Verification (Sec. 5.1, Fig. 6, App. C.2)",
        "Suite 3": "Suite 3 — PDEBench 2D Darcy Ablations & HINTS (Sec. 5.2, Fig. 7, Tabs. 7–8, App. E.1)",
        "Suite 4": "Suite 4 — 3D NVIDIA V100 Copper Heatsink + COMSOL 6.2 P2-FEM (Sec. 5.4, Figs. 9 & 13, Tab. 9)",
        "Suite 5": "Suite 5 — Multi-Material Spot Cow Robin & DiffWoS / DWoSt Baselines (App. D.3–D.4, Figs. 11–12, Tabs. 5–6)",
        "Suite 6": "Suite 6 — Real-Laboratory KTC 2023 Saline-Tank EIT (App. E.3, Fig. 14, Tab. 10)",
    }

    for suite in suite_order:
        s_rows = [r for r in rows if r.suite == suite]
        if not s_rows:
            continue
        sc = {k: sum(1 for r in s_rows if r.status == k) for k in ("PASS", "WITHIN MC TOL", "CHECK", "PENDING")}
        lines.extend([
            f"## {suite_titles[suite]}",
            "",
            f"*Summary: {sc['PASS']} PASS, {sc['WITHIN MC TOL']} WITHIN MC TOL, {sc['CHECK']} CHECK, {sc['PENDING']} PENDING*",
            "",
            "| Table / Sec. | Metric | Paper Value | Reproduced | Delta / Ratio | Status |",
            "| :--- | :--- | :---: | :---: | :---: | :---: |",
        ])
        for r in s_rows:
            note_sfx = f" ({r.note})" if r.note else ""
            lines.append(
                f"| {r.section} | {r.metric}{note_sfx} | `{r.paper_str}` | `{r.repro_str}` | `{r.delta_str}` | **{r.status}** |"
            )
        lines.append("")

    # Figure inventory & Type-3 font audit
    lines.extend([
        "## Publication Figure Gallery & Font Audit (`figures/`)",
        "",
        "| Suite | Figure | PDF File | Size (KB) | Type-3 Fonts | Status |",
        "| :--- | :--- | :--- | :---: | :---: | :---: |",
    ])
    for f in figures:
        sz_s = f"{f['size_bytes'] / 1024.0:.1f}" if f["exists"] else "—"
        t3_s = "—" if f["type3_fonts"] is None else str(f["type3_fonts"])
        lines.append(
            f"| {f['suite']} | {f['label']} | `{f['filename']}` | {sz_s} | {t3_s} | **{f['status']}** |"
        )
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=Path, default=REPO_ROOT / "outputs" / "full_repro", help="Reproduction output root")
    ap.add_argument("--report-md", type=Path, default=None, help="Output Markdown path (default: <out-dir>/PAPER_PARITY_REPORT.md)")
    ap.add_argument("--report-json", type=Path, default=None, help="Output JSON path (default: <out-dir>/paper_parity_report.json)")
    ap.add_argument("--timings", type=Path, default=None, help="Wall-clock timings JSON (default: <out-dir>/timings.json)")
    ap.add_argument("--verify-locked", action="store_true", help="Fallback to locked repo reference JSONs where fresh outputs are absent (self-test)")
    ap.add_argument("--strict", action="store_true", help="Exit with code 1 if any completed metric or figure has status CHECK")
    args = ap.parse_args(argv)

    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    report_md = args.report_md or (out_dir / "PAPER_PARITY_REPORT.md")
    report_json = args.report_json or (out_dir / "paper_parity_report.json")
    timings_path = args.timings or (out_dir / "timings.json")

    rows: list[ParityRow] = []
    rows.extend(audit_suite1(out_dir, verify_locked=args.verify_locked))
    rows.extend(audit_suite2(out_dir, verify_locked=args.verify_locked))
    rows.extend(audit_suite3(out_dir, verify_locked=args.verify_locked))
    rows.extend(audit_suite4(out_dir, verify_locked=args.verify_locked))
    rows.extend(audit_suite5(out_dir, verify_locked=args.verify_locked))
    rows.extend(audit_suite6(out_dir, verify_locked=args.verify_locked))

    figures = audit_figures(out_dir / "figures")
    timings = _load_json(timings_path)

    md_text = build_markdown(rows, figures, timings, out_dir=out_dir, verify_locked=args.verify_locked)
    report_md.parent.mkdir(parents=True, exist_ok=True)
    report_md.write_text(md_text, encoding="utf-8")

    counts = {k: sum(1 for r in rows if r.status == k) for k in ("PASS", "WITHIN MC TOL", "CHECK", "PENDING")}
    fig_counts = {k: sum(1 for f in figures if f["status"] == k) for k in ("PASS", "CHECK", "PENDING")}
    payload = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "out_dir": str(out_dir),
        "verify_locked": bool(args.verify_locked),
        "summary": {
            "total_metrics": len(rows),
            "metric_counts": counts,
            "total_figures": len(figures),
            "figure_counts": fig_counts,
        },
        "timings": timings,
        "metrics": [asdict(r) for r in rows],
        "figures": figures,
    }
    report_json.parent.mkdir(parents=True, exist_ok=True)
    report_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    print(
        f"[Paper Parity Audit] Metrics: {counts['PASS']} PASS | {counts['WITHIN MC TOL']} WITHIN MC TOL | "
        f"{counts['CHECK']} CHECK | {counts['PENDING']} PENDING (total={len(rows)})"
    )
    print(
        f"[Paper Parity Audit] Figures: {fig_counts['PASS']} PASS | {fig_counts['CHECK']} CHECK | "
        f"{fig_counts['PENDING']} PENDING (total={len(figures)})"
    )
    print(f"[Paper Parity Audit] Wrote {report_md} and {report_json}")

    if args.strict and (counts["CHECK"] > 0 or fig_counts["CHECK"] > 0):
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
