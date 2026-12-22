"""Comprehensive verification of the 2D 3-lobe COMSOL gradient-check reference and locked metrics."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from . import spline
from .problem import CKPT_DIR, REF_DIR, SUITE_DIR, angles, geom, rel, savejson, shape
from .run_comsol import velocity
from .walks import check_kernels


def verify_frozen_manifest() -> dict[str, str]:
    """Verify SHA-256 digests of all immutable inputs listed in references/frozen.sha256."""
    digests: dict[str, str] = {}
    for line in (REF_DIR / "frozen.sha256").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        expected, relpath = line.split()
        actual = hashlib.sha256((SUITE_DIR / relpath).read_bytes()).hexdigest()
        if actual != expected:
            raise AssertionError(f"Frozen SHA-256 mismatch for {relpath}: got {actual}, expected {expected}")
        digests[relpath] = actual
    return digests


def verify_comsol_reference(cavity: str = "3lobe") -> dict:
    """Audit COMSOL P4 ground truth, mesh refinement, shape/source FD, and tangential omission."""
    prefix = "blind_" if cavity == "4lobe" else ""
    com = json.loads((REF_DIR / f"{prefix}comsol.json").read_text(encoding="utf-8"))
    gt = np.load(REF_DIR / f"{prefix}gt.npz")
    coarse = np.load(REF_DIR / f"{prefix}coarse.npz")

    t = angles(2048)
    q = geom(t, cavity=cavity)[1]
    mask = gt["mask"]

    # Coarse vs fine mesh convergence check
    for k, expected in com["coarse_vs_fine_rel"].items():
        actual = rel(coarse[k][mask], gt[k][mask]) if k in ("U", "L") else rel(coarse[k], gt[k], 1.0 if k == "outer" else q)
        np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-14)
        assert actual < 1e-4, (k, actual)

    # Shape direction rank = 13 and central FD consistency
    rank = int(np.linalg.matrix_rank(np.stack([velocity(t, j)[1] for j in range(13)])))
    assert rank == 13
    for row in com["shape_fd"] + com["source_fd"]:
        assert abs((row["Jplus"] - row["Jminus"]) / (2.0 * row["t"]) - row["fd"]) < 1e-13
    assert max(com["max_shape_rel"].values()) < 1e-4
    assert com["max_source_rel"] < 1e-5

    # Omitted tangential derivative severity & bipolar density check
    psi_re, no_re = shape(t, gt["u"], gt["l"], gt["us"], gt["ls"], cavity=cavity)
    np.testing.assert_allclose(psi_re, gt["psi"], atol=1e-13)
    np.testing.assert_allclose(no_re, gt["no"], atol=1e-13)
    assert com["omission_rel"] >= 0.55
    assert com["sign_flip_ds_fraction"] >= 0.20

    # Flux and energy balance
    assert max(
        com["max_abs_forward_flux"],
        com["max_abs_forward_energy"],
        *(abs(v[k]) for v in com["base"].values() for k in ("adj_flux", "adj_energy")),
    ) < 1e-8
    return dict(
        cavity=cavity,
        shape_direction_rank=rank,
        max_shape_fd_rel=max(com["max_shape_rel"].values()),
        max_source_fd_rel=com["max_source_rel"],
        max_coarse_fine_rel=max(com["coarse_vs_fine_rel"].values()),
        omission_rel=com["omission_rel"],
        sign_flip_ds_fraction=com["sign_flip_ds_fraction"],
    )


def verify_all(*, ckpt_path: str | Path | None = None, n_kernel_points: int = 2000) -> dict:
    """Run complete verification of frozen manifest, COMSOL reference, C++ kernels, and locked metrics."""
    locked = verify_frozen_manifest()
    com_check = verify_comsol_reference("3lobe")
    kernel_check = check_kernels(blind=False, n_points=n_kernel_points)

    # Verify locked OOD spline scoring against zero.npz (zero torch needed unless checkpoint staged)
    ood = json.loads((REF_DIR / "ood.json").read_text(encoding="utf-8"))
    zero = np.load(REF_DIR / "zero.npz")
    gt = np.load(REF_DIR / "gt.npz")
    mask = gt["mask"]
    x, y, t = gt["X"][mask], gt["Y"][mask], gt["t"]
    q = geom(t, cavity="3lobe")[1]
    u_pred = spline.evaluate(zero["c"][0], x, y)[0]
    l_pred = spline.evaluate(zero["c"][1], x, y)[0]
    np.testing.assert_allclose(rel(u_pred, gt["U"][mask]), ood["u"], rtol=1e-11, atol=1e-12)
    np.testing.assert_allclose(rel(l_pred, gt["L"][mask]), ood["lambda"], rtol=1e-11, atol=1e-12)

    # Replay frozen FNO2d zero-walk prediction if prior.pt is available
    live_prior_verified = False
    cand = Path(ckpt_path) if ckpt_path is not None else (CKPT_DIR / "prior.pt")
    if cand.is_dir():
        cand = cand / "prior.pt"
    if cand.is_file():
        from .prior import Inference, score

        model = Inference(cand, cavity="3lobe")
        np.testing.assert_allclose(zero["raw"], model.zero(), rtol=1e-5, atol=2e-6)
        live_score = score(zero["c"], cavity="3lobe")
        for k in ("u", "lambda", "psi"):
            np.testing.assert_allclose(live_score[k], ood[k], rtol=1e-11, atol=1e-12)
        live_prior_verified = True

    # Cross-check summary.json vs benchmark_gridreuse.json
    summary = json.loads((REF_DIR / "summary.json").read_text(encoding="utf-8"))["three_lobe"]["v2b_k16_gridreuse"]
    bm = json.loads((REF_DIR / "benchmark_gridreuse.json").read_text(encoding="utf-8"))
    for s_key, b_val in (
        ("lambda_van_rms", bm["lambda"]["Vanilla WoSt"]["rms_rel"]),
        ("lambda_drw_rms", bm["lambda"]["DR.Walk"]["rms_rel"]),
        ("lambda_mse_vr", bm["lambda"]["mse_ratio"]),
        ("psi_van_rms", bm["psi"]["Vanilla WoSt"]["rms_rel"]),
        ("psi_drw_rms", bm["psi"]["DR.Walk"]["rms_rel"]),
        ("psi_mse_vr", bm["psi"]["mse_ratio"]),
    ):
        assert abs(summary[s_key] - b_val) < 1e-12

    report = dict(
        frozen_files_verified=len(locked),
        comsol_3lobe=com_check,
        kernel_3lobe_max_err=max(v for k, v in kernel_check.items() if k.startswith("max_") or k.startswith("radius_")),
        live_prior_verified=live_prior_verified,
        three_lobe_gridreuse=dict(
            lambda_van_rms=summary["lambda_van_rms"],
            lambda_drw_rms=summary["lambda_drw_rms"],
            lambda_mse_vr=summary["lambda_mse_vr"],
            psi_van_rms=summary["psi_van_rms"],
            psi_drw_rms=summary["psi_drw_rms"],
            psi_mse_vr=summary["psi_mse_vr"],
            psi_ens_mean_drw=summary["psi_ens_mean_drw"],
        ),
        all_checks_pass=True,
    )
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt-dir", type=Path, default=CKPT_DIR)
    ap.add_argument("--n-kernel-points", type=int, default=2000)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    rep = verify_all(ckpt_path=args.ckpt_dir, n_kernel_points=args.n_kernel_points)
    if args.out is not None:
        savejson(args.out, rep)
    print(json.dumps(rep, indent=2))


__all__ = ["verify_all", "verify_comsol_reference", "verify_frozen_manifest"]

if __name__ == "__main__":
    main()
