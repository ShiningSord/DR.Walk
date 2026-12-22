"""Blind 4-lobed non-convex cavity verification (Sec. 5.1, App. C.2).

Certifies:
  1. Exact 1-line C++ diff between `cpp/wost2d_robin.cpp` and `cpp/wost2d_robin_blind.cpp`.
  2. Exact geometry-only diff between `comsol/ComsolExp1.java` and `comsol/ComsolBlind.java`.
  3. Analytic curvature sign-change, perimeter/area, and all-angle safety bounds for the blind 4-lobe cavity.
  4. Independent COMSOL 6.2 P4-FEM 61-solve reference & central-FD consistency.
  5. Screened-Poisson Green/Poisson kernels and certified safe-radius pruning on the 4-lobe engine.
  6. Frozen zero-walk OOD FNO replay (bitwise/allclose against `references/blind_zero.npz` when `prior.pt` is staged).
  7. Consistency of locked 16-seed blind paired metrics (`references/blind_metrics.json` & `references/summary.json`).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .. import spline
from ..problem import CKPT_DIR, COMSOL_DIR, CPP_DIR, PI, REF_DIR, angles, geom_4lobe, rel, savejson
from ..verify import verify_comsol_reference
from ..walks import check_kernels


def verify_source_isolation() -> dict:
    """Confirm that the blind 4-lobe C++ and Java sources differ ONLY in the inner cavity radius."""
    a = (CPP_DIR / "wost2d_robin.cpp").read_bytes()
    b = (CPP_DIR / "wost2d_robin_blind.cpp").read_bytes()
    old = b".45*(1+.22*cos(3*a)+.08*sin(2*a))"
    new = b".44*(1+.16*cos(4*a-.5)+.11*sin(3*a+.3))"
    if a.count(old) != 1 or a.replace(old, new) != b:
        raise AssertionError("wost2d_robin_blind.cpp differs from wost2d_robin.cpp beyond the single radius expression!")
    changed_lines = [i for i, (l, r) in enumerate(zip(a.splitlines(), b.splitlines(), strict=True), 1) if l != r]
    assert len(changed_lines) == 1

    java_ref = (
        (COMSOL_DIR / "ComsolExp1.java")
        .read_text(encoding="utf-8")
        .replace("public class ComsolExp1", "public class ComsolBlind")
        .replace("0.45*(1+0.22*cos(3*s)+0.08*sin(2*s))", "0.44*(1+0.16*cos(4*s-0.5)+0.11*sin(3*s+0.3))")
        .replace(".45*(1+.22*Math.cos(3*t)+.08*Math.sin(2*t))", ".44*(1+.16*Math.cos(4*t-.5)+.11*Math.sin(3*t+.3))")
    )
    java_blind = (COMSOL_DIR / "ComsolBlind.java").read_text(encoding="utf-8")
    if java_ref != java_blind:
        raise AssertionError("ComsolBlind.java differs from ComsolExp1.java beyond class name and cavity radius!")
    return dict(cpp_only_radius_changed=True, cpp_changed_line=changed_lines[0], java_only_radius_changed=True)


def verify_blind_geometry() -> dict:
    """Certify analytic bounds, area, perimeter, and curvature sign changes for the 4-lobed cavity."""
    t = angles(2048)
    r, q, H, x, y, tx, ty = geom_4lobe(t)
    lo = 0.44 * (1.0 - 0.16 - 0.11)
    hi = 0.44 * (1.0 + 0.16 + 0.11)
    cavity_area = PI * 0.44**2 * (1.0 + (0.16**2 + 0.11**2) / 2.0)
    perimeter = float(2.0 * PI * q.mean())
    nchange = int(np.sum(np.signbit(H) != np.signbit(np.roll(H, 1))))
    total_curv = float(2.0 * PI * np.mean(H * q))

    assert 0.0 < lo <= float(r.min()) <= float(r.max()) <= hi < 0.65 < 1.0 and lo**2 > 0.065
    assert max(float(np.abs(x).max()), float(np.abs(y).max())) < 0.65
    assert float(H.min()) < 0.0 < float(H.max()) and nchange >= 2
    assert abs(total_curv + 2.0 * PI) < 1e-12
    assert abs(PI * float(np.mean(r * r)) - cavity_area) < 1e-14
    assert float(np.max(np.abs(tx * tx + ty * ty - 1.0))) < 1e-14

    return dict(
        r_min=float(r.min()),
        r_max=float(r.max()),
        H_min=float(H.min()),
        H_max=float(H.max()),
        H_sign_changes=nchange,
        area=float(PI - cavity_area),
        inner_perimeter=perimeter,
        integrated_signed_curvature=total_curv,
    )


def verify_blind_all(*, ckpt_path: str | Path | None = None, n_kernel_points: int = 2000) -> dict:
    """Run all blind 4-lobe cavity audits against locked COMSOL P4 and 16-seed references."""
    src_diff = verify_source_isolation()
    geo = verify_blind_geometry()
    com = verify_comsol_reference("4lobe")
    ker = check_kernels(blind=True, n_points=n_kernel_points)

    ood = json.loads((REF_DIR / "blind_ood.json").read_text(encoding="utf-8"))
    zero = np.load(REF_DIR / "blind_zero.npz")
    gt = np.load(REF_DIR / "blind_gt.npz")
    mask = gt["mask"]
    x, y = gt["X"][mask], gt["Y"][mask]
    np.testing.assert_allclose(rel(spline.evaluate(zero["c"][0], x, y)[0], gt["U"][mask]), ood["u"], rtol=1e-11, atol=1e-12)
    np.testing.assert_allclose(rel(spline.evaluate(zero["c"][1], x, y)[0], gt["L"][mask]), ood["lambda"], rtol=1e-11, atol=1e-12)

    live_prior_verified = False
    cand = Path(ckpt_path) if ckpt_path is not None else (CKPT_DIR / "prior.pt")
    if cand.is_dir():
        cand = cand / "prior.pt"
    if cand.is_file():
        from ..prior import Inference, score

        model = Inference(cand, cavity="4lobe")
        np.testing.assert_allclose(zero["raw"], model.zero(), rtol=1e-5, atol=2e-6)
        live_score = score(zero["c"], cavity="4lobe")
        for k in ("u", "lambda", "psi"):
            np.testing.assert_allclose(live_score[k], ood[k], rtol=1e-11, atol=1e-12)
        live_prior_verified = True

    bm = json.loads((REF_DIR / "blind_metrics.json").read_text(encoding="utf-8"))
    summary = json.loads((REF_DIR / "summary.json").read_text(encoding="utf-8"))["blind_four_lobe"]["v2b_k16_gridreuse"]
    assert bm["all_checks_pass"] is True
    assert summary["psi_mse_vr"] > 20.0 and summary["lambda_mse_vr"] > 20.0

    return dict(
        source_isolation=src_diff,
        geometry=geo,
        comsol_4lobe=com,
        kernel_4lobe_max_err=max(v for k, v in ker.items() if k.startswith("max_") or k.startswith("radius_")),
        live_prior_verified=live_prior_verified,
        blind_gridreuse_k16=dict(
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


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt-dir", type=Path, default=CKPT_DIR)
    ap.add_argument("--n-kernel-points", type=int, default=2000)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    rep = verify_blind_all(ckpt_path=args.ckpt_dir, n_kernel_points=args.n_kernel_points)
    if args.out is not None:
        savejson(args.out, rep)
    print(json.dumps(rep, indent=2))


__all__ = ["verify_blind_all", "verify_blind_geometry", "verify_source_isolation"]

if __name__ == "__main__":
    main()
