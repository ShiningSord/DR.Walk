"""Full-domain 168-sensor 2048-walk unbiased cross-fit Metal WoSt vs. COMSOL 6.2 parity audit.

Evaluates the locked final-step V100 copper heatsink designs (Tab. 9):
  - 15-Fin:    data/drwalk_15fin_final.{npz,json}       (step 52)
  - 15x15-Pin: data/drwalk_15x15pin_final.{npz,json}    (step 40)
against the locked COMSOL 6.2 P2-FEM grids in ``data/v100_matched_pairs_comsol.{json,npz}``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .common import (
    build_obs_symmetry_maps,
    eval_cv_crossfit,
    symmetrize_obs_field,
)
from .fem_oracle import HeatsinkSpec
from .heatsink_adjoint import BottomObsGrid
from .metal import HeatsinkProblem, metal_device_info, pack_macros
from .parametric_fins import (
    FinDesignConfig,
    FinParams,
    build_fin_lbvh,
    build_homogenized_fin_spline,
    compute_fin_geometry,
)
from .parametric_pins import (
    PinDesignConfig,
    PinParams,
    build_homogenized_pin_spline,
    build_pin_lbvh,
    compute_pin_geometry,
)

SUITE_DIR = Path(__file__).resolve().parent
DATA_DIR = SUITE_DIR / "data"


def bilinear_interp_grid65(grid: np.ndarray, xy_dimless: np.ndarray) -> np.ndarray:
    """Bilinearly interpolate a (65, 65) COMSOL grid on [0, 1]^2 to sensor coordinates (M, 2)."""
    n = grid.shape[0] - 1
    fx = np.clip(xy_dimless[:, 0] * n, 0.0, float(n))
    fy = np.clip(xy_dimless[:, 1] * n, 0.0, float(n))
    ix0 = np.minimum(np.floor(fx).astype(np.int64), n - 1)
    iy0 = np.minimum(np.floor(fy).astype(np.int64), n - 1)
    tx = fx - ix0
    ty = fy - iy0
    v00 = grid[ix0, iy0]
    v10 = grid[ix0 + 1, iy0]
    v01 = grid[ix0, iy0 + 1]
    v11 = grid[ix0 + 1, iy0 + 1]
    return (
        (1.0 - tx) * (1.0 - ty) * v00
        + tx * (1.0 - ty) * v10
        + (1.0 - tx) * ty * v01
        + tx * ty * v11
    )


def evaluate_design(
    *,
    kind: str,
    name: str,
    comsol_key: str,
    data_dir: Path,
    comsol_meta: dict,
    comsol_grid: np.ndarray,
    spec_std: HeatsinkSpec,
    obs: BottomObsGrid,
    obs_sym_maps: tuple[np.ndarray, np.ndarray, np.ndarray],
    prob_kw: dict,
    walks: int = 2048,
    seed: int = 20261219,
    backend: str = "metal",
) -> dict[str, object]:
    npz_path = data_dir / f"{name}.npz"
    json_path = data_dir / f"{name}.json"

    d = np.load(npz_path)
    meta = json.loads(json_path.read_text(encoding="utf-8"))

    if kind == "fin":
        cfg = FinDesignConfig(**meta["config"])
        params = FinParams(
            c_modes=d["c_modes"],
            w_modes=d["w_modes"],
            hb_modes=d["hb_modes"],
            ht_modes=d["ht_modes"],
        )
        geom = compute_fin_geometry(params, cfg)
        mesh = build_fin_lbvh(geom)
        spline = build_homogenized_fin_spline(params, cfg, spec_std)
    elif kind == "pin":
        cfg = PinDesignConfig(**meta["config"])
        params = PinParams(
            cx=d["cx"],
            cy=d["cy"],
            w_modes=d["w_modes"],
            h_modes=d["h_modes"],
        )
        geom = compute_pin_geometry(params, cfg)
        mesh = build_pin_lbvh(geom)
        spline = build_homogenized_pin_spline(geom, spec_std)
    else:
        raise ValueError(f"Unknown kind: {kind}")

    prob = HeatsinkProblem.from_spec(spec_std, **prob_kw)
    macros_buf = pack_macros(spec_std.macros(), spec_std)

    res = eval_cv_crossfit(
        prob,
        mesh,
        obs.points_3d_dimless,
        walks,
        spline=spline,
        macros=macros_buf,
        seed=seed,
        stream=0,
        backend=backend,
    )

    th_raw = np.asarray(res.mean, dtype=np.float64)
    th_sym = symmetrize_obs_field(th_raw, obs_sym_maps)

    lse2_raw, tmax_raw, _ = obs.lse_and_adjoint_grid(th_raw, 2.0)
    lse1_raw, _, _ = obs.lse_and_adjoint_grid(th_raw, 1.0)
    lse2_sym, tmax_sym, _ = obs.lse_and_adjoint_grid(th_sym, 2.0)
    lse1_sym, _, _ = obs.lse_and_adjoint_grid(th_sym, 1.0)

    comsol_at_obs_c = bilinear_interp_grid65(comsol_grid, obs.cell_centers_xy_dimless)
    comsol_at_obs_th = comsol_at_obs_c - 45.0
    comsol_obs_lse2, comsol_obs_tmax, _ = obs.lse_and_adjoint_grid(comsol_at_obs_th, 2.0)

    metal_raw_c = 45.0 + th_raw
    metal_sym_c = 45.0 + th_sym
    err_raw = metal_raw_c - comsol_at_obs_c
    err_sym = metal_sym_c - comsol_at_obs_c

    metal_tmax_c = 45.0 + tmax_raw
    metal_lse_c = 45.0 + lse2_raw
    metal_sym_tmax_c = 45.0 + tmax_sym
    metal_sym_lse_c = 45.0 + lse2_sym

    comsol_tmax_c = float(comsol_meta["tmax_c"])
    comsol_lse_c = float(comsol_meta["lse_c"])

    return {
        "name": name,
        "comsol_key": comsol_key,
        "kind": kind,
        "final_step": int(meta["history"][-1]["step"]),
        "n_sensors": int(len(obs.points_3d_dimless)),
        "walks_per_sensor": int(walks),
        "estimator": "eval_cv_crossfit_2half_unbiased",
        "seed": int(seed),
        "elapsed_s": float(res.elapsed_s),
        "var_reduction": float(res.var_reduction),
        "beta_mean": float(res.beta_mean),
        "mean_steps": float(res.mean_steps),
        "truncations": int(res.truncations),
        "bad_weights": int(res.bad_weights),
        "mean_sensor_se_k": float(np.mean(res.stderr)),
        "max_sensor_se_k": float(np.max(res.stderr)),
        "comsol_tmax_c": comsol_tmax_c,
        "comsol_lse_c": comsol_lse_c,
        "comsol_grid_tmax_c": float(comsol_meta["grid_tmax_c"]),
        "comsol_grid_tmin_c": float(comsol_meta["grid_tmin_c"]),
        "comsol_delta_t_k": float(comsol_meta["grid_tmax_c"] - comsol_meta["grid_tmin_c"]),
        "comsol_obs168_tmax_c": float(45.0 + comsol_obs_tmax),
        "comsol_obs168_lse_c": float(45.0 + comsol_obs_lse2),
        "metal2048_tmax_c": float(metal_tmax_c),
        "metal2048_lse_c": float(metal_lse_c),
        "metal2048_lse_tau1_c": float(45.0 + lse1_raw),
        "metal2048_minus_comsol_tmax_k": float(metal_tmax_c - comsol_tmax_c),
        "metal2048_minus_comsol_lse_k": float(metal_lse_c - comsol_lse_c),
        "metal2048_minus_comsol_obs168_tmax_k": float(metal_tmax_c - (45.0 + comsol_obs_tmax)),
        "metal2048_minus_comsol_obs168_lse_k": float(metal_lse_c - (45.0 + comsol_obs_lse2)),
        "obs168_rmse_k": float(np.sqrt(np.mean(err_raw ** 2))),
        "obs168_mae_k": float(np.mean(np.abs(err_raw))),
        "obs168_mean_bias_k": float(np.mean(err_raw)),
        "metal2048_sym_tmax_c": float(metal_sym_tmax_c),
        "metal2048_sym_lse_c": float(metal_sym_lse_c),
        "metal2048_sym_lse_tau1_c": float(45.0 + lse1_sym),
        "metal2048_sym_minus_comsol_tmax_k": float(metal_sym_tmax_c - comsol_tmax_c),
        "metal2048_sym_minus_comsol_lse_k": float(metal_sym_lse_c - comsol_lse_c),
        "metal2048_sym_minus_comsol_obs168_tmax_k": float(metal_sym_tmax_c - (45.0 + comsol_obs_tmax)),
        "metal2048_sym_minus_comsol_obs168_lse_k": float(metal_sym_lse_c - (45.0 + comsol_obs_lse2)),
        "obs168_sym_rmse_k": float(np.sqrt(np.mean(err_sym ** 2))),
        "obs168_sym_mae_k": float(np.mean(np.abs(err_sym))),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Metal WoSt vs COMSOL 6.2 parity audit for V100 heatsinks")
    ap.add_argument("--data-dir", type=Path, default=DATA_DIR)
    ap.add_argument("--walks", type=int, default=2048)
    ap.add_argument("--backend", choices=("metal", "cpu"), default="metal")
    ap.add_argument("--out", type=Path, default=SUITE_DIR / "outputs" / "parity" / "metal2048_parity.json")
    args = ap.parse_args()

    spec_std = HeatsinkSpec(h0=0.006, h_min=0.003, h_max=0.015, lse_tau=2.0)
    obs = BottomObsGrid.build(spec_std, res_x=24, res_y=24)
    obs_sym_maps = build_obs_symmetry_maps(obs)
    prob_kw = dict(flat_radius_bot=0.15, flat_radius_top=0.06, max_steps=32768)

    comsol_bundle = json.loads((args.data_dir / "v100_matched_pairs_comsol.json").read_text(encoding="utf-8"))
    comsol_grids = np.load(args.data_dir / "v100_matched_pairs_comsol.npz")

    dev = metal_device_info() if args.backend == "metal" else "cpu"
    print(f"Parity audit device: {dev} (walks={args.walks})", flush=True)

    fin_rec = evaluate_design(
        kind="fin",
        name="drwalk_15fin_final",
        comsol_key="drwalk_15fin_matched",
        data_dir=args.data_dir,
        comsol_meta=comsol_bundle["drwalk_15fin_matched"],
        comsol_grid=comsol_grids["drwalk_15fin_matched"],
        spec_std=spec_std,
        obs=obs,
        obs_sym_maps=obs_sym_maps,
        prob_kw=prob_kw,
        walks=args.walks,
        seed=20261219,
        backend=args.backend,
    )
    pin_rec = evaluate_design(
        kind="pin",
        name="drwalk_15x15pin_final",
        comsol_key="drwalk_15x15pin_matched",
        data_dir=args.data_dir,
        comsol_meta=comsol_bundle["drwalk_15x15pin_matched"],
        comsol_grid=comsol_grids["drwalk_15x15pin_matched"],
        spec_std=spec_std,
        obs=obs,
        obs_sym_maps=obs_sym_maps,
        prob_kw=prob_kw,
        walks=args.walks,
        seed=20261220,
        backend=args.backend,
    )

    payload = {
        "device": dev,
        "protocol": {
            "n_sensors": int(len(obs.points_3d_dimless)),
            "obs_grid": "24x24_chiplets",
            "walks_per_sensor": int(args.walks),
            "estimator": "eval_cv_crossfit_2half_unbiased",
            "problem_kwargs": prob_kw,
        },
        "drwalk_15fin_final": fin_rec,
        "drwalk_15x15pin_final": pin_rec,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    for rec in (fin_rec, pin_rec):
        print(
            f"\n[{rec['name']} (step {rec['final_step']}, {rec['elapsed_s']:.2f}s, "
            f"SE={rec['mean_sensor_se_k']:.3f} K, VR={rec['var_reduction']:.2f}x, beta={rec['beta_mean']:.3f})]\n"
            f"  COMSOL 6.2     : Tmax={rec['comsol_tmax_c']:.4f} C | LSE(2K)={rec['comsol_lse_c']:.4f} C | DeltaT={rec['comsol_delta_t_k']:.4f} K\n"
            f"  Metal raw      : Tmax={rec['metal2048_tmax_c']:.4f} C (diff={rec['metal2048_minus_comsol_tmax_k']:+.4f} K)\n"
            f"                   168-sensor RMSE={rec['obs168_rmse_k']:.4f} K | MAE={rec['obs168_mae_k']:.4f} K\n"
            f"  Metal sym4     : Tmax={rec['metal2048_sym_tmax_c']:.4f} C (diff={rec['metal2048_sym_minus_comsol_tmax_k']:+.4f} K)\n"
            f"                   168-sensor RMSE={rec['obs168_sym_rmse_k']:.4f} K"
        )
    print(f"\nSaved: {args.out}")


if __name__ == "__main__":
    main()
