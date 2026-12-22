"""Generate COMSOL 6.2 Java verifiers and parse COMSOL P2-FEM logs for V100 copper heatsinks.

Usage:
  1. Generate Java:
     python -m experiments.v100_heatsink_3d.verify_comsol --kind fin|pin --name <name> --generate
  2. Compile & Run COMSOL 6.2 (requires a licensed local COMSOL 6.2 installation):
     comsol compile <Verify_*.java>
     comsol batch -inputfile <Verify_*.class> -nosave > comsol.log
  3. Parse & Verify Constraints + Metal Parity:
     python -m experiments.v100_heatsink_3d.verify_comsol --kind fin|pin --name <name> --parse comsol.log
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re

import numpy as np

from .common import parse_comsol_log
from .comsol_verify.run_comsol_fins import generate_comsol_java
from .comsol_verify.run_comsol_pins import generate_comsol_pin_java
from .parametric_fins import FinDesignConfig, FinParams, compute_fin_geometry
from .parametric_pins import PinDesignConfig, PinParams, compute_pin_geometry

SUITE_DIR = Path(__file__).resolve().parent


def safe_class_name(prefix: str, name: str) -> str:
    clean = re.sub(r"[^A-Za-z0-9_]", "_", name)
    return f"{prefix}_{clean}"


def materialize_best_if_needed(kind: str, npz_path: Path, json_path: Path, out_dir: Path, tag: str) -> tuple[Path, Path]:
    """Create a temporary npz/json where ``best_*`` is promoted to primary keys."""
    d = np.load(npz_path)
    meta = json.loads(json_path.read_text(encoding="utf-8"))
    sub_npz = out_dir / f"{tag}.npz"
    sub_json = out_dir / f"{tag}.json"
    meta_sub = dict(meta)
    meta_sub["name"] = tag
    if kind == "fin":
        np.savez(
            sub_npz,
            c_modes=d["best_c_modes"],
            w_modes=d["best_w_modes"],
            hb_modes=d["best_hb_modes"],
            ht_modes=d["best_ht_modes"],
        )
    else:
        np.savez(
            sub_npz,
            cx=d["best_cx"],
            cy=d["best_cy"],
            w_modes=d["best_w_modes"],
            h_modes=d["best_h_modes"],
            w_ij=d["best_w_ij"],
            h_ij=d["best_h_ij"],
        )
    if "metal_best_eval" in meta:
        meta_sub["vol_cm3"] = meta["metal_best_eval"]["vol_cm3"]
        meta_sub["metal_final_tmax_c"] = meta["metal_best_eval"]["tmax_c"]
        meta_sub["metal_final_lse_c"] = meta["metal_best_eval"]["lse_c"]
    sub_json.write_text(json.dumps(meta_sub, indent=2) + "\n", encoding="utf-8")
    return sub_npz, sub_json


def check_constraints(kind: str, npz_path: Path, json_path: Path) -> dict[str, object]:
    """Verify strict engineering & copper volume ceiling constraints (V <= 21.60 cm^3)."""
    d = np.load(npz_path)
    meta = json.loads(json_path.read_text(encoding="utf-8"))
    if kind == "fin":
        cfg = FinDesignConfig(**meta["config"])
        p = FinParams(c_modes=d["c_modes"], w_modes=d["w_modes"], hb_modes=d["hb_modes"], ht_modes=d["ht_modes"])
        g = compute_fin_geometry(p, cfg)
        ok = (
            g.volume_cm3 <= 21.60 + 1e-3
            and g.min_gap_mm >= 1.0 - 1e-3
            and g.min_width_mm >= 1.0 - 1e-3
            and g.max_width_mm <= 2.6 + 1e-3
            and g.min_htop_mm >= 6.0 - 1e-2
            and g.max_htop_mm <= 15.0 + 1e-2
            and abs(g.min_hbase_mm - 3.0) < 1e-3
            and abs(g.max_hbase_mm - 3.0) < 1e-3
        )
        return {
            "all_ok": bool(ok),
            "vol_cm3": g.volume_cm3,
            "area_ratio": g.area_ratio,
            "min_gap_mm": g.min_gap_mm,
            "min_width_mm": g.min_width_mm,
            "max_width_mm": g.max_width_mm,
            "min_htop_mm": g.min_htop_mm,
            "max_htop_mm": g.max_htop_mm,
            "min_hbase_mm": g.min_hbase_mm,
            "max_hbase_mm": g.max_hbase_mm,
        }

    cfg = PinDesignConfig(**meta["config"])
    p = PinParams(cx=d["cx"], cy=d["cy"], w_modes=d["w_modes"], h_modes=d["h_modes"])
    g = compute_pin_geometry(p, cfg)
    xx, yy = np.meshgrid(p.cx, p.cy, indexing="ij")
    x_l = xx - 0.5 * g.w_ij
    x_r = xx + 0.5 * g.w_ij
    y_b = yy - 0.5 * g.w_ij
    y_t = yy + 0.5 * g.w_ij
    g_int_x = float(np.min(x_l[1:, :] - x_r[:-1, :]) * 1e3)
    g_int_y = float(np.min(y_b[:, 1:] - y_t[:, :-1]) * 1e3)
    g_wall_x = float(min(np.min(x_l[0, :]), np.min(cfg.lx - x_r[-1, :])) * 1e3)
    g_wall_y = float(min(np.min(y_b[:, 0]), np.min(cfg.ly - y_t[:, -1])) * 1e3)
    g_wall_min = min(g_wall_x, g_wall_y)
    g_int_min = min(g_int_x, g_int_y)
    ok = (
        g.volume_cm3 <= 21.60 + 1e-3
        and g_int_min >= 1.0 - 1e-3
        and g_wall_min >= 0.8 - 1e-3
        and g.min_w_mm >= 1.2 - 1e-3
        and g.max_w_mm <= 3.0 + 1e-3
        and g.min_h_mm >= 5.0 - 1e-2
        and g.max_h_mm <= 15.0 + 1e-2
    )
    return {
        "all_ok": bool(ok),
        "vol_cm3": g.volume_cm3,
        "area_ratio": g.area_ratio,
        "min_gap_int_mm": g_int_min,
        "min_gap_wall_mm": g_wall_min,
        "min_gap_x_mm": g.min_gap_x_mm,
        "min_gap_y_mm": g.min_gap_y_mm,
        "min_w_mm": g.min_w_mm,
        "max_w_mm": g.max_w_mm,
        "min_h_mm": g.min_h_mm,
        "max_h_mm": g.max_h_mm,
    }


def merge_comsol_bundle(
    *,
    designs_dir: Path,
    comsol_dir: Path,
    bundle_dir: Path,
    base_data_dir: Path = SUITE_DIR / "data",
    fallback_locked_comsol: bool = False,
) -> Path:
    """Build a self-contained matched-pairs bundle dir from freshly optimized designs & COMSOL results.

    Starts from the classical baseline COMSOL entries in ``base_data_dir`` and replaces
    ``drwalk_15fin_matched`` and ``drwalk_15x15pin_matched`` with freshly verified COMSOL 6.2
    results in ``comsol_dir`` (or retains locked COMSOL grids if ``fallback_locked_comsol=True``).
    Also stages ``drwalk_15fin_final.{npz,json}`` and ``drwalk_15x15pin_final.{npz,json}`` from
    ``designs_dir`` into ``bundle_dir`` without mutating ``base_data_dir``.
    """
    import shutil

    bundle_dir.mkdir(parents=True, exist_ok=True)
    bundle_meta = json.loads((base_data_dir / "v100_matched_pairs_comsol.json").read_text(encoding="utf-8"))
    with np.load(base_data_dir / "v100_matched_pairs_comsol.npz") as base_npz:
        bundle_grids = {k: base_npz[k].copy() for k in base_npz.files}

    for stem in ("drwalk_15fin_final", "drwalk_15x15pin_final"):
        for ext in (".npz", ".json"):
            src = designs_dir / f"{stem}{ext}"
            if src.is_file():
                shutil.copy2(src, bundle_dir / f"{stem}{ext}")

    mapping = (
        ("drwalk_15fin_final", "drwalk_15fin_matched", "fpfhs_15y"),
        ("drwalk_15x15pin_final", "drwalk_15x15pin_matched", "pfhs_15x15"),
    )
    for stem, comsol_key, base_key in mapping:
        cjson = comsol_dir / f"{stem}_comsol.json"
        cnpz = comsol_dir / f"{stem}_comsol.npz"
        if cjson.is_file() and cnpz.is_file():
            rec = json.loads(cjson.read_text(encoding="utf-8"))
            with np.load(cnpz) as gz:
                grid = gz["tbot_comsol_c"].copy()
            base_rec = bundle_meta[base_key]
            grid_tmax = float(np.max(grid))
            grid_tmin = float(np.min(grid))
            merged_entry = {
                "source_tag": stem,
                "tmax_c": float(rec["tmax_c"]),
                "tmin_c": grid_tmin,
                "delta_t_k": float(grid_tmax - grid_tmin),
                "pout_w": float(rec["pout_w"]),
                "area_ratio": float(rec["area_ratio"]),
                "vol_cm3": float(rec["vol_cm3"]),
                "sec": float(rec.get("sec", 0.0)),
                "lse_c": float(rec["lse_c"]),
                "grid_tmax_c": grid_tmax,
                "grid_tmin_c": grid_tmin,
                "delta_tmax_vs_matched_k": float(rec["tmax_c"] - base_rec["tmax_c"]),
                "delta_lse_vs_matched_k": float(rec["lse_c"] - base_rec["lse_c"]),
                "delta_vol_pct_vs_matched": float(
                    (rec["vol_cm3"] - base_rec["vol_cm3"]) / base_rec["vol_cm3"] * 100.0
                ),
                "constraints": rec.get("constraints", {}),
                "comsol_freshly_verified": True,
            }
            if comsol_key == "drwalk_15fin_matched" and "nupfhs_dense" in bundle_meta:
                merged_entry["delta_tmax_vs_nupfhs_k"] = float(
                    rec["tmax_c"] - bundle_meta["nupfhs_dense"]["tmax_c"]
                )
            bundle_meta[comsol_key] = merged_entry
            bundle_grids[comsol_key] = grid
        elif not fallback_locked_comsol:
            raise FileNotFoundError(
                f"Fresh COMSOL outputs missing for {stem}: expected {cjson} and {cnpz}"
            )

    out_json = bundle_dir / "v100_matched_pairs_comsol.json"
    out_npz = bundle_dir / "v100_matched_pairs_comsol.npz"
    out_json.write_text(json.dumps(bundle_meta, indent=2) + "\n", encoding="utf-8")
    np.savez_compressed(out_npz, **bundle_grids)
    print(f"Merged V100 COMSOL bundle -> {bundle_dir}", flush=True)
    return out_json


def main() -> None:
    ap = argparse.ArgumentParser(description="COMSOL 6.2 Java generator & log parser for V100 heatsinks")
    ap.add_argument("--kind", choices=["fin", "pin"], default=None)
    ap.add_argument("--name", type=str, default=None)
    ap.add_argument("--data-dir", type=Path, default=SUITE_DIR / "data")
    ap.add_argument("--out-dir", type=Path, default=SUITE_DIR / "outputs" / "comsol")
    ap.add_argument("--use-best", action="store_true")
    ap.add_argument("--generate", action="store_true")
    ap.add_argument("--parse", type=str, default=None)
    ap.add_argument("--merge-bundle", type=Path, default=None, help="Assemble matched-pairs bundle dir from fresh designs & COMSOL")
    ap.add_argument("--designs-dir", type=Path, default=None, help="Directory containing freshly optimized fin/pin npz+json")
    ap.add_argument("--comsol-dir", type=Path, default=None, help="Directory containing freshly parsed *_comsol.{json,npz}")
    ap.add_argument("--fallback-locked-comsol", action="store_true", help="Allow locked COMSOL grids when --skip-comsol is used")
    args = ap.parse_args()

    if args.merge_bundle is not None:
        merge_comsol_bundle(
            designs_dir=args.designs_dir or args.data_dir,
            comsol_dir=args.comsol_dir or args.out_dir,
            bundle_dir=args.merge_bundle,
            fallback_locked_comsol=args.fallback_locked_comsol,
        )
        return

    if not args.kind or not args.name:
        ap.error("--kind and --name are required unless --merge-bundle is specified")

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    base_npz = args.data_dir / f"{args.name}.npz"
    base_json = args.data_dir / f"{args.name}.json"
    tag = f"{args.name}_best" if args.use_best else args.name
    cls_name = safe_class_name("VerifyDRWalk", tag)
    java_path = out_dir / f"{cls_name}.java"

    if args.use_best:
        npz_use, json_use = materialize_best_if_needed(args.kind, base_npz, base_json, out_dir, tag)
    else:
        npz_use, json_use = base_npz, base_json

    if args.generate:
        if args.kind == "fin":
            generate_comsol_java(npz_use, json_use, java_path, class_name=cls_name, n_poly_y=41, mesh_size=5)
        else:
            generate_comsol_pin_java(npz_use, json_use, java_path, class_name=cls_name, mesh_size=5)
        print(f"JAVA_PATH={java_path}")

    if args.parse:
        parsed = parse_comsol_log(Path(args.parse).read_text(encoding="utf-8"))
        s = parsed["summary"]
        grid = parsed["grid"]
        meta = json.loads(json_use.read_text(encoding="utf-8"))
        chk = check_constraints(args.kind, npz_use, json_use)

        ref_tmax = 63.14883 if args.kind == "fin" else 63.88135
        ref_lse = 59.38159293498202 if args.kind == "fin" else 59.94814619338675
        metal_tmax = float(meta["metal_final_tmax_c"])
        metal_lse = float(meta["metal_final_lse_c"])

        rec = {
            **s,
            "kind": args.kind,
            "tag": tag,
            "delta_tmax_vs_matched_k": float(s["tmax_c"] - ref_tmax),
            "delta_lse_vs_matched_k": float(s["lse_c"] - ref_lse),
            "delta_vol_pct_vs_2160": float((s["vol_cm3"] - 21.60) / 21.60 * 100.0),
            "metal_512_tmax_c": metal_tmax,
            "metal_512_lse_c": metal_lse,
            "metal_minus_comsol_tmax_k": float(metal_tmax - s["tmax_c"]),
            "metal_minus_comsol_lse_k": float(metal_lse - s["lse_c"]),
            "p_out_err_w": float(abs(s["pout_w"] - 249.0)),
            "constraints": chk,
        }
        out_cjson = out_dir / f"{tag}_comsol.json"
        out_cnpz = out_dir / f"{tag}_comsol.npz"
        out_cjson.write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
        np.savez_compressed(out_cnpz, tbot_comsol_c=grid)

        print(
            f"\n[COMSOL 6.2 P2-FEM VERIFIED: {tag}]\n"
            f"  T_max    = {s['tmax_c']:.4f} C (vs matched: {rec['delta_tmax_vs_matched_k']:+.3f} K)\n"
            f"  LSE(2K)  = {s['lse_c']:.4f} C (vs matched: {rec['delta_lse_vs_matched_k']:+.3f} K)\n"
            f"  Volume   = {s['vol_cm3']:.4f} cm^3 ({rec['delta_vol_pct_vs_2160']:+.2f}% vs 21.60 cm^3) | Area = {s['area_ratio']:.3f}x\n"
            f"  P_out    = {s['pout_w']:.6f} W (err={rec['p_out_err_w']:.2e} W)\n"
            f"  ConstrOK = {chk['all_ok']}"
        )


if __name__ == "__main__":
    main()
