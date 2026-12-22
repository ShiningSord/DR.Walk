#!/usr/bin/env python3
"""Independent Blind Walk Audit & 3D Geometric Evaluation for Sculpted Meshes (Tab. 4, App. D.2).

Evaluates any saved sculpting checkpoint directory (`pct100_{I,C,M,L}.obj`) using:
  1. Independent 2,048-walk FVM-CV outer-box thermal MSE (debiased U-statistic)
  2. Independent 4,096-walk raw zero-prior audit (`raw4k`) + area-weighted z-score
  3. 128^3 exact signed-distance volumetric IoU across all 4 letters (I, C, M, L)
  4. 20,000-sample symmetric surface Chamfer distance (CD, mm) and 99th-percentile Hausdorff (H99)
  5. Topology & geometry audit: watertightness, Euler genus-0, dihedral folds, self-intersections,
     minimum triangle angle, and strict edge-to-interior triangle crossing pairs
  6. Optional frozen FNO / ResUNet surrogate MSE & mirage ratio (`True MSE / Surrogate MSE`)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import secrets
import tempfile
import time

import numpy as np
import torch

from drwalk.mesh_opt import (
    chamfer_distance_3d,
    count_crossing_triangle_pairs,
    count_dihedral_folds,
    count_self_intersections,
    mesh_topology_stats,
    min_triangle_angle_deg,
    volumetric_iou_3d,
)
from drwalk.metal import ICMLProblem, LBVH, build_scene_lbvhs, cross_fit_cv, metal_device_info

from . import CHECKPOINTS_DIR
from .adjoint import (
    CVPolicy,
    compute_debiased_loss_stats,
    eval_box_faces_cv_chunked,
    eval_box_faces_raw_chunked,
)
from .checkpoints.setup_checkpoints import resolve_checkpoint
from .models import (
    CoarseFVMOperator,
    FastSurrogateEvaluator,
    load_primal_fno_checkpoint,
    load_primal_resunet_checkpoint,
)
from .scene import (
    FACE_SUFFIXES,
    FourPhysicsScene,
    LETTER_NAMES,
    letter_iou_bounds,
    load_gt_meshes,
    load_obj,
    load_reference_observations,
    split_box_faces,
)

FVM_GRID: tuple[int, int, int] = (108, 18, 36)
CV_WALKS_DEFAULT = 2048
RAW_WALKS_DEFAULT = 4096
CV_STREAM = 7
RAW_STREAM = 8
CHUNK_SIZE = 1024
CG_RTOL = 1e-7
SLOT_SRC_MULT = 3
BETA_MAX = 1.25
IOU_RES_DEFAULT = 128
CD_SAMPLES_DEFAULT = 20_000
CD_SEED = 17181
MIN_DIHEDRAL_DOT = -0.85

Meshes = dict[str, tuple[np.ndarray, np.ndarray]]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_all_letters_iou(
    scene: FourPhysicsScene,
    meshes: Meshes,
    gt_lvs: dict[str, LBVH],
    *,
    res: int = IOU_RES_DEFAULT,
    backend: str = "metal",
) -> dict[str, float]:
    out: dict[str, float] = {}
    for idx, letter in enumerate(LETTER_NAMES):
        v, f = meshes[letter]
        lv = LBVH.build(v, f)
        lo, hi = letter_iou_bounds(scene, idx)
        out[letter] = volumetric_iou_3d(lv, gt_lvs[letter], bounds_lo=lo, bounds_hi=hi, res=res, backend=backend)
    out["mean"] = float(sum(out[k] for k in LETTER_NAMES) / len(LETTER_NAMES))
    return out


def _geometry_audit(
    scene: FourPhysicsScene,
    meshes: Meshes,
    gt_meshes: Meshes,
    gt_lvs: dict[str, LBVH],
    *,
    iou_res: int,
    cd_samples: int,
    backend: str,
) -> dict[str, object]:
    iou = compute_all_letters_iou(scene, meshes, gt_lvs, res=iou_res, backend=backend)
    cd: dict[str, float] = {}
    h99: dict[str, float] = {}
    topology: dict[str, dict[str, object]] = {}
    crossings: dict[str, int] = {}

    for k in LETTER_NAMES:
        v, f = meshes[k]
        dist = chamfer_distance_3d(v, f, *gt_meshes[k], n_samples=cd_samples, seed=CD_SEED)
        cd[k] = 1000.0 * float(dist["chamfer_l1"])
        h99[k] = 1000.0 * float(dist["hausdorff_99"])
        tp = mesh_topology_stats(v, f)
        topology[k] = {
            "V": int(len(v)),
            "F": int(len(f)),
            "watertight": bool(tp["watertight"]),
            "euler": int(tp["euler"]),
            "folds": int(count_dihedral_folds(v, f, min_dihedral_dot=MIN_DIHEDRAL_DOT)),
            "self_intersections": int(count_self_intersections(v, f, backend=backend)),
            "min_angle_deg": min_triangle_angle_deg(v, f),
        }
        n_cross, _ = count_crossing_triangle_pairs(v, f)
        crossings[k] = int(n_cross)

    letters = topology.values()
    return {
        "iou": iou,
        "chamfer_l1_mm": math.fsum(cd.values()) / len(cd),
        "chamfer_l1_mm_per_letter": cd,
        "hausdorff_99_mm": math.fsum(h99.values()) / len(h99),
        "hausdorff_99_mm_per_letter": h99,
        "all_watertight_genus0": all(t["watertight"] and t["euler"] == 2 for t in letters),
        "total_folds": sum(int(t["folds"]) for t in letters),
        "total_self_intersections": sum(int(t["self_intersections"]) for t in letters),
        "min_triangle_angle_deg": min(float(t["min_angle_deg"]) for t in letters),
        "topology": topology,
        "triangle_pair_audit": {
            "total_crossing_pairs": int(sum(crossings.values())),
            "per_letter": crossings,
        },
    }


def score_meshes_blind(
    scene: FourPhysicsScene,
    meshes: Meshes,
    gt_meshes: Meshes,
    gt_lvs: dict[str, LBVH],
    uref_data: dict[str, np.ndarray | float | int],
    *,
    seed_cv: int,
    seed_raw: int,
    fvm_walks: int = CV_WALKS_DEFAULT,
    raw_walks: int = RAW_WALKS_DEFAULT,
    iou_res: int = IOU_RES_DEFAULT,
    cd_samples: int = CD_SAMPLES_DEFAULT,
    fast_fno: FastSurrogateEvaluator | None = None,
    fast_resunet: FastSurrogateEvaluator | None = None,
    backend: str = "metal",
    return_face_fields: bool = False,
) -> tuple[dict[str, object], dict[str, np.ndarray] | None]:
    """Run blind walk + geometry scoring on a 4-letter mesh set."""
    t0 = time.perf_counter()
    if set(meshes) != set(LETTER_NAMES):
        raise ValueError(f"Expected meshes for {LETTER_NAMES}, got {sorted(meshes.keys())}")
    if min(fvm_walks, raw_walks) < 2:
        raise ValueError("Both CV and raw estimators require at least 2 walks for sample variance")

    policy = CVPolicy.clean(curvature_correction=False)
    prob = ICMLProblem.from_scene(
        scene, center_shell=policy.center_shell, analytic_neumann=policy.analytic_neumann
    )
    u_ref = np.asarray(uref_data["u_ref"], dtype=np.float64).ravel()
    ref_se = np.asarray(uref_data["u_ref_se"], dtype=np.float64).ravel()
    areas = np.asarray(uref_data["areas"], dtype=np.float64).ravel()

    solid, src, lvs = build_scene_lbvhs(scene, meshes)
    op = CoarseFVMOperator(scene, meshes=lvs, grid_shape=FVM_GRID, solver="cg", backend=backend)
    spline, _, cg_iters, _ = op.solve_primal(rtol=CG_RTOL)

    common = dict(
        solid_mesh=solid,
        src_mesh=src,
        slot_src_mult=SLOT_SRC_MULT,
        slot_x_range=scene.source_slot_x_range,
        chunk_size=min(CHUNK_SIZE, max(16, fvm_walks)),
        backend=backend,
    )
    cv = eval_box_faces_cv_chunked(prob, fvm_walks, spline=spline, seed=seed_cv, stream=CV_STREAM, **common)
    if cv.bad_weights or cv.truncations:
        raise RuntimeError(f"FVM-CV evaluation had bad_weights={cv.bad_weights}, truncations={cv.truncations}")
    cf = cross_fit_cv(cv, beta_max=BETA_MAX)
    u_cv, se_cv = cf["estimate"].ravel(), cf["stderr"].ravel()
    loss_cv = compute_debiased_loss_stats(u_cv, se_cv, u_ref, ref_se, areas)

    raw = eval_box_faces_raw_chunked(prob, raw_walks, seed=seed_raw, stream=RAW_STREAM, **common)
    if raw.bad_weights or raw.truncations:
        raise RuntimeError(f"Raw audit had bad_weights={raw.bad_weights}, truncations={raw.truncations}")
    u_raw, se_raw = raw.mean.ravel(), raw.stderr.ravel()
    loss_raw = compute_debiased_loss_stats(u_raw, se_raw, u_ref, ref_se, areas)

    weights = areas / areas.sum()
    delta = float(weights @ (u_cv - u_raw))
    delta_se = math.sqrt(float((weights ** 2) @ (se_cv ** 2 + se_raw ** 2)))
    z = delta / max(delta_se, 1e-30)

    entry: dict[str, object] = {
        "seed_cv": int(seed_cv),
        "seed_raw": int(seed_raw),
        "fvm_walks": int(fvm_walks),
        "raw_walks": int(raw_walks),
        "true_mse_unbiased": float(loss_cv["mse_unbiased"]),
        "true_mse_raw": float(loss_cv["mse_raw"]),
        "true_mse_se": float(loss_cv["mse_se"]),
        "raw_audit_mse_unbiased": float(loss_raw["mse_unbiased"]),
        "raw_audit_mse_se": float(loss_raw["mse_se"]),
        "raw_audit_z": float(z),
        "loss_cv": {
            **loss_cv,
            "walks": int(cv.walks),
            "cg_iterations": int(cg_iters),
            "beta_mean": float(cf["beta_mean"]),
            "vr_walk": float(cf["vr_walk"]),
            "walk_elapsed_s": float(cv.elapsed_s),
        },
        "raw_audit": {
            **loss_raw,
            "walks": int(raw.walks),
            "area_mean_cv_minus_raw": delta,
            "area_mean_diff_se": delta_se,
            "z_area_cv_vs_raw": z,
            "walk_elapsed_s": float(raw.elapsed_s),
        },
        **_geometry_audit(
            scene, meshes, gt_meshes, gt_lvs, iou_res=iou_res, cd_samples=cd_samples, backend=backend
        ),
    }

    if raw_walks == 4096:
        entry["raw4k_mse_unbiased"] = float(loss_raw["mse_unbiased"])
        entry["raw4k_mse_se"] = float(loss_raw["mse_se"])
        entry["raw4k_z"] = float(z)

    if fast_fno is not None:
        _, fno_mse, _ = fast_fno.forward_only(meshes, u_ref)
        entry["fno_surrogate_mse"] = float(fno_mse)
        entry["fno_mirage_ratio"] = float(loss_cv["mse_unbiased"]) / max(float(fno_mse), 1e-15)
    if fast_resunet is not None:
        _, res_mse, _ = fast_resunet.forward_only(meshes, u_ref)
        entry["resunet_surrogate_mse"] = float(res_mse)
        entry["resunet_mirage_ratio"] = float(loss_cv["mse_unbiased"]) / max(float(res_mse), 1e-15)

    entry["eval_s"] = float(time.perf_counter() - t0)

    face_fields = None
    if return_face_fields:
        face_fields = {"flat": u_cv, "se_flat": se_cv}
        for sfx, f_arr in zip(FACE_SUFFIXES, split_box_faces(u_cv, scene)):
            face_fields[sfx] = np.asarray(f_arr, dtype=np.float64)
    return entry, face_fields


def _write_json(path: Path, data: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = json.dumps(data, indent=2, allow_nan=False) + "\n"
    with tempfile.NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8", delete=False) as fh:
        tmp = Path(fh.name)
        fh.write(encoded)
    tmp.replace(path)


def _print_summary_table(models: dict[str, dict[str, object]]) -> None:
    print(
        f"\n{'Method':<22} {'CV MSE':>10} {'Raw MSE':>10} {'z':>6} "
        f"{'IoU':>7} {'CD mm':>7} {'H99 mm':>7}  G0/F/SI  Pairs"
    )
    for key, s in models.items():
        print(
            f"{key:<22} {s['true_mse_unbiased']:10.3e} {s['raw_audit_mse_unbiased']:10.3e} "
            f"{s['raw_audit_z']:+6.2f} {s['iou']['mean']:7.4f} {s['chamfer_l1_mm']:7.2f} "
            f"{s['hausdorff_99_mm']:7.2f}  {'Y' if s['all_watertight_genus0'] else 'N'}"
            f"/{s['total_folds']}/{s['total_self_intersections']}  "
            f"{s['triangle_pair_audit']['total_crossing_pairs']:5d}"
        )


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--runs-dir",
        type=Path,
        required=True,
        help="Directory containing per-method subdirectories with pct100_{I,C,M,L}.obj (or a single method dir)",
    )
    ap.add_argument("--tag", type=str, default="100", help="Checkpoint milestone tag (default: 100)")
    ap.add_argument("--methods", type=str, default="", help="Optional comma-separated method subset (or 'all')")
    ap.add_argument("--fvm-walks", type=int, default=CV_WALKS_DEFAULT)
    ap.add_argument("--raw-walks", type=int, default=RAW_WALKS_DEFAULT)
    ap.add_argument("--iou-res", type=int, default=IOU_RES_DEFAULT)
    ap.add_argument("--cd-samples", type=int, default=CD_SAMPLES_DEFAULT)
    ap.add_argument("--ckpt-dir", type=Path, default=CHECKPOINTS_DIR, help="Optional dir with frozen .pt checkpoints for mirage ratios")
    ap.add_argument("--out", type=Path, default=None, help="Output JSON path (default: <runs-dir>/eval_results.json)")
    ap.add_argument("--save-face-fields", type=Path, default=None, help="Optional .npz path to export evaluated 6-face fields")
    ap.add_argument("--backend", type=str, default="metal", choices=("metal", "cpu"))
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    runs_dir = args.runs_dir.resolve()
    if args.methods.strip().lower() in ("", "all"):
        only: set[str] = set()
    else:
        only = {s.strip() for s in args.methods.split(",") if s.strip()}

    # Discover either a single method directory or subdirectories under runs_dir.
    targets: dict[str, Path] = {}
    if all((runs_dir / f"pct{args.tag}_{L}.obj").is_file() for L in LETTER_NAMES):
        targets[runs_dir.name] = runs_dir
    else:
        for child in sorted(runs_dir.iterdir()):
            if child.is_dir() and all((child / f"pct{args.tag}_{L}.obj").is_file() for L in LETTER_NAMES):
                if not only or child.name in only:
                    targets[child.name] = child
    if not targets:
        raise FileNotFoundError(f"No pct{args.tag}_{{I,C,M,L}}.obj checkpoints found under {runs_dir}")

    scene = FourPhysicsScene()
    gt = load_gt_meshes(scene)
    _, _, gt_lvs = build_scene_lbvhs(scene, gt)
    ref = load_reference_observations()

    torch_dev = "mps" if (args.backend == "metal" and torch.backends.mps.is_available()) else "cpu"
    fast_fno = None
    fast_res = None
    p_fno = resolve_checkpoint(args.ckpt_dir, "primal_fno.pt")
    if p_fno is not None:
        m_fno, _ = load_primal_fno_checkpoint(p_fno, device=torch_dev)
        fast_fno = FastSurrogateEvaluator(m_fno, scene=scene, device=torch_dev, fast=(torch_dev == "mps"))
    p_res = resolve_checkpoint(args.ckpt_dir, "primal_resunet.pt")
    if p_res is not None:
        m_res, _ = load_primal_resunet_checkpoint(p_res, device=torch_dev)
        fast_res = FastSurrogateEvaluator(m_res, scene=scene, device=torch_dev, fast=(torch_dev == "mps"))

    out_path = args.out if args.out is not None else (runs_dir / "eval_results.json")
    dev_str = metal_device_info() if args.backend == "metal" else "CPU"
    print(
        f"[Blind Evaluation] {dev_str} | {args.fvm_walks} FVM-CV + {args.raw_walks} raw walks | "
        f"IoU {args.iou_res}^3 | targets={list(targets.keys())}",
        flush=True,
    )

    seeds = secrets.SystemRandom().sample(range(2**40, 2**52), k=2 * len(targets))
    data: dict[str, object] = {
        "metadata": {
            "device": dev_str,
            "backend": args.backend,
            "fvm_walks": int(args.fvm_walks),
            "raw_walks": int(args.raw_walks),
            "iou_res": int(args.iou_res),
            "cd_samples": int(args.cd_samples),
            "tag": args.tag,
        },
        "models": {},
    }
    npz_payload: dict[str, np.ndarray] = {}
    if args.save_face_fields is not None:
        u_ref = np.asarray(ref["u_ref"], dtype=np.float64).ravel()
        npz_payload["gt_flat"] = u_ref
        for sfx, f_arr in zip(FACE_SUFFIXES, split_box_faces(u_ref, scene)):
            npz_payload[f"gt_{sfx}"] = np.asarray(f_arr, dtype=np.float64)

    for i, (key, mdir) in enumerate(targets.items()):
        print(f"[{i+1}/{len(targets)}] Evaluating {key} ...", end=" ", flush=True)
        meshes = {L: load_obj(mdir / f"pct{args.tag}_{L}.obj") for L in LETTER_NAMES}
        entry, ffields = score_meshes_blind(
            scene,
            meshes,
            gt,
            gt_lvs,
            ref,
            seed_cv=seeds[2 * i],
            seed_raw=seeds[2 * i + 1],
            fvm_walks=args.fvm_walks,
            raw_walks=args.raw_walks,
            iou_res=args.iou_res,
            cd_samples=args.cd_samples,
            fast_fno=fast_fno,
            fast_resunet=fast_res,
            backend=args.backend,
            return_face_fields=(args.save_face_fields is not None),
        )
        entry["mesh_sha256"] = {L: _sha256(mdir / f"pct{args.tag}_{L}.obj") for L in LETTER_NAMES}
        data["models"][key] = entry
        if ffields is not None:
            for k_f, arr in ffields.items():
                npz_payload[f"{key}_{k_f}"] = arr
        _write_json(out_path, data)
        print(
            f"CV_MSE={entry['true_mse_unbiased']:.3e} Raw={entry['raw_audit_mse_unbiased']:.3e} "
            f"z={entry['raw_audit_z']:+.2f} IoU={entry['iou']['mean']:.4f} "
            f"CD={entry['chamfer_l1_mm']:.2f}mm ({entry['eval_s']:.1f}s)",
            flush=True,
        )

    if args.save_face_fields is not None:
        args.save_face_fields.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(args.save_face_fields, **npz_payload)
        print(f"Saved face fields -> {args.save_face_fields}", flush=True)

    _print_summary_table(data["models"])
    print(f"\nSaved blind evaluation -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
