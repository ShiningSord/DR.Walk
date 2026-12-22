#!/usr/bin/env python3
"""Unified CLI driver for the 3D Four-Physics ICML Inverse Sculpting Benchmark.

Supports all 6 paper methods under equal wall-clock budgets (360 s, 720 s, or quick smoke test):
  - pure_fno      : Fast Pure 3D FNO (Fast-SDF autograd)
  - pure_resunet  : Fast Pure 3D ResUNet (Fast-SDF autograd)
  - no_prior      : Ours w/o prior (unbiased walk without control variate)
  - drwalk_fno    : DR.Walk + 3D FNO (Convex-OOD, Fig. 1 teaser method)
  - drwalk_resunet: DR.Walk + OOD 3D ResUNet
  - drwalk_fvm    : DR.Walk + Coarse FVM Prior (zero neural checkpoints required)
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import time

import numpy as np
import torch

from drwalk.mesh_opt import (
    LargeSteps,
    VectorAdam,
    build_adjacent_face_pairs,
    count_dihedral_folds,
    count_self_intersections,
    guard_gradient_anti_pancake,
    guard_gradient_wall_barrier,
    mesh_topology_stats,
    safe_apply_bounded_step,
    safe_remesh_bounded,
)
from drwalk.metal import (
    ICMLProblem,
    build_scene_lbvhs,
    eval_points,
    eval_points_cv,
    eval_stencil,
    eval_stencil_cv,
    metal_device_info,
)

from . import CHECKPOINTS_DIR, CONFIGS_DIR, EXPERIMENT_DIR
from .adjoint import (
    DEFAULT_POLICY,
    AdjointSeeds,
    compute_debiased_loss_stats,
    compute_four_physics_gradients_batched,
    compute_unbiased_box_loss,
)
from .checkpoints.setup_checkpoints import resolve_checkpoint
from .models import (
    CoarseFVMOperator,
    FNO3DPrior,
    FastSurrogateEvaluator,
    ResUNet3DPrior,
    load_primal_fno_checkpoint,
    load_primal_resunet_checkpoint,
)
from .scene import (
    FourPhysicsScene,
    LETTER_NAMES,
    letter_safe_bounds,
    load_init_meshes,
    load_reference_observations,
    save_obj,
)

BETA_MAX = 1.25
SLOT_SRC_MULT = 3
DELTA_N_S = 1e-4
DELTA_TAN = 0.006
ELL_DIR = 0.002
QUAD_ORDER_DIR = 2
ADAM_BETAS: tuple[float, float] = (0.9, 0.999)


@dataclass(frozen=True)
class WalkStageSpec:
    walks_box: int
    walks_src: int
    walks_robin_scalar: int
    walks_robin_tan: int
    walks_neumann_scalar: int
    walks_neumann_tan: int
    walks_dirichlet: int
    batch_C: int = 384
    batch_L: int = 384


def _stage_index(frac: float, cuts: tuple[float, ...]) -> int:
    for idx, cut in enumerate(cuts):
        if frac < cut:
            return idx
    return len(cuts)


def _cosine_lr(frac: float, lr_init: float, lr_min: float, *, decay_start: float = 0.12) -> float:
    p = min(max(float(frac), 0.0), 1.0)
    if p <= decay_start:
        return float(lr_init)
    s = (p - decay_start) / max(1.0 - decay_start, 1e-12)
    return float(lr_min) + 0.5 * (float(lr_init) - float(lr_min)) * (1.0 + math.cos(math.pi * s))


def _area_reg_at(frac: float, geom_cfg: dict[str, object]) -> float:
    start = float(geom_cfg["area_reg_start"])
    end = float(geom_cfg["area_reg_end"])
    zero_frac = float(geom_cfg["area_reg_zero_frac"])
    p = min(max(float(frac), 0.0), 1.0)
    if p >= zero_frac:
        return end
    t = p / max(zero_frac, 1e-12)
    return start + (end - start) * t


class MeshOptimizer:
    """Shared geometry pipeline (App. C.2): cotangent LargeSteps + VectorAdam + bounded remesh."""

    def __init__(
        self,
        scene: FourPhysicsScene,
        init_meshes: dict[str, tuple[np.ndarray, np.ndarray]],
        lam_init: float,
        lr_init: float,
        geom_cfg: dict[str, object],
    ) -> None:
        self.scene = scene
        self.geom_cfg = geom_cfg
        self.d_min_grad = float(geom_cfg["d_min_grad"])
        self.d_min_step = float(geom_cfg["d_min_step"])
        self.wall_margin_y = float(geom_cfg["wall_margin_y"])
        self.wall_margin_z = float(geom_cfg["wall_margin_z"])
        self.wall_cushion = float(geom_cfg["wall_cushion"])
        self.min_normal_dot = float(geom_cfg["min_normal_dot"])
        self.min_dihedral_dot = float(geom_cfg["min_dihedral_dot"])
        self.min_dihedral_deg = float(geom_cfg["min_dihedral_deg"])

        self.meshes: dict[str, tuple[np.ndarray, np.ndarray]] = {
            L: (init_meshes[L][0].copy(), np.asarray(init_meshes[L][1], dtype=np.int32).copy())
            for L in LETTER_NAMES
        }
        self.lam = float(lam_init)
        self.ls: dict[str, LargeSteps] = {}
        self.u_diff: dict[str, np.ndarray] = {}
        self.opt: dict[str, VectorAdam] = {}
        self.adj: dict[str, np.ndarray] = {}
        self.total_backtracks = {L: 0 for L in LETTER_NAMES}
        self.total_zero_steps = {L: 0 for L in LETTER_NAMES}
        self.remesh_ok = 0
        self.remesh_fail = 0

        for L in LETTER_NAMES:
            v, f = self.meshes[L]
            self._rebuild_ls(L)
            self.opt[L] = VectorAdam(v.shape, lr=lr_init, betas=ADAM_BETAS)
            self.adj[L] = build_adjacent_face_pairs(f)

    def _rebuild_ls(self, L: str) -> None:
        v, f = self.meshes[L]
        self.ls[L] = LargeSteps(v, f, self.lam, laplacian="cotangent")
        self.u_diff[L] = self.ls[L].to_differential(v)

    def set_lambda(self, lam: float) -> None:
        if abs(float(lam) - self.lam) > 1e-12:
            self.lam = float(lam)
            for L in LETTER_NAMES:
                self._rebuild_ls(L)
                self.opt[L].damp_moments(0.5)

    def update(
        self,
        grads: dict[str, np.ndarray],
        *,
        lr: float,
        area_reg: float,
        max_disp: float,
        backend: str = "metal",
    ) -> tuple[dict[str, float], dict[str, float]]:
        scales: dict[str, float] = {}
        peak_disps: dict[str, float] = {}
        for idx, L in enumerate(LETTER_NAMES):
            v, f = self.meshes[L]
            ls_l = self.ls[L]
            g_v = grads[L]
            if not np.isfinite(g_v).all():
                raise RuntimeError(f"Non-finite gradient on letter {L}")
            if area_reg > 0.0:
                g_v = g_v + float(area_reg) * (ls_l.laplacian @ v)
            if self.d_min_grad > 0.0:
                g_v, _ = guard_gradient_anti_pancake(v, f, g_v, d_min=self.d_min_grad)
            lo_b, hi_b = letter_safe_bounds(
                self.scene, idx, wall_margin_y=self.wall_margin_y, wall_margin_z=self.wall_margin_z
            )
            g_v = guard_gradient_wall_barrier(v, g_v, lo_b, hi_b, cushion=self.wall_cushion)
            g_u = ls_l.gradient_to_differential(g_v)
            u_cand = self.u_diff[L] + self.opt[L].propose_step(g_u, lr=lr)
            v_cand = ls_l.from_differential(u_cand)

            v_new, eff_scale, frozen = safe_apply_bounded_step(
                v,
                f,
                v_cand - v,
                lo_b,
                hi_b,
                adj_pairs=self.adj[L],
                max_disp=max_disp,
                min_normal_dot=self.min_normal_dot,
                min_dihedral_dot=self.min_dihedral_dot,
                anti_pancake_d_min=self.d_min_step if self.d_min_grad > 0.0 else 0.0,
                wall_cushion=self.wall_cushion,
                backend=backend,
            )
            self.opt[L].commit_step(g_u, frozen_mask=frozen, scale=eff_scale)
            if eff_scale < 0.999:
                self.total_backtracks[L] += 1
            if eff_scale == 0.0:
                self.total_zero_steps[L] += 1
            if eff_scale < 0.999 or not np.allclose(v_new, v_cand, atol=1e-13, rtol=0.0):
                self.u_diff[L] = ls_l.to_differential(v_new)
            else:
                self.u_diff[L] = u_cand
            peak_disps[L] = float(np.max(np.linalg.norm(v_new - v, axis=1)))
            scales[L] = float(eff_scale)
            self.meshes[L] = (v_new, f)
        return scales, peak_disps

    def remesh(
        self,
        step: int,
        target_frac: float,
        l_target: float,
        n_iters: int,
        relax_weight: float,
        *,
        backend: str = "metal",
    ) -> dict[str, object]:
        t0 = time.perf_counter()
        letters: dict[str, object] = {}
        for idx, L in enumerate(LETTER_NAMES):
            v, f = self.meshes[L]
            lo_b, hi_b = letter_safe_bounds(
                self.scene, idx, wall_margin_y=self.wall_margin_y, wall_margin_z=self.wall_margin_z
            )
            v_r, f_r, ok, msg = safe_remesh_bounded(
                v,
                f,
                l_target,
                lo_b,
                hi_b,
                n_iters=n_iters,
                relax_weight=relax_weight,
                min_dihedral_deg=self.min_dihedral_deg,
                min_dihedral_dot=self.min_dihedral_dot,
                backend=backend,
            )
            if ok:
                self.remesh_ok += 1
                self.opt[L].transfer_to_remesh(v, v_r, damping=0.5)
                self.meshes[L] = (v_r, f_r)
                self._rebuild_ls(L)
                self.adj[L] = build_adjacent_face_pairs(f_r)
                letters[L] = {"ok": True, "V": len(v_r), "F": len(f_r)}
            else:
                self.remesh_fail += 1
                letters[L] = {"ok": False, "error": msg, "V": len(v), "F": len(f)}
        return {
            "step": int(step),
            "target_frac": float(target_frac),
            "l_target": float(l_target),
            "n_iters": int(n_iters),
            "relax_weight": float(relax_weight),
            "remesh_s": float(time.perf_counter() - t0),
            "letters": letters,
        }

    def copy_meshes(self) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        return {L: (v.copy(), f.copy()) for L, (v, f) in self.meshes.items()}


def _write_snapshots(ckpt_dir: Path, run_name: str, snapshots: dict[str, dict[str, object]]) -> None:
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    for tag, snap in snapshots.items():
        meshes = snap["meshes"]
        rel_paths = {}
        for L in LETTER_NAMES:
            v, f = meshes[L]
            fname = f"pct{tag}_{L}.obj"
            save_obj(
                ckpt_dir / fname,
                v,
                f,
                comment=(
                    f"DR.Walk 3D Four-Physics Sculpting | run={run_name} pct={tag} letter={L} "
                    f"elapsed_s={snap['elapsed_s']:.3f} step={snap['step']} V={len(v)} F={len(f)}"
                ),
            )
            rel_paths[L] = fname
        meta = {
            "run_name": run_name,
            "tag": tag,
            "target_frac": snap["target_frac"],
            "step": snap["step"],
            "elapsed_s": snap["elapsed_s"],
            "n_verts": {L: len(meshes[L][0]) for L in LETTER_NAMES},
            "n_faces": {L: len(meshes[L][1]) for L in LETTER_NAMES},
            "mesh_files": rel_paths,
        }
        (ckpt_dir / f"pct{tag}_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")


def _audit_final_topology(
    meshes: dict[str, tuple[np.ndarray, np.ndarray]],
    *,
    min_dihedral_dot: float,
    backend: str = "metal",
) -> dict[str, object]:
    per_l = {}
    tot_f = 0
    tot_si = 0
    all_wt = True
    for L in LETTER_NAMES:
        v, f = meshes[L]
        tp = mesh_topology_stats(v, f)
        nf = int(count_dihedral_folds(v, f, min_dihedral_dot=min_dihedral_dot))
        nsi = int(count_self_intersections(v, f, backend=backend))
        wt_g0 = bool(tp["watertight"] and int(tp["euler"]) == 2)
        all_wt = all_wt and wt_g0
        tot_f += nf
        tot_si += nsi
        per_l[L] = {
            "V": int(len(v)),
            "F": int(len(f)),
            "watertight": bool(tp["watertight"]),
            "euler": int(tp["euler"]),
            "folds": nf,
            "self_intersections": nsi,
        }
    return {
        "all_watertight_genus0": bool(all_wt),
        "total_folds": int(tot_f),
        "total_si": int(tot_si),
        "per_letter": per_l,
    }


def warmup_metal(
    scene: FourPhysicsScene,
    meshes: dict[str, tuple[np.ndarray, np.ndarray]],
    *,
    backend: str = "metal",
) -> None:
    """Trigger one-time Metal shader / dylib compilation strictly outside timed loops."""
    solid_lv, src_lv, lvs = build_scene_lbvhs(scene, meshes)
    op = CoarseFVMOperator(scene, meshes=lvs, grid_shape=(36, 6, 12), solver="cg", backend=backend)
    sp, _, _, _ = op.solve_primal(rtol=1e-4, maxiter=40)
    prob = ICMLProblem.from_scene(scene)
    prob_adj = ICMLProblem.adjoint_from_scene(scene)
    e_zero = np.zeros(scene.total_box_cells, dtype=np.float32)
    pts = np.array([[-0.54, 0.0, 0.0], [0.54, 0.0, 0.16]], dtype=np.float32)
    st_pts = np.stack([pts + 0.002, pts - 0.002], axis=1)
    st_wts = np.full((2, 2), [250.0, -250.0], dtype=np.float32)
    eval_points(prob, pts, 4, solid_mesh=solid_lv, src_mesh=src_lv, seed=1, stream=0, backend=backend)
    eval_points_cv(prob, pts, 4, solid_mesh=solid_lv, src_mesh=src_lv, spline=sp, seed=2, stream=0, backend=backend)
    eval_stencil(prob_adj, st_pts, st_wts, 4, solid_mesh=solid_lv, src_mesh=src_lv, robin_grid=e_zero, seed=3, stream=1, backend=backend)
    eval_stencil_cv(prob_adj, st_pts, st_wts, 4, solid_mesh=solid_lv, src_mesh=src_lv, robin_grid=e_zero, spline=sp, seed=4, stream=1, backend=backend)


def run_walk_sculpt(
    run_name: str,
    scene: FourPhysicsScene,
    init_meshes: dict[str, tuple[np.ndarray, np.ndarray]],
    uref_data: dict[str, np.ndarray | float | int],
    *,
    prior_kind: str,
    prior_obj,
    budget_s: float,
    max_steps: int | None,
    grid_shape: tuple[int, int, int],
    geom_cfg: dict[str, object],
    lr_init: float,
    lr_min: float,
    decay_start: float,
    lam_stages: tuple[float, ...],
    walk_stages: tuple[WalkStageSpec, ...],
    surface_control: bool = True,
    seed_offset: int = 100_000,
    ckpt_dir: Path | None = None,
    log_every_s: float = 30.0,
    backend: str = "metal",
) -> tuple[dict[str, tuple[np.ndarray, np.ndarray]], dict[str, object]]:
    """Run one wall-clock-capped (or step-capped in smoke mode) DR.Walk / No-Prior optimization."""
    stage_cuts = tuple(float(x) for x in geom_cfg["stage_cuts"])
    disp_stages = tuple(float(x) for x in geom_cfg["disp_stages"])
    remesh_events = tuple(
        (float(e[0]), float(e[1]), int(e[2]), float(e[3])) for e in geom_cfg["remesh_events"]
    )
    checkpoint_milestones = tuple((float(m[0]), str(m[1])) for m in geom_cfg["checkpoint_milestones"])

    use_cv = prior_kind != "none"
    u_ref = uref_data["u_ref"]
    u_ref_se = uref_data["u_ref_se"]
    areas = uref_data["areas"]

    state = MeshOptimizer(scene, init_meshes, lam_init=lam_stages[0], lr_init=lr_init, geom_cfg=geom_cfg)
    x0_primal: np.ndarray | None = None
    x0_adjoint: np.ndarray | None = None

    snapshots: dict[str, dict[str, object]] = {}
    next_ckpt_i = 0

    def _capture_ckpts(frac_now: float, step_now: int, elapsed_now: float) -> None:
        nonlocal next_ckpt_i
        if ckpt_dir is None:
            return
        while next_ckpt_i < len(checkpoint_milestones) and frac_now >= checkpoint_milestones[next_ckpt_i][0] - 1e-12:
            c_frac, c_tag = checkpoint_milestones[next_ckpt_i]
            snapshots[c_tag] = {
                "tag": c_tag,
                "target_frac": float(c_frac),
                "step": int(step_now),
                "elapsed_s": float(elapsed_now),
                "meshes": state.copy_meshes(),
            }
            next_ckpt_i += 1

    _capture_ckpts(0.0, 0, 0.0)

    trace: dict[str, list] = {
        "step": [], "elapsed_s": [], "stage": [], "lr": [], "lam_ls": [], "area_reg": [],
        "walks_box": [], "mse_unbiased": [], "mse_raw": [], "stream0_noise_var": [],
        "stream0_snr": [], "vr_box": [], "step_s": [], "prior_s": [], "box_s": [],
        "grad_s": [], "peak_disp_max_mm": [],
    }
    remesh_events_log: list[dict[str, object]] = []
    step_dts: list[float] = []
    total_bad = 0
    total_trunc = 0
    total_invalid = 0
    next_remesh_i = 0
    step = 0

    print(
        f"\n[{run_name}] START (prior={prior_kind}, budget={budget_s:.1f}s, "
        f"max_steps={max_steps}, backend={backend}, lr={lr_init}->{lr_min})",
        flush=True,
    )

    t_start = time.perf_counter()
    last_log_t = t_start

    while True:
        t_step0 = time.perf_counter()
        elapsed_pre = t_step0 - t_start
        if max_steps is not None and step >= max_steps:
            break
        if max_steps is None:
            if elapsed_pre >= budget_s:
                break
            if len(step_dts) >= 6:
                est_next = 1.05 * float(np.median(step_dts[-8:]))
                if budget_s - elapsed_pre < est_next:
                    break

        frac = (
            min(1.0, float(step) / max(float(max_steps), 1.0))
            if max_steps is not None
            else min(1.0, elapsed_pre / max(budget_s, 1e-9))
        )
        s_idx = _stage_index(frac, stage_cuts)
        lam_t = float(lam_stages[s_idx])
        disp_t = float(disp_stages[s_idx])
        lr_t = _cosine_lr(frac, lr_init, lr_min, decay_start=decay_start)
        areg_t = _area_reg_at(frac, geom_cfg)
        ws = walk_stages[s_idx]
        state.set_lambda(lam_t)

        solid_lv, src_lv, lvs = build_scene_lbvhs(scene, state.meshes)

        t_p0 = time.perf_counter()
        op = None
        sp_u = None
        sp_lam = None
        cached_sdfs = None
        if prior_kind == "fvm":
            op = CoarseFVMOperator(scene, meshes=lvs, grid_shape=grid_shape, solver="cg", backend=backend)
            sp_u, x0_primal, _, _ = op.solve_primal(x0=x0_primal, rtol=1e-6)
        elif prior_kind in ("fno", "resunet"):
            sp_u, _, tp = prior_obj.predict_primal_spline(scene, lvs, alpha_pri=0.0, backend=backend)
            cached_sdfs = tp["cached_sdfs"]
        prior_s = time.perf_counter() - t_p0

        seeds = AdjointSeeds(
            residual=(seed_offset + 10 * step + 1, 0),
            adjoint=(seed_offset + 10 * step + 2, 1),
            primal=(seed_offset + 10 * step + 3, 2),
        )
        t_b0 = time.perf_counter()
        box_res = compute_unbiased_box_loss(
            scene, u_ref, solid_mesh=solid_lv, src_mesh=src_lv,
            walks_box=ws.walks_box, slot_src_mult=SLOT_SRC_MULT,
            use_cv=use_cv, sp_u=sp_u, weights=None, seeds=seeds,
            beta_max=BETA_MAX, policy=DEFAULT_POLICY, backend=backend,
        )
        box_s = time.perf_counter() - t_b0
        e_box = box_res["e_box"]
        loss_st = compute_debiased_loss_stats(box_res["u_hat"], box_res["u_se"], u_ref, u_ref_se, areas)

        t_a0 = time.perf_counter()
        if prior_kind == "fvm":
            assert op is not None
            sp_lam, x0_adjoint, _, _ = op.solve_adjoint(e_box, x0=x0_adjoint, rtol=1e-6)
        elif prior_kind in ("fno", "resunet"):
            sp_lam, _, _ = prior_obj.predict_adjoint_spline(
                scene, lvs, e_box, alpha_adj=0.0, cached_sdfs=cached_sdfs, backend=backend
            )
        prior_s += time.perf_counter() - t_a0

        bf = {}
        if ws.batch_C > 0:
            bf["C"] = ws.batch_C
        if ws.batch_L > 0:
            bf["L"] = ws.batch_L
        face_rng = np.random.default_rng(seed_offset * 100 + step + 7)
        t_g0 = time.perf_counter()
        grad_res = compute_four_physics_gradients_batched(
            scene, e_box, meshes=state.meshes, solid_mesh=solid_lv, src_mesh=src_lv,
            walks_src=ws.walks_src,
            walks_robin_scalar=ws.walks_robin_scalar, walks_robin_tan=ws.walks_robin_tan,
            walks_neumann_scalar=ws.walks_neumann_scalar, walks_neumann_tan=ws.walks_neumann_tan,
            walks_dirichlet=ws.walks_dirichlet,
            batch_faces=bf if bf else None, rng=face_rng,
            use_cv=use_cv, surface_control=surface_control, sp_u=sp_u, sp_lam=sp_lam,
            ell_dir=ELL_DIR, quad_order_dir=QUAD_ORDER_DIR,
            delta_n_s=DELTA_N_S, delta_tan=DELTA_TAN,
            seeds=seeds, beta_max=BETA_MAX, policy=DEFAULT_POLICY, backend=backend,
        )
        grad_s = time.perf_counter() - t_g0

        total_bad += int(box_res["bad_weights"]) + int(grad_res["bad_weights"])
        total_trunc += int(box_res["truncations"]) + int(grad_res["truncations"])
        total_invalid += int(grad_res.get("invalid_samples", 0))

        scales, peak_disps = state.update(
            grad_res["grads"], lr=lr_t, area_reg=areg_t, max_disp=disp_t, backend=backend
        )
        step += 1

        frac_post = (
            min(1.0, float(step) / max(float(max_steps), 1.0))
            if max_steps is not None
            else min(1.0, (time.perf_counter() - t_start) / max(budget_s, 1e-9))
        )
        if next_remesh_i < len(remesh_events) and frac_post >= remesh_events[next_remesh_i][0]:
            while next_remesh_i < len(remesh_events) and frac_post >= remesh_events[next_remesh_i][0]:
                ev = remesh_events[next_remesh_i]
                next_remesh_i += 1
            r_frac, l_tgt, r_it, r_rel = ev
            rm = state.remesh(step, r_frac, l_tgt, r_it, r_rel, backend=backend)
            remesh_events_log.append(rm)
            f_str = " ".join(f"{L}:{len(state.meshes[L][1])}" for L in LETTER_NAMES)
            print(
                f"  [{run_name}] remesh@{r_frac:.2f} (s={step}, t={time.perf_counter()-t_start:.1f}s) "
                f"L={l_tgt:.4f} F=[{f_str}] ({rm['remesh_s']*1e3:.0f}ms)",
                flush=True,
            )

        now = time.perf_counter()
        dt_step = now - t_step0
        elapsed = now - t_start
        step_dts.append(dt_step)

        noise_var = max(float(loss_st["mse_raw"] - loss_st["mse_unbiased"]), 1e-12)
        snr = max(float(loss_st["mse_unbiased"]), 0.0) / noise_var

        trace["step"].append(step)
        trace["elapsed_s"].append(float(elapsed))
        trace["stage"].append(int(s_idx))
        trace["lr"].append(float(lr_t))
        trace["lam_ls"].append(float(lam_t))
        trace["area_reg"].append(float(areg_t))
        trace["walks_box"].append(int(ws.walks_box))
        trace["mse_unbiased"].append(float(loss_st["mse_unbiased"]))
        trace["mse_raw"].append(float(loss_st["mse_raw"]))
        trace["stream0_noise_var"].append(float(noise_var))
        trace["stream0_snr"].append(float(snr))
        trace["vr_box"].append(float(box_res["vr_walk"]))
        trace["step_s"].append(float(dt_step))
        trace["prior_s"].append(float(prior_s))
        trace["box_s"].append(float(box_s))
        trace["grad_s"].append(float(grad_s))
        trace["peak_disp_max_mm"].append(1e3 * max(peak_disps.values()))

        _capture_ckpts(frac_post, step, elapsed)

        if step == 1 or max_steps is not None or (now - last_log_t) >= log_every_s:
            d_str = "/".join(f"{peak_disps[L]*1e3:.1f}" for L in LETTER_NAMES)
            sc_str = "/".join(f"{scales[L]:.2f}" for L in LETTER_NAMES)
            print(
                f"  [{run_name}] s={step:3d} t={elapsed:5.1f}s stg={s_idx} "
                f"dt={dt_step:.2f}s (pri={prior_s*1e3:.0f}ms box={box_s:.2f}s gr={grad_s:.2f}s) "
                f"wb={ws.walks_box:3d} MSE={loss_st['mse_unbiased']:.3e} "
                f"VR={box_res['vr_walk']:.1f}x d=[{d_str}]mm sc=[{sc_str}]",
                flush=True,
            )
            last_log_t = now

    total_elapsed = time.perf_counter() - t_start
    _capture_ckpts(1.0, step, total_elapsed)
    if ckpt_dir is not None:
        _write_snapshots(ckpt_dir, run_name, snapshots)

    tail_n = min(20, len(trace["stream0_snr"]))
    final_snr = float(np.median(trace["stream0_snr"][-tail_n:])) if tail_n else 0.0
    final_disp_mm = float(np.median(trace["peak_disp_max_mm"][-tail_n:])) if tail_n else 0.0
    final_topo = _audit_final_topology(
        state.meshes, min_dihedral_dot=float(geom_cfg["min_dihedral_dot"]), backend=backend
    )

    summary = {
        "run_name": run_name,
        "prior_kind": prior_kind,
        "budget_s": float(budget_s),
        "elapsed_s": float(total_elapsed),
        "steps": int(step),
        "mean_step_s": float(total_elapsed / max(step, 1)),
        "mean_prior_ms": float(1e3 * np.mean(trace["prior_s"])) if trace["prior_s"] else 0.0,
        "mean_box_s": float(np.mean(trace["box_s"])) if trace["box_s"] else 0.0,
        "mean_grad_s": float(np.mean(trace["grad_s"])) if trace["grad_s"] else 0.0,
        "mean_vr_box": float(np.mean(trace["vr_box"])) if trace["vr_box"] else 1.0,
        "final_stream0_snr_median20": final_snr,
        "final_peak_disp_mm_median20": final_disp_mm,
        "total_bad_weights": int(total_bad),
        "total_truncations": int(total_trunc),
        "total_invalid_samples": int(total_invalid),
        "total_backtracks": state.total_backtracks,
        "total_zero_steps": state.total_zero_steps,
        "remesh_ok": int(state.remesh_ok),
        "remesh_fail": int(state.remesh_fail),
        "remesh_events": remesh_events_log,
        "final_topology": final_topo,
        "trace": trace,
    }
    print(
        f"==> [{run_name}] DONE: {step} steps in {total_elapsed:.2f}s ({total_elapsed/max(step,1):.2f}s/st), "
        f"VR_box={summary['mean_vr_box']:.1f}x, bw={total_bad}, tr={total_trunc}, "
        f"wt_g0={final_topo['all_watertight_genus0']}, folds={final_topo['total_folds']}, si={final_topo['total_si']}",
        flush=True,
    )
    return state.meshes, summary


def run_pure_neural_sculpt(
    run_name: str,
    scene: FourPhysicsScene,
    init_meshes: dict[str, tuple[np.ndarray, np.ndarray]],
    uref_data: dict[str, np.ndarray | float | int],
    *,
    evaluator: FastSurrogateEvaluator,
    surrogate_name: str,
    budget_s: float,
    max_steps: int | None,
    geom_cfg: dict[str, object],
    lr_init: float,
    lr_min: float,
    decay_start: float,
    lam_stages: tuple[float, ...],
    ckpt_dir: Path | None = None,
    log_every_s: float = 30.0,
    backend: str = "metal",
) -> tuple[dict[str, tuple[np.ndarray, np.ndarray]], dict[str, object]]:
    """Run Pure Neural Fast-SDF sculpting on the exact same shared geometry pipeline."""
    stage_cuts = tuple(float(x) for x in geom_cfg["stage_cuts"])
    disp_stages = tuple(float(x) for x in geom_cfg["disp_stages"])
    remesh_events = tuple(
        (float(e[0]), float(e[1]), int(e[2]), float(e[3])) for e in geom_cfg["remesh_events"]
    )
    checkpoint_milestones = tuple((float(m[0]), str(m[1])) for m in geom_cfg["checkpoint_milestones"])

    u_ref = uref_data["u_ref"]
    state = MeshOptimizer(scene, init_meshes, lam_init=lam_stages[0], lr_init=lr_init, geom_cfg=geom_cfg)

    snapshots: dict[str, dict[str, object]] = {}
    next_ckpt_i = 0

    def _capture_ckpts(frac_now: float, step_now: int, elapsed_now: float) -> None:
        nonlocal next_ckpt_i
        if ckpt_dir is None:
            return
        while next_ckpt_i < len(checkpoint_milestones) and frac_now >= checkpoint_milestones[next_ckpt_i][0] - 1e-12:
            c_frac, c_tag = checkpoint_milestones[next_ckpt_i]
            snapshots[c_tag] = {
                "tag": c_tag,
                "target_frac": float(c_frac),
                "step": int(step_now),
                "elapsed_s": float(elapsed_now),
                "meshes": state.copy_meshes(),
            }
            next_ckpt_i += 1

    _capture_ckpts(0.0, 0, 0.0)

    trace: dict[str, list] = {
        "step": [], "elapsed_s": [], "stage": [], "lr": [], "lam_ls": [],
        "surrogate_mse": [], "step_s": [], "sdf_grad_s": [], "peak_disp_max_mm": [],
    }
    remesh_events_log: list[dict[str, object]] = []
    step_dts: list[float] = []
    next_remesh_i = 0
    step = 0

    print(
        f"\n[{run_name}] START (pure_neural={surrogate_name}, Fast-SDF={evaluator.fast}, "
        f"budget={budget_s:.1f}s, max_steps={max_steps}, lr={lr_init}->{lr_min})",
        flush=True,
    )

    t_start = time.perf_counter()
    last_log_t = t_start

    while True:
        t_step0 = time.perf_counter()
        elapsed_pre = t_step0 - t_start
        if max_steps is not None and step >= max_steps:
            break
        if max_steps is None:
            if elapsed_pre >= budget_s:
                break
            if len(step_dts) >= 12:
                est_next = 1.15 * max(step_dts[-12:]) + 0.005
                if budget_s - elapsed_pre < est_next:
                    break

        frac = (
            min(1.0, float(step) / max(float(max_steps), 1.0))
            if max_steps is not None
            else min(1.0, elapsed_pre / max(budget_s, 1e-9))
        )
        s_idx = _stage_index(frac, stage_cuts)
        lam_t = float(lam_stages[s_idx])
        disp_t = float(disp_stages[s_idx])
        lr_t = _cosine_lr(frac, lr_init, lr_min, decay_start=decay_start)
        areg_t = _area_reg_at(frac, geom_cfg)
        state.set_lambda(lam_t)

        t_g0 = time.perf_counter()
        _, mse_surr, grads = evaluator.evaluate(state.meshes, u_ref, return_mse=True)
        grad_s = time.perf_counter() - t_g0

        scales, peak_disps = state.update(
            grads, lr=lr_t, area_reg=areg_t, max_disp=disp_t, backend=backend
        )
        step += 1

        frac_post = (
            min(1.0, float(step) / max(float(max_steps), 1.0))
            if max_steps is not None
            else min(1.0, (time.perf_counter() - t_start) / max(budget_s, 1e-9))
        )
        if next_remesh_i < len(remesh_events) and frac_post >= remesh_events[next_remesh_i][0]:
            while next_remesh_i < len(remesh_events) and frac_post >= remesh_events[next_remesh_i][0]:
                ev = remesh_events[next_remesh_i]
                next_remesh_i += 1
            r_frac, l_tgt, r_it, r_rel = ev
            rm = state.remesh(step, r_frac, l_tgt, r_it, r_rel, backend=backend)
            remesh_events_log.append(rm)
            f_str = " ".join(f"{L}:{len(state.meshes[L][1])}" for L in LETTER_NAMES)
            print(
                f"  [{run_name}] remesh@{r_frac:.2f} (s={step}, t={time.perf_counter()-t_start:.1f}s) "
                f"L={l_tgt:.4f} F=[{f_str}] ({rm['remesh_s']*1e3:.0f}ms)",
                flush=True,
            )

        now = time.perf_counter()
        dt_step = now - t_step0
        elapsed = now - t_start
        step_dts.append(dt_step)

        if step == 1 or max_steps is not None or step % 20 == 0:
            trace["step"].append(step)
            trace["elapsed_s"].append(float(elapsed))
            trace["stage"].append(int(s_idx))
            trace["lr"].append(float(lr_t))
            trace["lam_ls"].append(float(lam_t))
            trace["surrogate_mse"].append(float(mse_surr))
            trace["step_s"].append(float(dt_step))
            trace["sdf_grad_s"].append(float(grad_s))
            trace["peak_disp_max_mm"].append(1e3 * max(peak_disps.values()))

        _capture_ckpts(frac_post, step, elapsed)

        if step == 1 or max_steps is not None or (now - last_log_t) >= log_every_s:
            d_str = "/".join(f"{peak_disps[L]*1e3:.1f}" for L in LETTER_NAMES)
            print(
                f"  [{run_name}] s={step:4d} t={elapsed:5.1f}s stg={s_idx} "
                f"dt={dt_step*1e3:.1f}ms (sdf={grad_s*1e3:.1f}ms) surr_MSE={mse_surr:.3e} d=[{d_str}]mm",
                flush=True,
            )
            last_log_t = now

    if torch.backends.mps.is_available():
        torch.mps.synchronize()
    total_elapsed = time.perf_counter() - t_start
    _capture_ckpts(1.0, step, total_elapsed)
    if ckpt_dir is not None:
        _write_snapshots(ckpt_dir, run_name, snapshots)

    _, final_surr_mse, _ = evaluator.forward_only(state.meshes, u_ref)
    final_topo = _audit_final_topology(
        state.meshes, min_dihedral_dot=float(geom_cfg["min_dihedral_dot"]), backend=backend
    )
    summary = {
        "run_name": run_name,
        "surrogate_name": surrogate_name,
        "budget_s": float(budget_s),
        "elapsed_s": float(total_elapsed),
        "steps": int(step),
        "mean_step_ms": float(1e3 * total_elapsed / max(step, 1)),
        "final_own_surrogate_mse": float(final_surr_mse),
        "total_backtracks": state.total_backtracks,
        "total_zero_steps": state.total_zero_steps,
        "remesh_ok": int(state.remesh_ok),
        "remesh_fail": int(state.remesh_fail),
        "remesh_events": remesh_events_log,
        "final_topology": final_topo,
        "trace": trace,
    }
    print(
        f"==> [{run_name}] DONE: {step} steps in {total_elapsed:.2f}s ({1e3*total_elapsed/max(step,1):.1f}ms/st), "
        f"own_surr_MSE={final_surr_mse:.3e}, wt_g0={final_topo['all_watertight_genus0']}, "
        f"folds={final_topo['total_folds']}, si={final_topo['total_si']}",
        flush=True,
    )
    return state.meshes, summary


def _require_ckpt(ckpt_dir: Path, name: str) -> Path:
    found = resolve_checkpoint(ckpt_dir, name)
    if found is None:
        raise FileNotFoundError(
            f"Missing checkpoint '{name}' in {ckpt_dir}. "
            "Run `python -m experiments.icml_sculpt_3d.checkpoints.setup_checkpoints --local-source <dir>` "
            "or pass `--ckpt-dir <dir>`, or train from scratch with `--mode train-fno` / `train-resunet`."
        )
    return found


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--config",
        type=Path,
        default=CONFIGS_DIR / "bench_360s.json",
        help="Path to benchmark JSON config (default: configs/bench_360s.json)",
    )
    ap.add_argument(
        "--methods",
        type=str,
        default="all",
        help="Comma-separated method keys (pure_fno,pure_resunet,no_prior,drwalk_fno,drwalk_resunet,drwalk_fvm) or 'all'",
    )
    ap.add_argument("--budget", type=float, default=None, help="Override wall-clock budget in seconds")
    ap.add_argument(
        "--smoke-steps",
        type=int,
        default=None,
        help="If set, run a fast smoke test capped at N steps per method with lightweight walk counts",
    )
    ap.add_argument("--ckpt-dir", type=Path, default=CHECKPOINTS_DIR, help="Directory holding frozen .pt checkpoints")
    ap.add_argument("--out-dir", type=Path, default=EXPERIMENT_DIR / "outputs" / "bench_360s")
    ap.add_argument("--backend", type=str, default="metal", choices=("metal", "cpu"))
    ap.add_argument("--seed-shift", type=int, default=0, help="Optional integer shift added to Philox seed offsets")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    cfg_data = json.loads(args.config.read_text(encoding="utf-8"))
    budget_s = float(cfg_data["budget_s"] if args.budget is None else args.budget)
    grid_shape = tuple(int(v) for v in cfg_data["grid_shape"])
    geom_cfg = dict(cfg_data["geometry_pipeline"])
    methods_cfg: dict[str, dict[str, object]] = cfg_data["methods"]

    if args.methods.strip().lower() == "all":
        selected = list(methods_cfg.keys())
    else:
        selected = [m.strip() for m in args.methods.split(",") if m.strip()]
        unknown = [m for m in selected if m not in methods_cfg]
        if unknown:
            raise ValueError(f"Unknown methods {unknown}; available in {args.config.name}: {list(methods_cfg.keys())}")

    scene = FourPhysicsScene()
    init_meshes = load_init_meshes(scene)
    uref_data = load_reference_observations()

    dev_str = metal_device_info() if args.backend == "metal" else "CPU"
    torch_dev = "mps" if (args.backend == "metal" and torch.backends.mps.is_available()) else "cpu"
    print(
        f"[DR.Walk 3D Four-Physics Sculpting] config={args.config.name} | device={dev_str} | "
        f"torch={torch_dev} | budget={budget_s:.1f}s | methods={selected}",
        flush=True,
    )

    # Load only the priors actually required by selected methods (zero checkpoints needed for fvm / no_prior!).
    need_fno = any(
        methods_cfg[m].get("prior_kind") == "fno" or methods_cfg[m].get("surrogate") == "fno"
        for m in selected
    )
    need_res = any(
        methods_cfg[m].get("prior_kind") == "resunet" or methods_cfg[m].get("surrogate") == "resunet"
        for m in selected
    )
    need_pure_fno = any(methods_cfg[m].get("surrogate") == "fno" for m in selected)
    need_pure_res = any(methods_cfg[m].get("surrogate") == "resunet" for m in selected)

    fno_prior = None
    res_prior = None
    fast_fno = None
    fast_res = None

    if need_fno:
        p_fno = _require_ckpt(args.ckpt_dir, "primal_fno.pt")
        a_fno = _require_ckpt(args.ckpt_dir, "adjoint_fno.pt")
        fno_prior = FNO3DPrior(scene, p_fno, a_fno, device=torch_dev, grid_shape=grid_shape)
        fno_prior.warmup()
        if need_pure_fno:
            fast_fno = FastSurrogateEvaluator(fno_prior.primal_net, scene=scene, device=torch_dev, grid_shape=grid_shape, fast=(torch_dev == "mps"))
            fast_fno.evaluate(init_meshes, uref_data["u_ref"], return_mse=True)

    if need_res:
        p_res = _require_ckpt(args.ckpt_dir, "primal_resunet.pt")
        a_res = _require_ckpt(args.ckpt_dir, "adjoint_resunet.pt")
        res_prior = ResUNet3DPrior(scene, p_res, a_res, device=torch_dev, grid_shape=grid_shape)
        res_prior.warmup()
        if need_pure_res:
            primal_res, _ = load_primal_resunet_checkpoint(p_res, device=torch_dev)
            fast_res = FastSurrogateEvaluator(primal_res, scene=scene, device=torch_dev, grid_shape=grid_shape, fast=(torch_dev == "mps"))
            fast_res.evaluate(init_meshes, uref_data["u_ref"], return_mse=True)

    warmup_metal(scene, init_meshes, backend=args.backend)
    if torch_dev == "mps":
        torch.mps.synchronize()

    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "summary.json"
    if summary_path.exists():
        report = json.loads(summary_path.read_text(encoding="utf-8"))
    else:
        report = {
            "benchmark": cfg_data.get("benchmark", "icml_sculpt_3d"),
            "paper_ref": cfg_data.get("paper_ref", ""),
            "device": dev_str,
            "backend": args.backend,
            "budget_s": budget_s,
            "smoke_steps": args.smoke_steps,
            "runs": {},
        }

    # In smoke mode, keep one early remesh trigger so the full remeshing path is exercised too.
    run_geom_cfg = dict(geom_cfg)
    if args.smoke_steps is not None:
        run_geom_cfg["remesh_events"] = [[0.50, 0.0220, 1, 0.25]]
        run_geom_cfg["checkpoint_milestones"] = [[0.00, "000"], [1.00, "100"]]

    t_all = time.perf_counter()
    for m_key in selected:
        m_cfg = methods_cfg[m_key]
        m_out = out_dir / m_key

        if m_cfg["kind"] == "pure_neural":
            surr = str(m_cfg["surrogate"])
            ev = fast_fno if surr == "fno" else fast_res
            assert ev is not None
            _, summary = run_pure_neural_sculpt(
                m_key,
                scene,
                init_meshes,
                uref_data,
                evaluator=ev,
                surrogate_name=surr,
                budget_s=budget_s,
                max_steps=args.smoke_steps,
                geom_cfg=run_geom_cfg,
                lr_init=float(m_cfg["lr_init"]),
                lr_min=float(m_cfg["lr_min"]),
                decay_start=float(m_cfg["decay_start"]),
                lam_stages=tuple(float(x) for x in m_cfg["lam_stages"]),
                ckpt_dir=m_out,
                backend=args.backend,
            )
        else:
            pkind = str(m_cfg["prior_kind"])
            pobj = fno_prior if pkind == "fno" else (res_prior if pkind == "resunet" else None)
            if args.smoke_steps is not None:
                n_stg = len(m_cfg["walk_stages"])
                w_stages = tuple(
                    WalkStageSpec(
                        walks_box=8,
                        walks_src=8,
                        walks_robin_scalar=4,
                        walks_robin_tan=4,
                        walks_neumann_scalar=4,
                        walks_neumann_tan=4,
                        walks_dirichlet=8,
                        batch_C=64,
                        batch_L=64,
                    )
                    for _ in range(n_stg)
                )
            else:
                w_stages = tuple(WalkStageSpec(**ws) for ws in m_cfg["walk_stages"])

            _, summary = run_walk_sculpt(
                m_key,
                scene,
                init_meshes,
                uref_data,
                prior_kind=pkind,
                prior_obj=pobj,
                budget_s=budget_s,
                max_steps=args.smoke_steps,
                grid_shape=grid_shape,
                geom_cfg=run_geom_cfg,
                lr_init=float(m_cfg["lr_init"]),
                lr_min=float(m_cfg["lr_min"]),
                decay_start=float(m_cfg["decay_start"]),
                lam_stages=tuple(float(x) for x in m_cfg["lam_stages"]),
                walk_stages=w_stages,
                surface_control=bool(m_cfg.get("surface_control", True)),
                seed_offset=int(m_cfg.get("seed_offset", 100_000)) + int(args.seed_shift),
                ckpt_dir=m_out,
                backend=args.backend,
            )

        summary["label"] = str(m_cfg.get("label", m_key))
        summary["mesh_dir"] = m_key
        report["runs"][m_key] = summary
        summary_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(
        f"\n[Done] Completed {len(selected)} method(s) in {time.perf_counter() - t_all:.1f}s -> {summary_path}",
        flush=True,
    )


if __name__ == "__main__":
    main()
