"""Grid-reuse (k=16) and center/side reallocation (k=12) 2D COMSOL gradient-check evaluator.

Reproduces Sec. 5.1, Fig. 6a-b, and App. C.2 on both the 3-lobed and blind 4-lobed
non-convex cavities:
  - 16-seed paired Vanilla WoSt vs. DR.Walk evaluation (seeds 314159..314174)
  - Exact deterministic tangential FD truncation bias vs. COMSOL P4 ground truth
  - Equal-Wall-Clock (EWC) standalone C++ timing audit (ephemeral /tmp Vanilla vs. DR.Walk)
  - Fast smoke mode (`--smoke`) supporting both live FNO checkpoint and zero-checkpoint fallback
"""

from __future__ import annotations

import argparse
import ctypes as ct
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import time

import numpy as np

from . import spline
from .problem import (
    CKPT_DIR,
    CPP_DIR,
    PI,
    REF_DIR,
    SUITE_DIR,
    angles,
    geom,
    params,
    rel,
    savejson,
    shape,
)
from .walks import boundary as make_boundary
from .walks import check_kernels, ensure_cpp_built, estimate, field as make_field, run as run_walks

SEEDS: list[int] = list(range(314159, 314175))
N0_FULL = 512
NB_GRIDREUSE_FULL = 49152
NC_REALLOC_FULL = 1024
NS_REALLOC_FULL = 24064
NF_FULL = 192
GAMMA_DEFAULT = float(json.loads((REF_DIR / "filter.json").read_text(encoding="utf-8"))["gamma"])


class CavityEvaluator:
    """Encapsulates cavity geometry, native C++ engine, COMSOL P4 reference, and optional FNO prior."""

    def __init__(
        self,
        cavity: str = "3lobe",
        *,
        ckpt_path: str | Path | None = None,
        gamma: float = GAMMA_DEFAULT,
        threads: int = 18,
        allow_zero_fallback: bool = False,
    ) -> None:
        if cavity not in ("3lobe", "4lobe"):
            raise ValueError(f"Unsupported cavity '{cavity}'")
        self.cavity = cavity
        self.blind = cavity == "4lobe"
        self.gamma = float(gamma)
        self.threads = int(threads)
        ensure_cpp_built(blind=self.blind)

        prefix = "blind_" if self.blind else ""
        self.gt = dict(np.load(REF_DIR / f"{prefix}gt.npz"))
        self.comsol = json.loads((REF_DIR / f"{prefix}comsol.json").read_text(encoding="utf-8"))
        self.zero_npz = dict(np.load(REF_DIR / f"{prefix}zero.npz"))
        self.c_zero = self.zero_npz["c"]
        self.c0 = self.c_zero[0]

        mask = self.gt["mask"]
        self.xy_field = make_field(self.gt["X"][mask], self.gt["Y"][mask])
        self.y_field = self.gt["L"][mask]

        self.inference = None
        cand = Path(ckpt_path) if ckpt_path is not None else (CKPT_DIR / "prior.pt")
        if cand.is_dir():
            cand = cand / "prior.pt"
        if cand.is_file():
            from .prior import Inference

            self.inference = Inference(cand, cavity=cavity, gamma=self.gamma)
        elif not allow_zero_fallback:
            raise FileNotFoundError(
                f"Frozen FNO checkpoint prior.pt not found at {cand}. "
                "Stage it with `checkpoints/setup_checkpoints.py --local-source <dir>` or pass `--allow-zero-fallback`."
            )

    def trace(self, coef: np.ndarray, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        _, _, _, x, y, tx, ty = geom(t, cavity=self.cavity)
        u, dx, dy, _ = spline.evaluate(coef, x, y)
        return u, dx * tx + dy * ty

    def conditioned_c(self, e_dr: np.ndarray) -> np.ndarray:
        """Condition the frozen FNO adjoint prediction on Stream-0 outer sensor residuals."""
        if self.inference is None:
            return self.c_zero.copy()
        return np.array([self.c0, spline.lift(self.inference.predict(e_dr), self.gamma)])

    def sensors(self, seed: int, n: int) -> tuple[np.ndarray, dict, np.ndarray]:
        from .problem import load as load_fn

        t = angles(128)
        xy = make_boundary(t, outer=True, cavity=self.cavity)
        a, stats = run_walks(xy, n, 0, seed, self.c0, threads=self.threads, blind=self.blind)
        van, cv, beta = estimate(a)
        return np.stack([van, cv]) - load_fn(t, "tgt"), stats, beta

    def adjoint_field(self, seed: int, c: np.ndarray, loads: np.ndarray, n: int) -> tuple[np.ndarray, dict, np.ndarray]:
        a, d = run_walks(self.xy_field, n, 1, seed ^ (1 << 62), c[1], loads, threads=self.threads, blind=self.blind)
        v, z, b = estimate(a)
        return np.stack([v, z]), d, b

    def shapes_gridreuse(
        self,
        seed: int,
        c: np.ndarray,
        loads: np.ndarray,
        *,
        n_boundary: int = NB_GRIDREUSE_FULL,
    ) -> tuple[np.ndarray, list[dict], list[np.ndarray], np.ndarray]:
        """Grid-reuse stencil (k=16, delta=2*pi/128, 128 sites reused for center and +/- neighbors)."""
        t = angles(128)
        delta = 2.0 * PI / 128.0
        q = geom(t, cavity=self.cavity)[1]
        query = make_boundary(t, outer=False, cavity=self.cavity)

        estimates, stats, betas = [], [], []
        for stream, coef in ((1, c[1]), (2, c[0])):
            a, d = run_walks(query, n_boundary, stream, seed, coef, loads, threads=self.threads, blind=self.blind)
            v, z, b = estimate(a)
            v0, dv0 = self.trace(coef, t)
            v_left, v_right = np.roll(v0, 1), np.roll(v0, -1)
            res = []
            for j, f in enumerate((v, z)):
                slope = (np.roll(f, -1) - np.roll(f, 1)) / (2.0 * delta * q)
                if j:
                    slope = slope + float(np.mean(b)) * (dv0 - (v_right - v_left) / (2.0 * delta * q))
                res.append((f, slope))
            estimates.append(np.array(res))
            stats.append(d)
            betas.append(b)
        (lam, ls), (u, us) = (f.transpose(1, 0, 2) for f in estimates)
        return shape(t, u, lam, us, ls, cavity=self.cavity)[0], stats, betas, np.stack((u, lam, us, ls))

    def shapes_realloc(
        self,
        seed: int,
        c: np.ndarray,
        loads: np.ndarray,
        *,
        n_center: int = NC_REALLOC_FULL,
        n_side: int = NS_REALLOC_FULL,
    ) -> tuple[np.ndarray, tuple[list[dict], list[dict]], tuple[list[np.ndarray], list[np.ndarray]], np.ndarray]:
        """Center/side reallocated stencil (k=12, delta=12*pi/1024)."""
        t = angles(128)
        delta = 12.0 * PI / 1024.0
        q = geom(t, cavity=self.cavity)[1]
        q_center = make_boundary(t, outer=False, cavity=self.cavity)
        q_sides = make_boundary(np.stack((t - delta, t + delta), axis=1).ravel(), outer=False, cavity=self.cavity)

        estimates, stats_c, stats_s, betas_c, betas_s = [], [], [], [], []
        for stream, coef in ((1, c[1]), (2, c[0])):
            ac, dc = run_walks(q_center, n_center, stream, seed ^ (1 << 61), coef, loads, threads=self.threads, blind=self.blind)
            vc, zc, bc = estimate(ac)
            as_, ds = run_walks(q_sides, n_side, stream, seed, coef, loads, threads=self.threads, blind=self.blind)
            vs, zs, bs = estimate(as_)
            prev = self.trace(coef, t - delta)[0]
            nxt = self.trace(coef, t + delta)[0]
            dv_exact = self.trace(coef, t)[1]
            res = []
            for j, (cen, sides) in enumerate(((vc, vs), (zc, zs))):
                left, right = sides.reshape(-1, 2).T
                slope = (right - left) / (2.0 * delta * q)
                if j:
                    slope = slope + float(np.mean(bs)) * (dv_exact - (nxt - prev) / (2.0 * delta * q))
                res.append((cen, slope))
            estimates.append(np.array(res))
            stats_c.append(dc)
            stats_s.append(ds)
            betas_c.append(bc)
            betas_s.append(bs)
        (lam, ls), (u, us) = (f.transpose(1, 0, 2) for f in estimates)
        return (
            shape(t, u, lam, us, ls, cavity=self.cavity)[0],
            (stats_c, stats_s),
            (betas_c, betas_s),
            np.stack((u, lam, us, ls)),
        )


def merge_diags(ds: list[dict]) -> dict:
    out = {
        k: sum(int(d[k]) for d in ds)
        for k in ("walks", "steps", "walls", "flats", "invalid", "negative", "overshoot", "vertex_sectors")
    }
    out["rho_min"] = min(float(d["rho_min"]) for d in ds)
    out["rho_max"] = max(float(d["rho_max"]) for d in ds)
    out["seconds"] = sum(float(d["seconds"]) for d in ds)
    return out


def summarize_paired(samples: np.ndarray, truth: np.ndarray, w: np.ndarray | float, seeds: list[int]) -> dict:
    """Paired MSE, variance ratio, and 95% cluster-bootstrap intervals across seeds."""

    def norm2(a: np.ndarray) -> np.ndarray:
        return np.sum((a * a) * w, axis=-1)

    n = len(samples)
    mean_est = samples.mean(0)
    d = samples - truth
    noise = samples - mean_est
    norm = float(norm2(truth))
    sq = norm2(d)
    errs = np.sqrt(sq / norm)
    mse = sq.mean(0) / norm
    var = norm2(noise).sum(0) / (max(n - 1, 1) * norm)

    table: dict = {}
    for i, name in enumerate(("Vanilla WoSt", "DR.Walk")):
        table[name] = dict(
            first_seed_rel=float(errs[0, i]),
            mean_rel=float(errs[:, i].mean()),
            rms_rel=float(np.sqrt(mse[i])),
            relative_mse=float(mse[i]),
            relative_variance=float(var[i]),
            ensemble_mean_rel=rel(mean_est[i], truth, w),
            mc_se_of_mean=float(np.sqrt(var[i] / n)),
            per_seed_min_rel=float(errs[:, i].min()),
            per_seed_max_rel=float(errs[:, i].max()),
            min_seed=int(seeds[int(np.argmin(errs[:, i]))]),
            max_seed=int(seeds[int(np.argmax(errs[:, i]))]),
        )
    table["mse_ratio"] = float(mse[0] / max(mse[1], 1e-30))
    table["variance_ratio"] = float(var[0] / max(var[1], 1e-30))

    if n >= 2:
        rng = np.random.default_rng(44001)
        ids = rng.integers(n, size=(4000, n))
        m = sq[ids].mean(1)
        table["mse_ratio_95pct_bootstrap"] = np.quantile(m[:, 0] / np.maximum(m[:, 1], 1e-30), [0.025, 0.975]).tolist()

        q_arr = np.broadcast_to(w, truth.shape)
        counts = np.eye(n, dtype=float)[ids].sum(1)
        ii, jj = np.triu_indices(n, 1)
        pair_sq = ((samples[ii] - samples[jj]) ** 2) @ q_arr
        variances = ((counts[:, ii] * counts[:, jj]) @ pair_sq) / (n * (n - 1) * norm)
        table["variance_ratio_95pct_bootstrap"] = np.quantile(
            variances[:, 0] / np.maximum(variances[:, 1], 1e-30), [0.025, 0.975]
        ).tolist()
    return table


def truncation_bias(
    ev: CavityEvaluator,
    k: int,
    c_lambda_list: list[np.ndarray],
    beta_u_list: list[float],
    beta_l_list: list[float],
) -> dict:
    """Exact deterministic FD truncation bias of Vanilla (beta=0) vs. DR.Walk against COMSOL P4 GT."""
    gt = ev.gt
    t2048 = gt["t"]
    q2048 = geom(t2048, cavity=ev.cavity)[1]
    t128 = angles(128)
    q128 = geom(t128, cavity=ev.cavity)[1]
    slc = slice(None, None, 16)
    dt = 2.0 * PI * k / 2048.0

    su_van = ((np.roll(gt["u"], -k) - np.roll(gt["u"], k)) / (2.0 * dt * q2048))[slc]
    sl_van = ((np.roll(gt["l"], -k) - np.roll(gt["l"], k)) / (2.0 * dt * q2048))[slc]
    u128, l128, psi_gt = gt["u"][slc], gt["l"][slc], gt["psi"][slc]
    us_gt, ls_gt = gt["us"][slc], gt["ls"][slc]

    psi_van = shape(t128, u128, l128, su_van, sl_van, cavity=ev.cavity)[0]
    _, du_exact = ev.trace(ev.c0, t128)
    du_fd = (ev.trace(ev.c0, t128 + dt)[0] - ev.trace(ev.c0, t128 - dt)[0]) / (2.0 * dt * q128)
    du_corr = du_exact - du_fd

    cl_mean = np.mean(c_lambda_list, axis=0)
    bu_mean = float(np.mean(beta_u_list))
    bl_mean = float(np.mean(beta_l_list))
    _, dl_exact_m = ev.trace(cl_mean, t128)
    dl_fd_m = (ev.trace(cl_mean, t128 + dt)[0] - ev.trace(cl_mean, t128 - dt)[0]) / (2.0 * dt * q128)
    su_dr_m = su_van + bu_mean * du_corr
    sl_dr_m = sl_van + bl_mean * (dl_exact_m - dl_fd_m)
    psi_dr_m = shape(t128, u128, l128, su_dr_m, sl_dr_m, cavity=ev.cavity)[0]

    return dict(
        k=int(k),
        delta_theta=float(dt),
        vanilla_psi=rel(psi_van, psi_gt, q128),
        vanilla_du=rel(su_van, us_gt, q128),
        vanilla_dlambda=rel(sl_van, ls_gt, q128),
        drw_psi_cond_mean=rel(psi_dr_m, psi_gt, q128),
        drw_du_cond_mean=rel(su_dr_m, us_gt, q128),
        drw_dlambda_cond_mean=rel(sl_dr_m, ls_gt, q128),
        mean_beta_u=bu_mean,
        mean_beta_lambda=bl_mean,
    )


def run_benchmark(
    cavity: str = "3lobe",
    *,
    variant: str = "gridreuse_k16",
    seeds: list[int] | None = None,
    n_sensor: int = N0_FULL,
    n_boundary: int = NB_GRIDREUSE_FULL,
    n_field: int = NF_FULL,
    ckpt_path: str | Path | None = None,
    out_dir: str | Path | None = None,
    threads: int = 18,
    allow_zero_fallback: bool = False,
) -> dict:
    """Run paired Vanilla WoSt vs. DR.Walk evaluation on 3-lobe or blind 4-lobe cavity."""
    seed_list = list(SEEDS if seeds is None else seeds)
    ev = CavityEvaluator(
        cavity=cavity,
        ckpt_path=ckpt_path,
        threads=threads,
        allow_zero_fallback=allow_zero_fallback,
    )
    out = Path(out_dir) if out_dir is not None else (SUITE_DIR / "outputs" / f"{cavity}_{variant}")
    out.mkdir(parents=True, exist_ok=True)

    t128 = angles(128)
    q128 = geom(t128, cavity=cavity)[1]
    psi_gt = ev.gt["psi"][::16]
    e_gt = ev.gt["e"][::16]

    rows, psi_samples, field_samples, outer_samples = [], [], [], []
    cl_list, bu_list, bl_list = [], [], []
    t_all = time.perf_counter()

    for seed in seed_list:
        tic = time.perf_counter()
        e, d0, b0 = ev.sensors(seed, n_sensor)
        c = ev.conditioned_c(e[1])
        if variant == "gridreuse_k16":
            p, (d1, d2), (b1, b2), tr = ev.shapes_gridreuse(seed, c, e, n_boundary=n_boundary)
            d1_info, d2_info = d1, d2
            bu_eff, bl_eff = float(np.mean(b2)), float(np.mean(b1))
            beta_rec = dict(beta_sensor=b0, beta_lambda_boundary=b1, beta_u=b2)
        elif variant == "realloc_k12":
            nc = max(2, int(round(NC_REALLOC_FULL * (n_boundary / NB_GRIDREUSE_FULL))))
            nc += nc % 2
            ns = max(2, int(round(NS_REALLOC_FULL * (n_boundary / NB_GRIDREUSE_FULL))))
            ns += ns % 2
            p, (ds_c, ds_s), (bs_c, bs_s), tr = ev.shapes_realloc(seed, c, e, n_center=nc, n_side=ns)
            d1_info = dict(center=ds_c[0], sides=ds_s[0], total=merge_diags([ds_c[0], ds_s[0]]))
            d2_info = dict(center=ds_c[1], sides=ds_s[1], total=merge_diags([ds_c[1], ds_s[1]]))
            bu_eff, bl_eff = float(np.mean(bs_s[1])), float(np.mean(bs_s[0]))
            beta_rec = dict(
                beta_sensor=b0,
                beta_lambda_center=bs_c[0],
                beta_lambda_sides=bs_s[0],
                beta_u_center=bs_c[1],
                beta_u_sides=bs_s[1],
            )
        else:
            raise ValueError(f"Unknown variant '{variant}'")

        f, df, bf = ev.adjoint_field(seed, c, e, n_field)
        elapsed = time.perf_counter() - tic

        metrics = [
            dict(psi=rel(p[j], psi_gt, q128), field=rel(f[j], ev.y_field, 1.0), outer=rel(e[j], e_gt, 1.0))
            for j in range(2)
        ]
        row = dict(
            seed=int(seed),
            variant=variant,
            seconds=float(elapsed),
            vanilla=metrics[0],
            dr_walk=metrics[1],
            **beta_rec,
            beta_lambda_field=bf,
            stream0=d0,
            stream1_boundary=d1_info,
            stream1_field=df,
            stream2=d2_info,
        )
        np.savez_compressed(out / f"repeat_{seed}.npz", psi=p, field=f, sensor=e, ul=tr, conditioned_lambda=c[1])
        rows.append(row)
        psi_samples.append(p)
        field_samples.append(f)
        outer_samples.append(e)
        cl_list.append(c[1])
        bu_list.append(bu_eff)
        bl_list.append(bl_eff)
        print(
            f"[{cavity}/{variant}] seed={seed} ({elapsed:.2f}s) "
            f"psi: Van={metrics[0]['psi']:.2%} DRW={metrics[1]['psi']:.2%} | "
            f"lam: Van={metrics[0]['field']:.2%} DRW={metrics[1]['field']:.2%}",
            flush=True,
        )

    psi_arr = np.stack(psi_samples)
    field_arr = np.stack(field_samples)
    outer_arr = np.stack(outer_samples)
    psi_sum = summarize_paired(psi_arr, psi_gt, q128, seed_list)
    lam_sum = summarize_paired(field_arr, ev.y_field, 1.0, seed_list)
    out_sum = summarize_paired(outer_arr, e_gt, 1.0, seed_list)

    all_diags = []
    for r in rows:
        all_diags.extend([r["stream0"], r["stream1_field"]])
        if variant == "gridreuse_k16":
            all_diags.extend([r["stream1_boundary"], r["stream2"]])
        else:
            all_diags.extend([
                r["stream1_boundary"]["center"],
                r["stream1_boundary"]["sides"],
                r["stream2"]["center"],
                r["stream2"]["sides"],
            ])
    diag_agg = merge_diags(all_diags)
    k_val = 16 if variant == "gridreuse_k16" else 12
    trunc = truncation_bias(ev, k_val, cl_list, bu_list, bl_list)

    result = dict(
        cavity=cavity,
        variant=variant,
        k=k_val,
        delta_theta=2.0 * PI * k_val / 2048.0,
        repeats=len(seed_list),
        seeds=seed_list,
        used_live_checkpoint=ev.inference is not None,
        total_seconds=time.perf_counter() - t_all,
        mean_seconds=float(np.mean([r["seconds"] for r in rows])),
        psi=psi_sum,
        **{"lambda": lam_sum},
        outer=out_sum,
        truncation_bias=trunc,
        diagnostics=diag_agg,
        per_seed=rows,
    )
    savejson(out / f"benchmark_{variant}.json", result)
    return result


def run_ewc_timing_audit(
    *,
    ckpt_path: str | Path | None = None,
    threads: int = 18,
    n_sensor: int = N0_FULL,
    n_boundary: int = NB_GRIDREUSE_FULL,
    n_field: int = NF_FULL,
    repeats: int = 3,
    allow_zero_fallback: bool = False,
) -> dict:
    """Measure standalone C++ Vanilla (zero spline eval) vs. standalone DR.Walk EWC timing ratio."""
    ev = CavityEvaluator("3lobe", ckpt_path=ckpt_path, threads=threads, allow_zero_fallback=allow_zero_fallback)
    seed = SEEDS[0]
    t128 = angles(128)
    q_s0 = make_boundary(t128, outer=True, cavity="3lobe")
    q_b = make_boundary(t128, outer=False, cavity="3lobe")
    e0, _, _ = ev.sensors(seed, n_sensor)
    c_pair = ev.conditioned_c(e0[1])

    t_fno_l, t_lift_l = [], []
    if ev.inference is not None:
        _ = ev.inference.predict(e0[1])
        for _ in range(5):
            t0 = time.perf_counter()
            raw_l = ev.inference.predict(e0[1])
            t1 = time.perf_counter()
            _ = spline.lift(raw_l, ev.gamma)
            t2 = time.perf_counter()
            t_fno_l.append(t1 - t0)
            t_lift_l.append(t2 - t1)
    fno_med = float(np.median(t_fno_l)) if t_fno_l else 0.0
    lift_med = float(np.median(t_lift_l)) if t_lift_l else 0.0

    src = (CPP_DIR / "wost2d_robin.cpp").read_text(encoding="utf-8")
    src_van = src
    for old, new in (
        ("struct Scores{double y=0,ycv=0,p=0;};", "struct Scores{double y=0;};"),
        ("s.y+=k*interp(load,t,ns);s.ycv+=k*interp(load+ns,t,ns);", "s.y+=k*interp(load,t,ns);"),
        ("double a=k*4*(p.x*p.x-p.y*p.y)/p.sq();s.y+=a;s.ycv+=a;", "double a=k*4*(p.x*p.x-p.y*p.y)/p.sq();s.y+=a;"),
        ("s.p+=coeff*sp.eval<1>(z,e.n)+throughput*mass/den*sp.eval<0>(x);", "// standalone vanilla"),
        (
            "if(!adj){double f=k*(2+1.5*cos(PI*p.x)*sin(PI*p.y));s.y+=f;s.ycv+=f;}\n                s.p+=k*sp.eval<2>(p);",
            "if(!adj){double f=k*(2+1.5*cos(PI*p.x)*sin(PI*p.y));s.y+=f;}",
        ),
        ("s.p+=throughput*k*sp.eval<3>(z,e.n,e.mu);", "// standalone vanilla"),
        ("double v=p.sp.eval<0>(x);", "double v=0; (void)v;"),
        (
            "double *b=o+7*(i>=count/2),c=f.p-v;\n                b[0]+=f.y;b[1]+=f.ycv;b[2]+=c;b[3]+=f.y*f.y;b[4]+=f.ycv*f.ycv;b[5]+=c*c;b[6]+=c*f.ycv;",
            "double *b=o+7*(i>=count/2);\n                b[0]+=f.y;b[3]+=f.y*f.y;",
        ),
    ):
        if old not in src_van:
            raise RuntimeError(f"Expected C++ pattern missing: {old}")
        src_van = src_van.replace(old, new, 1)

    src_drw = src
    for old, new in (
        ("struct Scores{double y=0,ycv=0,p=0;};", "struct Scores{double ycv=0,p=0;};"),
        ("s.y+=k*interp(load,t,ns);s.ycv+=k*interp(load+ns,t,ns);", "s.ycv+=k*interp(load+ns,t,ns);"),
        ("double a=k*4*(p.x*p.x-p.y*p.y)/p.sq();s.y+=a;s.ycv+=a;", "double a=k*4*(p.x*p.x-p.y*p.y)/p.sq();s.ycv+=a;"),
        ("if(!adj){double f=k*(2+1.5*cos(PI*p.x)*sin(PI*p.y));s.y+=f;s.ycv+=f;}", "if(!adj){double f=k*(2+1.5*cos(PI*p.x)*sin(PI*p.y));s.ycv+=f;}"),
        (
            "b[0]+=f.y;b[1]+=f.ycv;b[2]+=c;b[3]+=f.y*f.y;b[4]+=f.ycv*f.ycv;b[5]+=c*c;b[6]+=c*f.ycv;",
            "b[1]+=f.ycv;b[2]+=c;b[4]+=f.ycv*f.ycv;b[5]+=c*c;b[6]+=c*f.ycv;",
        ),
    ):
        if old not in src_drw:
            raise RuntimeError(f"Expected C++ pattern missing: {old}")
        src_drw = src_drw.replace(old, new, 1)

    tmp_dir = Path(tempfile.mkdtemp(prefix="drwalk_ewc_", dir="/tmp"))
    try:
        van_cpp, drw_cpp = tmp_dir / "van.cpp", tmp_dir / "drw.cpp"
        van_so, drw_so = tmp_dir / "van.dylib", tmp_dir / "drw.dylib"
        van_cpp.write_text(src_van, encoding="utf-8")
        drw_cpp.write_text(src_drw, encoding="utf-8")
        flags = ["clang++", "-O3", "-std=c++17", "-pthread", "-fPIC", "-dynamiclib"]
        subprocess.run(flags + [str(van_cpp), "-o", str(van_so)], check=True)
        subprocess.run(flags + [str(drw_cpp), "-o", str(drw_so)], check=True)

        def _load(so_path: Path) -> ct.CDLL:
            lib = ct.CDLL(str(so_path))
            arr = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
            lib.walk.argtypes = [ct.c_int] * 3 + [ct.c_uint64, ct.c_int, arr, arr, ct.c_int, arr, ct.c_double, arr, arr]
            lib.walk.restype = None
            return lib

        lib_van, lib_drw = _load(van_so), _load(drw_so)

        def _time_pass(lib: ct.CDLL) -> float:
            total = 0.0
            for xy, n_w, stream, sd, coef, lds in (
                (q_s0, n_sensor, 0, seed, c_pair[0], np.zeros((2, 128))),
                (q_b, n_boundary, 1, seed, c_pair[1], e0),
                (ev.xy_field, n_field, 1, seed ^ (1 << 62), c_pair[1], e0),
                (q_b, n_boundary, 2, seed, c_pair[0], e0),
            ):
                out = np.zeros((len(xy), 16), dtype=np.float64)
                st = np.zeros(9, dtype=np.float64)
                t0 = time.perf_counter()
                lib.walk(
                    len(xy), n_w, threads, int(sd), int(stream),
                    np.ascontiguousarray(xy, float), np.ascontiguousarray(coef, float),
                    lds.shape[1], np.ascontiguousarray(lds, float), 1.0, out, st,
                )
                total += time.perf_counter() - t0
            return total

        van_times, drw_times = [], []
        for _ in range(repeats):
            van_times.append(_time_pass(lib_van))
            drw_times.append(_time_pass(lib_drw))
        med_van, med_drw = float(np.median(van_times)), float(np.median(drw_times))
        return dict(
            vanilla_walk_median_sec=med_van,
            drw_walk_median_sec=med_drw,
            spline_eval_walk_ratio=med_drw / med_van,
            fno_lambda_median_sec=fno_med,
            lift_lambda_median_sec=lift_med,
            ewc_wall_ratio_online1=(med_drw + fno_med + lift_med) / med_van,
            repeats=repeats,
        )
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def run_smoke(
    *,
    ckpt_path: str | Path | None = None,
    out_dir: str | Path | None = None,
    threads: int = 8,
) -> dict:
    """Fast end-to-end smoke check: C++ kernels + 3-lobe & blind 4-lobe grid-reuse walks."""
    out = Path(out_dir) if out_dir is not None else (SUITE_DIR / "outputs" / "smoke")
    out.mkdir(parents=True, exist_ok=True)
    k3 = check_kernels(blind=False, n_points=512)
    k4 = check_kernels(blind=True, n_points=512)
    r3 = run_benchmark(
        "3lobe",
        variant="gridreuse_k16",
        seeds=[314167],
        n_sensor=64,
        n_boundary=512,
        n_field=16,
        ckpt_path=ckpt_path,
        out_dir=out / "3lobe",
        threads=threads,
        allow_zero_fallback=True,
    )
    r4 = run_benchmark(
        "4lobe",
        variant="gridreuse_k16",
        seeds=[314167],
        n_sensor=64,
        n_boundary=512,
        n_field=16,
        ckpt_path=ckpt_path,
        out_dir=out / "4lobe",
        threads=threads,
        allow_zero_fallback=True,
    )
    summary = dict(
        kernel_3lobe_max_err=max(v for k, v in k3.items() if k.startswith("max_") or k.startswith("radius_")),
        kernel_4lobe_max_err=max(v for k, v in k4.items() if k.startswith("max_") or k.startswith("radius_")),
        three_lobe=dict(
            psi_van_rel=r3["psi"]["Vanilla WoSt"]["first_seed_rel"],
            psi_drw_rel=r3["psi"]["DR.Walk"]["first_seed_rel"],
            psi_mse_ratio=r3["psi"]["mse_ratio"],
            lam_van_rel=r3["lambda"]["Vanilla WoSt"]["first_seed_rel"],
            lam_drw_rel=r3["lambda"]["DR.Walk"]["first_seed_rel"],
            lam_mse_ratio=r3["lambda"]["mse_ratio"],
        ),
        four_lobe=dict(
            psi_van_rel=r4["psi"]["Vanilla WoSt"]["first_seed_rel"],
            psi_drw_rel=r4["psi"]["DR.Walk"]["first_seed_rel"],
            psi_mse_ratio=r4["psi"]["mse_ratio"],
            lam_van_rel=r4["lambda"]["Vanilla WoSt"]["first_seed_rel"],
            lam_drw_rel=r4["lambda"]["DR.Walk"]["first_seed_rel"],
            lam_mse_ratio=r4["lambda"]["mse_ratio"],
        ),
    )
    savejson(out / "smoke_summary.json", summary)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cavity", choices=("3lobe", "4lobe", "both"), default="3lobe")
    ap.add_argument("--variant", choices=("gridreuse_k16", "realloc_k12"), default="gridreuse_k16")
    ap.add_argument("--smoke", action="store_true", help="Run fast kernel + 1-seed smoke evaluation")
    ap.add_argument("--ewc-timing", action="store_true", help="Also run standalone EWC C++ timing audit")
    ap.add_argument("--ckpt-dir", type=Path, default=CKPT_DIR, help="Directory containing prior.pt")
    ap.add_argument("--out-dir", type=Path, default=SUITE_DIR / "outputs" / "eval")
    ap.add_argument("--threads", type=int, default=18)
    ap.add_argument("--seeds", type=int, nargs="*", default=None)
    ap.add_argument("--allow-zero-fallback", action="store_true")
    args = ap.parse_args()

    if args.smoke:
        res = run_smoke(ckpt_path=args.ckpt_dir, out_dir=args.out_dir, threads=args.threads)
        print(json.dumps(res, indent=2))
        return

    cavities = ("3lobe", "4lobe") if args.cavity == "both" else (args.cavity,)
    out_summary = {}
    for cav in cavities:
        out_summary[cav] = run_benchmark(
            cav,
            variant=args.variant,
            seeds=args.seeds,
            ckpt_path=args.ckpt_dir,
            out_dir=args.out_dir / f"{cav}_{args.variant}",
            threads=args.threads,
            allow_zero_fallback=args.allow_zero_fallback,
        )
    if args.ewc_timing:
        ewc = run_ewc_timing_audit(
            ckpt_path=args.ckpt_dir,
            threads=args.threads,
            allow_zero_fallback=args.allow_zero_fallback,
        )
        savejson(args.out_dir / "ewc_timing.json", ewc)
        out_summary["ewc_timing"] = ewc
    print(f"Evaluation complete -> {args.out_dir}")


__all__ = [
    "CavityEvaluator",
    "SEEDS",
    "merge_diags",
    "run_benchmark",
    "run_ewc_timing_audit",
    "run_smoke",
    "summarize_paired",
    "truncation_bias",
]

if __name__ == "__main__":
    main()
