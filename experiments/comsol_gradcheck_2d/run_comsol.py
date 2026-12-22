"""Compile, execute, and postprocess independent COMSOL Multiphysics 6.2 P4-FEM references.

Supports both the 3-lobed cavity (`ComsolExp1.java`) and the blind 4-lobed cavity
(`ComsolBlind.java`). Precomputed COMSOL P4 reference outputs are included in
`references/` so COMSOL is only required if regenerating the FEM ground truth.
"""

from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path
import shutil
import subprocess

import numpy as np

from .problem import COMSOL_DIR, PI, SUITE_DIR, angles, geom, load, rel, savejson, shape


def velocity(t: np.ndarray, d: int) -> tuple[str, np.ndarray]:
    """13 linearly independent radial boundary perturbation velocities for COMSOL FD check."""
    if d == 0:
        return "constant", np.full_like(t, 0.4)
    if d < 9:
        k = (1 + d) // 2
        return ("cos" if d % 2 else "sin") + str(k), 0.4 * (np.cos if d % 2 else np.sin)(k * t)
    j = [1, 4, 7, 10][d - 9]
    return f"bump_{j}pi_6", 0.4 * ((1.0 + np.cos(t - j * PI / 6.0)) / 2.0) ** 8


def run_comsol_batch(
    *,
    cavity: str = "3lobe",
    work_dir: Path | None = None,
    comsol_bin: str | None = None,
    threads: int = 6,
) -> Path:
    """Compile and run COMSOL 6.2 batch job for 61 independent FEM solves."""
    java_name = "ComsolBlind.java" if cavity == "4lobe" else "ComsolExp1.java"
    cls_name = java_name.replace(".java", ".class")
    comsol = comsol_bin or os.environ.get("COMSOL") or shutil.which("comsol")
    if not comsol:
        raise FileNotFoundError(
            "COMSOL executable not found. Set COMSOL=/path/to/comsol or pass --comsol-bin. "
            "Precomputed P4 references are already provided under references/."
        )
    build = (work_dir or (SUITE_DIR / "outputs" / f"comsol_{cavity}")).resolve()
    build.mkdir(parents=True, exist_ok=True)
    prefs = build / ".prefs"
    tmp = build / ".tmp"
    prefs.mkdir(parents=True, exist_ok=True)
    tmp.mkdir(parents=True, exist_ok=True)

    shutil.copyfile(COMSOL_DIR / java_name, build / java_name)
    cmd = [comsol, "-prefsdir", str(prefs), "-tmpdir", str(tmp)]
    subprocess.run(cmd + ["compile", java_name], cwd=build, check=True)
    log_path = build / "batch.log"
    with log_path.open("w", encoding="utf-8") as fh:
        subprocess.run(
            cmd + ["-np", str(threads), "batch", "-inputfile", cls_name, "-nosave"],
            cwd=build,
            stdout=fh,
            stderr=subprocess.STDOUT,
            check=True,
        )
    return log_path


def parse_batch_log(log_path: str | Path, out_dir: str | Path, *, cavity: str = "3lobe") -> dict:
    """Parse COMSOL 6.2 batch log into gt.npz, coarse.npz, comsol.json, and trace CSVs."""
    log = Path(log_path)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    lines = log.read_text(encoding="utf-8").splitlines()
    if "EXP1_COMPLETE" not in lines:
        raise RuntimeError(f"Incomplete COMSOL batch log: {log}")

    solves: dict[tuple[float, bool, int, float], dict[str, float]] = {}
    adj: dict[float, np.ndarray] = {}
    raw: dict[float, list[list[str]]] = {0.025: [], 0.05: []}
    names = "triangles dof J perimeter_out perimeter_in area flux energy seconds".split()
    for line in lines:
        parts = line.split(",")
        if parts[0] == "EXP1":
            key = (float(parts[1]), parts[2] == "true", int(parts[3]), float(parts[4]))
            solves[key] = dict(zip(names, map(float, parts[5:]), strict=True))
        elif parts[0] == "ADJ":
            adj[float(parts[1])] = np.array(parts[2:], dtype=float)
        elif parts[0] == "FIELD":
            h_val = float(parts[1])
            if int(parts[2]) != len(raw[h_val]):
                raise RuntimeError(f"Non-sequential FIELD index in {log}")
            raw[h_val].append(parts[3:])
    if len(solves) != 61:
        raise RuntimeError(f"Expected 61 COMSOL solves, found {len(solves)}")

    prefix = "blind_" if cavity == "4lobe" else ""
    with (out / f"{prefix}comsol_solves.csv").open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["hmax", "adjoint", "direction", "t", *names])
        for k, v in solves.items():
            writer.writerow([*k, *v.values()])

    n = 2048
    t = angles(n)
    r, q, _, _, _, tx, ty = geom(t, cavity=cavity)
    X, Y = np.meshgrid(np.linspace(-1.0, 1.0, 129), np.linspace(-1.0, 1.0, 129))
    R = np.hypot(X, Y)
    mask = (R < 1.0) & (R > geom(np.arctan2(Y, X), cavity=cavity)[0])

    ref: dict[float, dict] = {}
    base: dict[str, dict] = {}
    gt: dict = {}
    for h_val in (0.05, 0.025):
        data = np.array(raw[h_val], dtype=float).T
        if data.shape != (6, 20737):
            raise RuntimeError(f"Unexpected FIELD table shape {data.shape}")
        u, lam, ux, uy, lx, ly = data[:, :n]
        us = tx * ux + ty * uy
        ls = tx * lx + ty * ly
        psi, no_tan = shape(t, u, lam, us, ls, cavity=cavity)
        outer = data[0, n : 2 * n]
        field_grid = data[:2, 2 * n :].reshape(2, 129, 129)
        field_grid[:, ~mask] = np.nan
        if not (np.isfinite(field_grid[:, mask]).all() and np.isfinite(data[:, : 2 * n]).all()):
            raise RuntimeError("Non-finite COMSOL field samples detected")
        gt = dict(
            t=t,
            u=u,
            l=lam,
            us=us,
            ls=ls,
            psi=psi,
            no=no_tan,
            outer=outer,
            e=outer - load(t, "tgt"),
            X=X,
            Y=Y,
            mask=mask,
            U=field_grid[0],
            L=field_grid[1],
        )
        ref[h_val] = gt
        npz_name = f"{prefix}gt.npz" if h_val == 0.025 else f"{prefix}coarse.npz"
        np.savez_compressed(out / npz_name, **gt)
        base[str(h_val)] = dict(
            **solves[(h_val, True, -1, 0.0)],
            adj_flux=float(adj[h_val][0]),
            adj_energy=float(adj[h_val][1]),
            lambda_l2=float(np.sqrt(adj[h_val][-1])),
        )

    mesh = {
        k: rel(ref[0.05][k][mask], gt[k][mask]) if k in ("U", "L") else rel(ref[0.05][k], gt[k], q if k != "outer" else 1.0)
        for k in "u l us ls psi outer U L".split()
    }
    rows, sources = [], []
    for d in range(16):
        if d < 13:
            name, v = velocity(t, d)
            exact = float(-2.0 * PI * np.mean(gt["psi"] * r * v))
        else:
            name, exact = ["1", "x", "y"][d - 13], float(adj[0.025][d - 11])
        for dt in ((0.001, 0.002) if d < 13 else (0.001,)):
            jp, jm = (solves[(0.025, False, d, dt * sgn)]["J"] for sgn in (1.0, -1.0))
            fd = (jp - jm) / (2.0 * dt)
            entry = dict(name=name, t=dt, Jplus=jp, Jminus=jm, fd=fd, adjoint=exact, rel_error=abs(fd - exact) / abs(exact))
            (rows if d < 13 else sources).append(entry)

    errors = {str(dt): max(v["rel_error"] for v in rows if v["t"] == dt) for dt in (0.001, 0.002)}
    tests = {}
    for k in (2, 4, 6, 8, 10, 12, 16):
        dt = 2.0 * PI * k / n
        su, sl = ((np.roll(arr, -k) - np.roll(arr, k)) / (2.0 * dt * q) for arr in (gt["u"], gt["l"]))
        pp = shape(t, gt["u"], gt["l"], su, sl, cavity=cavity)[0]
        slc = slice(None, None, 16)
        tests[str(k)] = dict(
            delta_theta=dt,
            du=rel(su[slc], gt["us"][slc], q[slc]),
            dlambda=rel(sl[slc], gt["ls"][slc], q[slc]),
            psi=rel(pp[slc], gt["psi"][slc], q[slc]),
        )

    report = dict(
        version=next(s.split(",", 1)[1] for s in lines if s.startswith("VERSION,")),
        order=4,
        geometry_order="quartic",
        curve_rtol=1e-10,
        base=base,
        coarse_vs_fine_rel=mesh,
        max_abs_forward_flux=max(abs(v["flux"]) for v in solves.values()),
        max_abs_forward_energy=max(abs(v["energy"]) for v in solves.values()),
        forward_only_solves=sum(not k[1] for k in solves),
        independent_shape_directions=13,
        shape_velocity="0.4 times constant, sin/cos m=1..4, or ((1+cos(theta-center))/2)^8 at centers j*pi/6, j=1,4,7,10",
        shape_fd=rows,
        max_shape_rel=errors,
        source_fd=sources,
        max_source_rel=max(v["rel_error"] for v in sources),
        tangent_truncation=tests,
        omission_rel=rel(gt["no"], gt["psi"], q),
        sign_flip_ds_fraction=float(q[gt["psi"] * gt["no"] < 0].sum() / q.sum()),
        psi_range=[float(gt["psi"].min()), float(gt["psi"].max())],
        balance_ratio=float(min(gt["psi"].max(), -gt["psi"].min()) / abs(gt["psi"]).max()),
        lambda_range=[float(np.nanmin(gt["L"])), float(np.nanmax(gt["L"]))],
        grid_points=int(mask.sum()),
    )
    savejson(out / f"{prefix}comsol.json", report)
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cavity", choices=("3lobe", "4lobe"), default="3lobe")
    ap.add_argument("--parse-log", type=Path, default=None, help="Parse an existing COMSOL batch.log without running COMSOL")
    ap.add_argument("--out-dir", type=Path, default=SUITE_DIR / "outputs" / "comsol_parsed")
    ap.add_argument("--comsol-bin", type=str, default=None)
    ap.add_argument("--threads", type=int, default=6)
    args = ap.parse_args()
    log = args.parse_log or run_comsol_batch(cavity=args.cavity, work_dir=args.out_dir, comsol_bin=args.comsol_bin, threads=args.threads)
    report = parse_batch_log(log, args.out_dir, cavity=args.cavity)
    print(
        f"COMSOL ({args.cavity}) parsed: max_shape_fd={report['max_shape_rel']} "
        f"max_source_fd={report['max_source_rel']:.3e} omission_rel={report['omission_rel']:.4%}"
    )


__all__ = ["parse_batch_log", "run_comsol_batch", "velocity"]

if __name__ == "__main__":
    main()
