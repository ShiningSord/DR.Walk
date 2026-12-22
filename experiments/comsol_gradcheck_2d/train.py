"""From-scratch convex P1 dataset generation, FNO2d training, and held-out Sobolev gamma selection."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from .data2d import R, SEED, T, TRAIN, VALID, X, Y, generate_dataset, modes, volume
from .prior import FNO2d, SpectralConv2d
from .problem import SUITE_DIR, savejson
from .spline import evaluate, lift

FILTER_CANDIDATES = (0.0, 0.2, 1.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0, 256.0)


def select_sobolev_gamma(out_dir: str | Path, *, candidates: tuple[float, ...] = FILTER_CANDIDATES) -> dict:
    """Select biharmonic Sobolev filter gamma strictly on the held-out convex validation split."""
    out = Path(out_dir)
    with np.load(out / "convex.npz") as data:
        n_val = int(len(data["geometry"]) - int(json.loads((out / "dataset.json").read_text())["train"]))
        n_train = int(len(data["geometry"]) - n_val)
        geo, sigma, h, fc, gc, target, feat = (
            data[k][n_train:] for k in ("geometry", "sigma", "h", "fc", "gc", "target", "features")
        )
    raw = np.load(out / "validation.npy")
    if len(raw) != len(geo):
        raise ValueError(f"Validation mismatch: raw={len(raw)} vs geo={len(geo)}")

    rows = []
    ct_arr, st_arr = np.cos(T), np.sin(T)
    for gamma in candidates:
        errors = []
        for i, grid in enumerate(raw):
            c = lift(grid, gamma)
            mask = (feat[i, 0] > 0.0) & (R < 1.0)
            x, y = X[mask], Y[mask]
            p, _, _, op = evaluate(c, x, y, float(sigma[i]))
            f = volume(x, y, fc[i])
            a_out, dx, dy, _ = evaluate(c, ct_arr, st_arr)
            outer = dx * ct_arr + dy * st_arr + 2.0 * a_out - gc[i] @ modes(T)
            _, b, d, e, j_val = geo[i]
            r = geo[i] @ modes(T)
            dr = -b * st_arr + d * ct_arr - 2.0 * e * np.sin(2.0 * T) + 2.0 * j_val * np.cos(2.0 * T)
            q = np.hypot(r, dr)
            a_in, dx, dy, _ = evaluate(c, r * ct_arr, r * st_arr)
            inner = (dx * (-r * ct_arr - dr * st_arr) + dy * (-r * st_arr + dr * ct_arr)) / q + float(h[i]) * a_in
            errors.append([
                float(np.mean((op - f) ** 2)),
                float(np.mean(outer**2)),
                float(np.average(inner**2, weights=q)),
                float(np.mean((p - target[i][mask]) ** 2)),
                float(np.mean(target[i][mask] ** 2)),
                float(np.mean((p - grid[mask]) ** 2)),
            ])
        lap, wall, hole, mse, v, change = np.mean(errors, axis=0)
        rows.append(
            dict(
                gamma=float(gamma),
                volume_rms=float(np.sqrt(lap)),
                outer_rms=float(np.sqrt(wall)),
                inner_rms=float(np.sqrt(hole)),
                validation_rel=float(np.sqrt(mse / v)),
                perturbation_rel=float(np.sqrt(change / v)),
                criterion=float(lap * 0.25**2 + wall + hole),
            )
        )

    eligible = [r for r in rows if r["perturbation_rel"] <= 0.02] or rows
    best = min(eligible, key=lambda r: r["criterion"])
    report = dict(
        gamma=float(best["gamma"]),
        rule="Minimize (0.25 * volume RMS)^2 + outer Robin MSE + inner Robin MSE with <=2% change in the physical-domain field.",
        validation_indices=[n_train, n_train + n_val - 1],
        rows=rows,
    )
    savejson(out / "filter.json", report)
    return report


def train_prior(
    out_dir: str | Path,
    *,
    reuse_data: bool = False,
    n_train: int = TRAIN,
    n_valid: int = VALID,
    steps: int = 3000,
    batch_size: int = 16,
    seed: int = SEED,
    device: str = "auto",
) -> dict:
    """Train the 97x97 Cartesian FNO2d prior from scratch on strictly convex P1 FEM cases."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if not reuse_data or not (out / "convex.npz").is_file():
        generate_dataset(out, n_train=n_train, n_valid=n_valid, seed=seed)

    torch.set_num_threads(6)
    torch.manual_seed(seed)
    dev = ("mps" if torch.backends.mps.is_available() else "cpu") if device == "auto" else device

    with np.load(out / "convex.npz") as ds:
        x = torch.from_numpy(ds["features"]).to(dev)
        y = torch.from_numpy(ds["target"]).to(dev)
    if len(x) != n_train + n_valid:
        raise ValueError(f"Dataset size {len(x)} does not match n_train + n_valid = {n_train + n_valid}")

    config = dict(width=24, modes=3, layers=4)
    net = FNO2d(**config).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0025, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=5e-5)
    mask = torch.from_numpy((R <= 1.12).astype("float32")).to(dev) * (x[:, 0] >= -0.075)

    start = time.perf_counter()
    history = []
    for it in range(1, steps + 1):
        ids = torch.randint(n_train, (batch_size,)).to(dev)
        pred_b = net(x[ids])
        loss = F.mse_loss(pred_b * mask[ids], y[ids] * mask[ids])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        schedule.step()
        if it in (1, 10, 50) or it % 200 == 0 or it == steps:
            with torch.no_grad():
                yv = y[n_train:] * mask[n_train:]
                pred_v = net(x[n_train:]) * mask[n_train:]
                val = ((pred_v - yv).square().mean() / yv.square().mean()).sqrt().item()
            row = dict(step=it, mse=float(loss.item()), valid_relative_rmse=float(val), elapsed=time.perf_counter() - start)
            history.append(row)
            print(row, flush=True)

    seconds = time.perf_counter() - start
    net.cpu().eval()
    with torch.inference_mode():
        valid_preds = net(x[n_train:].cpu()).numpy()
    np.save(out / "validation.npy", valid_preds)
    torch.save(dict(config=config, net=net.state_dict()), out / "prior.pt")

    def digest(path: Path) -> str:
        return hashlib.sha256(path.read_bytes()).hexdigest()

    info = dict(
        architecture="FNO2d",
        config=config,
        parameters=sum(p.numel() for p in net.parameters()),
        inputs=[
            "cavity SDF",
            "outer disk mask",
            "x",
            "y",
            "volume source / 3",
            "outer load / 3 (radial broadcast through m=2)",
        ],
        output="one 97 x 97 Cartesian field per call, shared weights for both PDEs",
        physics="Unobserved training sigma and h_R are sampled independently. The operator learns the conditional mean.",
        optimizer="AdamW",
        loss="MSE on physical domain plus continuation collars of 0.075 inside and 0.12 outside",
        train_seed=int(seed),
        batch_size=int(batch_size),
        steps=int(steps),
        history=history,
        train_seconds=seconds,
        device=dev,
        torch_version=str(torch.__version__),
        model_sha256=digest(out / "prior.pt"),
        dataset_sha256=digest(out / "convex.npz"),
    )
    savejson(out / "train.json", info)
    filt = select_sobolev_gamma(out)
    info["selected_gamma"] = filt["gamma"]
    print(f"Trained FNO2d ({info['parameters']:,} params) in {seconds:.1f}s; selected gamma={filt['gamma']}", flush=True)
    return info


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=Path, default=SUITE_DIR / "outputs" / "train", help="Output directory")
    ap.add_argument("--reuse-data", action="store_true", help="Reuse existing convex.npz in --out-dir")
    ap.add_argument("--steps", type=int, default=3000, help="AdamW training steps")
    ap.add_argument("--batch-size", type=int, default=16, help="Mini-batch size")
    ap.add_argument("--n-train", type=int, default=TRAIN, help="Convex training cases")
    ap.add_argument("--n-valid", type=int, default=VALID, help="Convex held-out validation cases")
    ap.add_argument("--device", type=str, default="auto", choices=("auto", "cpu", "mps"))
    args = ap.parse_args()
    train_prior(
        args.out_dir,
        reuse_data=args.reuse_data,
        n_train=args.n_train,
        n_valid=args.n_valid,
        steps=args.steps,
        batch_size=args.batch_size,
        device=args.device,
    )


__all__ = ["FILTER_CANDIDATES", "FNO2d", "SpectralConv2d", "select_sobolev_gamma", "train_prior"]

if __name__ == "__main__":
    main()
