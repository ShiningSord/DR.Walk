# Phase 1: 3D Four-Physics `ICML` Inverse Sculpting & Mode-B $p$-Scaling

Complete, standalone implementation (part of [DR.Walk](https://github.com/shiningsord/DR.Walk) by [Zixiao Wang](https://shiningsord.github.io/), Microelectronics Thrust, HKUST(GZ)) reproducing:
- **`Fig. 1`** (Page-1 Teaser): Simultaneous 360 s inverse sculpting of four distinct PDE physics (`I` Volumetric Source, `C` Robin, `M` Dirichlet, `L` Pure Neumann) from initial spheres using **DR.Walk + 3D FNO**.
- **`Sec. 5.3` & `Fig. 8a–b`**: Equal-360 s 6-method benchmark and prior-quality spectrum.
- **`Fig. 8c`**: 3D Mode-B parameter-dimension scaling across $p \in \{126, 486, 1926, 7686\}$ (`p_scaling/`), showing $O(1)$ adjoint prior cost (`0.49 -> 0.84 s`, 157 KB) vs. $O(p)$ forward sensitivities (`46x`) and central FD (`3,680x`).
- **`App. D.1` (`Tab. 3` & `Eq. 19`)**: 16-repeat 9-arm dual-channel control-variate split ablation (`run_ablation.py`) and prospective analytic + 8-shape Dirichlet curvature verification (`verify_curvature.py`).
- **`App. D.2` (`Tab. 4` & `Fig. 10`)**: Full 360 s (6 methods) and extended 720 s (3 methods) sculpting breakdown with blind `raw4k` walk audits.
- **`App. C.1–C.3` (`Alg. 1`, `Tab. 2`)**: Metal kernels, shared watertight geometry pipeline, frozen OOD surrogates, and GPU Metal LBVH Fast-SDF autograd.

---

## Quick Start & One-Click Commands

Run from this directory (`experiments/icml_sculpt_3d/`) or via the top-level `./reproduce_fig1.sh`:

```bash
# 1. Zero-checkpoint smoke test (3 steps of DR.Walk + Coarse FVM + blind audit, ~10 s)
./reproduce.sh --mode smoke

# 2. Smoke test with frozen 3D FNO checkpoints
./reproduce.sh --mode smoke --method drwalk_fno --ckpt-dir /path/to/checkpoints

# 3. Full Page-1 Fig. 1 reproduction (360 s DR.Walk + 3D FNO + blind raw4k audit + render)
./reproduce.sh --mode fig1 --ckpt-dir /path/to/checkpoints

# 4. Full 6-method 360 s benchmark (Sec. 5.3, Fig. 8a-b, Tab. 4)
./reproduce.sh --mode benchmark360 --ckpt-dir /path/to/checkpoints

# 5. Extended 3-method 720 s benchmark (App. D.2, Tab. 4, Fig. 10)
./reproduce.sh --mode benchmark720 --ckpt-dir /path/to/checkpoints

# 6. 16-repeat 9-arm dual-channel split ablation (App. D.1, Tab. 3)
./reproduce.sh --mode ablation --ckpt-dir /path/to/checkpoints

# 7. Prospective Eq. (19) Dirichlet curvature verification (App. D.1)
./reproduce.sh --mode curvature --quick                          # Analytic shell + 2 shapes (E1, N1)
./reproduce.sh --mode curvature --ckpt-dir /path/to/checkpoints  # Full analytic shell + 8 shapes (E1-E4, N1-N4)

# 8. 3D Mode-B p-scaling benchmark (Fig. 8c, p in {126, 486, 1926, 7686})
./reproduce.sh --mode pscaling --quick                           # Fast p=126 parity & timing smoke + Fig. 8c render
./reproduce.sh --mode pscaling --ckpt-dir /path/to/checkpoints   # Full p-scaling sweep + Fig. 8c render

# 9. Train frozen OOD neural priors completely from scratch (zero letters, zero u_ref)
./reproduce.sh --mode train-fno
./reproduce.sh --mode train-resunet

# 10. Re-render Fig. 1, Fig. 8b, and Fig. 8c from existing outputs
./reproduce.sh --mode render --out-dir outputs/bench_360s
```

Common flags for `./reproduce.sh`:
- `--method <key>`: subset of `pure_fno,pure_resunet,no_prior,drwalk_fno,drwalk_resunet,drwalk_fvm` (or `all`)
- `--ckpt-dir <dir>`: directory containing frozen `.pt` checkpoints (defaults to `checkpoints/`)
- `--out-dir <dir>`: custom output directory
- `--python <bin>`: explicit Python executable path
- `--backend metal|cpu`: execution backend (default: `metal`)
- `--quick`: run fast smoke/quick mode for `curvature` or `pscaling`
- `--skip-build`: skip running `make` for native Metal libraries

---

## Locked Paper Reference Metrics (`Tab. 4`, Apple M5 Pro)

Initial spheres: Blind Thermal MSE `1.91e-1`, Volumetric IoU `0.0553`.

| Method | Budget | Blind MSE (FVM-CV) | Raw 4k Audit `z` | Own Mirage Ratio | IoU (`128^3`) | CD (mm) | Watertight G0 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Fast Pure 3D FNO | 360 s | `1.19e-3` | `-0.82` | `26.9x` | `0.7618` | `6.08` | Yes |
| Fast Pure 3D ResUNet | 360 s | `3.42e-4` | `+0.11` | `9.22x` | `0.8331` | `4.44` | Yes |
| Ours w/o prior (No CV) | 360 s | `1.81e-4` | `+1.32` | — | `0.7531` | `6.44` | Yes |
| **DR.Walk + 3D FNO** (`Fig. 1`) | 360 s | `7.41e-6` | `+1.14` | — | `0.8810` | `3.43` | Yes |
| **DR.Walk + OOD 3D ResUNet** | 360 s | `5.76e-6` | `-1.79` | — | `0.8921` | `3.18` | Yes |
| **DR.Walk + Coarse FVM** | 360 s | `3.54e-6` | `+0.13` | — | `0.8972` | `3.12` | Yes |
| Fast Pure 3D FNO | 720 s | `1.57e-3` | — | `19.3x` | `0.7297` | — | Yes |
| Ours w/o prior (No CV) | 720 s | `7.20e-5` | — | — | `0.7980` | — | Yes |
| **DR.Walk + 3D FNO** | 720 s | `6.94e-6` | `-1.01` | — | `0.8857` | `3.34` | Yes |

### Fig. 8c 3D Mode-B $p$-Scaling Reference (`p_scaling/data/pscaling_results.json`)

| Parameter Dim. $p$ | Central FD (s) | Fwd. Sens. $O(p)$ (s) | Vanilla DiffWoS (s) | Vanilla Mode B (s) | **DR.Walk Mode B** (s) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `126` | `12.69` | `0.611` | `0.059` | `0.202` | **`0.489`** |
| `486` | `72.70` | `1.786` | `0.073` | `0.227` | **`0.520`** |
| `1,926` | `445.5` | `7.299` | `0.217` | `0.377` | **`0.609`** |
| `7,686` | `3,080` | `38.39` | `0.275` | `0.558` | **`0.837`** |

*(Exact wall-clock step counts and timings vary slightly with Apple Silicon GPU tier; all runs share identical locked configs in `configs/` and `p_scaling/data/`.)*

---

## Directory Layout

- `configs/` — Locked JSON hyperparameters (`bench_360s.json`, `bench_720s.json`, `channel_ablation.json`, `train_fno.json`, `train_resunet.json`).
- `assets/` — Canonical watertight GT & init meshes (`{I,C,M,L}_{gt,init}.obj`), target sensor observations (`u_ref.npz`), and frozen 50% mid-trajectory state (`mid_state/`) for `Tab. 3`.
- `checkpoints/` — SHA-256 `manifest.json` (covering FNO, ResUNet, and $p$-scaling U-Net checkpoints) and `setup_checkpoints.py` utility.
- `models/` — Decoupled frozen prior definitions: `fno3d.py`, `resunet3d.py`, `fvm_prior.py`, `operators.py`.
- `p_scaling/` — Standalone Fig. 8c 3D Mode-B $p$-scaling benchmark (`metal/`, `models.py`, `diff_sdf.{py,metal}`, `estimator.py`, `mode_a.py`, `run_pscaling.py`, and lightweight locked `data/`).
- `scene.py` — Four-physics `I-C-M-L` domain, observation box grid, and OBJ/SDF mesh utilities.
- `adjoint.py` — Three-stream cached-load adjoint engine, moving-Robin/Neumann stencils, Eq. (19) Dirichlet curvature correction, and bit-exact batched Metal dispatch with surface-quadrature CV.
- `run_sculpt.py` — Unified sculpting CLI for all 6 methods.
- `evaluate.py` — Independent blind `raw4k` walk audit, `128^3` volumetric IoU, Chamfer/Hausdorff, and topology auditor.
- `run_ablation.py` — 16-repeat 9-arm dual-channel split ablation (`Tab. 3`).
- `verify_curvature.py` — Prospective analytic shell & multi-shape Dirichlet curvature verification (`App. D.1`, `Eq. 19`).
- `train_priors.py` — From-scratch OOD convex-4-primitive (FNO) & non-letter-5-primitive (ResUNet) dataset generator and Sobolev trainer.
- `render_figures.py` — Publication figure renderer (`Fig. 1`, `Fig. 8b`, `Fig. 8c`).
- `tests/` — Self-contained `pytest` suite.
