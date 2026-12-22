# Phase 2: 2D COMSOL Moving-Boundary Gradient Verification

Complete, standalone implementation (part of [DR.Walk](https://github.com/shiningsord/DR.Walk) by [Zixiao Wang](https://shiningsord.github.io/)) reproducing:
- **`Sec. 5.1` & `Fig. 6a–b`**: Continuous 2D screened-Poisson ($\sigma=4$) moving-Robin shape gradient verification (`Eq. 12`) and interior adjoint gradient accuracy on a non-convex 3-lobed cavity against independent quartic (`P4`) COMSOL Multiphysics 6.2 finite-element references (`61` solves, `13` linearly independent shape perturbation directions).
- **`Sec. 5.1` & `App. C.2`**: Prospective blind 4-lobed non-convex cavity verification (`blind_cavity/`) using the exact same frozen convex-trained 2D FNO prior (`0` retraining steps, single-line C++ radius change).
- **`Tab. 2`**: Equal-Wall-Clock (EWC) variance-reduction audit separating C++ spline evaluation & FNO inference overhead from paired path simulation.

---

## Quick Start & One-Click Commands

Run from this directory (`experiments/comsol_gradcheck_2d/`):

```bash
# 1. Zero-checkpoint smoke test (builds C++17 engines, checks kernels, runs 3-lobe & 4-lobe smoke walks, renders Fig. 6a-b)
./reproduce.sh --mode smoke

# 2. Stage the frozen convex-trained FNO2d checkpoint (254 KB) via manifest
python3 checkpoints/setup_checkpoints.py --download --verify
# Or link/copy from an existing local directory:
python3 checkpoints/setup_checkpoints.py --local-source /path/to/local/checkpoints --verify

# 3. Full 16-seed 3-lobe grid-reuse (k=16) benchmark + verification + Fig. 6a-b render
./reproduce.sh --mode eval --ckpt-dir checkpoints --ewc-timing

# 4. Blind 4-lobe non-convex cavity verification (pass --live to also run all 16 seeds)
./reproduce.sh --mode blind --ckpt-dir checkpoints
./reproduce.sh --mode blind --ckpt-dir checkpoints --live

# 5. Zero-torch Fig. 6a-b re-render from locked references/
./reproduce.sh --mode render --out-dir outputs/figures

# 6. Train the frozen convex FNO2d prior completely from scratch (352/32 convex m<=2 P1 FEM cases + Sobolev gamma sweep)
./reproduce.sh --mode train
```

---

## Locked Paper Reference Metrics (`Sec. 5.1`, `Fig. 6a–b`, `App. C.2`, `Tab. 2`)

All relative $L_2$ errors are measured against COMSOL 6.2 `P4`-FEM ($h_{\max}=0.025$, coarse/fine mesh difference $<10^{-4}$, 13-direction central-FD agreement $<10^{-4}$). Both cavities use the same frozen convex-trained FNO (`58,441` parameters, trained strictly on $m \le 2$ convex geometries with $\sigma \in [1.75, 2.75], h_R \in [0.8, 1.0]$; evaluated OOD at $\sigma = 4, h_R = 1.5$ with Sobolev lift $\gamma = 16.0$).

| Cavity | Method (16 Seeds, Grid-Reuse $k=16$) | Adjoint $\lambda$ RMS Rel. $L_2$ | Shape $\psi(\theta)$ RMS Rel. $L_2$ | $\psi$ MSE VR [95% CI] | $\psi$ 16-Seed Ens. | EWC $\psi$ VR |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **3-Lobed** (`Fig. 6`) | Omitted Tangential (`Eq. 12` ablation) | — | `71.0%` (`25.2%` sign flips) | — | — | — |
| **3-Lobed** (`Fig. 6`) | Pure OOD FNO (`0` walks) | `18.7%` | `44.5%` | — | — | — |
| **3-Lobed** (`Fig. 6`) | Ours w/o prior (Vanilla WoSt) | `14.17%` | `13.19%` | `1.0x` | — | `1.0x` |
| **3-Lobed** (`Fig. 6`) | **DR.Walk (Ours)** | **`1.50%` (`89.6x` VR)** | **`2.10%`** | **`39.3x` `[35.8, 43.2]`** | **`0.65%`** | **`34.9x`** |
| **Blind 4-Lobed** | Omitted Tangential (`Eq. 12` ablation) | — | `61.2%` (`22.6%` sign flips) | — | — | — |
| **Blind 4-Lobed** | Pure OOD FNO (`0` walks) | `19.2%` | `71.0%` | — | — | — |
| **Blind 4-Lobed** | Ours w/o prior (Vanilla WoSt) | `14.25%` | `13.34%` | `1.0x` | — | `1.0x` |
| **Blind 4-Lobed** | **DR.Walk (Ours)** | **`1.57%` (`82.5x` VR)** | **`2.31%`** | **`33.3x` `[30.5, 36.0]`** | **`0.71%`** | **`29.6x`** |

---

## Directory Layout

- `cpp/` — Native C++17 continuous 2D Walkin' Robin engines (`wost2d_robin.cpp`, `wost2d_robin_blind.cpp`, `Makefile` building `libwost2d.dylib` and `libwost2d_blind.dylib`).
- `comsol/` — Independent COMSOL Multiphysics 6.2 `P4`-FEM verification drivers (`ComsolExp1.java`, `ComsolBlind.java`).
- `blind_cavity/` — Blind 4-lobed non-convex cavity verification (`verify_blind.py`).
- `checkpoints/` — SHA-256 `manifest.json` for `prior.pt` and `setup_checkpoints.py` helper.
- `references/` — Lightweight locked COMSOL `P4` ground truth (`gt.npz`, `coarse.npz`, `comsol.json`), held-out Sobolev filter table (`filter.json`), locked 16-seed summary & EWC timing tables, blind 4-lobe references, and `frozen.sha256`.
- `problem.py`, `spline.py`, `data2d.py`, `prior.py`, `walks.py`, `train.py`, `run_comsol.py`, `eval_gridreuse.py`, `verify.py`, `render_figures.py` — Standalone Python package (`render_figures.py` has zero `torch` dependency).
- `tests/` — Self-contained `pytest` verification suite.

## Decoupling Guarantee
This experiment imports only from stdlib, third-party scientific packages, `drwalk.viz_style`, and its own package, with zero cross-experiment imports.
