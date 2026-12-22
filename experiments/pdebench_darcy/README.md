# Phase 3: PDEBench 2D Darcy Inverse Recovery & Surrogate-Quality Ablations

Complete, standalone implementation (part of [DR.Walk](https://github.com/shiningsord/DR.Walk) by [Zixiao Wang](https://shiningsord.github.io/)) reproducing:
- **`Sec. 5.2` & `Fig. 7a`**: Unbiased physical $L_2$ error correction across 32 held-out official PDEBench Darcy designs under 4 shift regimes (`ID 10x`, `Spatial Source`, `1000x Contrast`, `Mixed Neumann`) using strictly frozen official PDEBench U-Net (`7.76M` params) and FNO (`465K` params) checkpoints (`0` finetuning steps).
- **`Sec. 5.2` & `Fig. 7b` (`Tab. 2`)**: Equal-Wall-Clock (EWC) speedup & adaptive out-of-fold variance gate preventing catastrophic slowdowns of ungated `Fixed beta=1` (`0.078x` / `12.8x` slowdown on `1000x Contrast`) while maintaining `99.8%–100.0%` heavy-tail Catoni 95% coverage even where split conformal collapses (`0.0%` on `1000x Contrast`).
- **`Sec. 5.2` & `Fig. 7c` (`Prop. 3.2`)**: Biharmonic DCT-II Sobolev lifting length $\ell$-sweep on 16 independent ID calibration designs (`1.08x -> 4.11x` U-Net, `1.10x -> 3.32x` FNO at $\ell^\star = 0.024$).
- **`App. E.1` (`Tab. 7–8`)**: Native Apple Metal 2D variable-coefficient Walk-on-Stars engine vs. HINTS-FCG, Geometric MG-PCG, Optimal-$\omega$ Red-Black SOR, and SuperLU across resolutions $128^2, 256^2, 512^2$ and query budgets $M \in \{1 \dots 4096\}$.

---

## Quick Start & One-Click Commands

Run from this directory (`experiments/pdebench_darcy/`):

```bash
# 1. Zero-download smoke test (compiles Metal engine, verifies Philox, FVM, Sobolev lift, Catoni CI, SOR & renders Fig. 7a-c)
./reproduce.sh --mode smoke

# 2. Stage the 4 locked PDEBench dataset & checkpoint assets via SHA-256 manifest
python3 assets/setup_assets.py --download --verify
# Or link/copy from an existing local PDEBench/HINTS cache:
python3 assets/setup_assets.py --local-source /path/to/local/cache --verify

# 3. Fast 12-design 4-regime official PDEBench benchmark
./reproduce.sh --mode quick --assets-dir assets

# 4. Full 32-design 4-regime official PDEBench benchmark + App. E.1 HINTS audit + Fig. 7a-c
./reproduce.sh --mode full --assets-dir assets

# 5. Zero-torch / zero-HDF5 Fig. 7a-c re-render from locked references/darcy_summary.json
./reproduce.sh --mode render --out-dir outputs/figures
```

---

## Locked Paper Reference Metrics (`Sec. 5.2`, `Fig. 7a–c`, `Tab. 2`, `Tab. 7–8`)

32 held-out official PDEBench test designs (canonical index `#202`, 25 interior probes, harmonic-face `512^2` FVM ground truth):

| Shift Regime | Pure U-Net / FNO Rel. $L_2$ | **DR.Walk (U-Net / FNO) Rel. $L_2$** | **DR.Walk EWC Speedup (U/F)** | Fixed $\beta=1$ EWC (U/F) | **Catoni 95% Cov. (U/F)** | Split Conf. 95% (U/F) | Gate-On (U/F) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **ID 10x** (`PDEBench`) | `8.56%` / `14.36%` | **`0.23%` / `0.24%`** | **`3.07x` / `2.66x`** | `2.91x` / `2.53x` | **`100.0%` / `99.9%`** | `98.0%` / `97.1%` | `100%` / `100%` |
| **Spatial Source** | `66.34%` / `66.77%` | **`0.53%` / `0.53%`** | **`1.24x` / `1.20x`** | `1.09x` / `1.08x` | **`100.0%` / `100.0%`** | `59.2%` / `67.0%` | `59%` / `56%` |
| **1000x Contrast** | `270.5%` / `113.1%` | **`0.43%` / `0.43%`** | **`0.95x` / `0.95x`** (gated) | `0.078x` / `0.439x` | **`99.8%` / `99.8%`** | `0.0%` / `29.0%` | `0%` / `0%` |
| **Mixed Neumann** | `58.61%` / `59.03%` | **`0.32%` / `0.31%`** | **`1.70x` / `1.73x`** | `1.14x` / `1.19x` | **`100.0%` / `100.0%`** | `16.0%` / `20.9%` | `100%` / `100%` |

- **Sobolev $\ell$-sweep (`Fig. 7c`)**: Unsmoothed ($\ell=0$) median VR collapses to `1.08x` (U-Net) / `1.10x` (FNO); optimal $\ell^\star = 0.024$ raises median VR to **`4.11x`** (U-Net) / **`3.32x`** (FNO).

---

## Directory Layout

- `metal/` — Native Apple Metal & C++17 variable-coefficient 2D Darcy WoSt, spline evaluator, Red-Black SOR, and geometric MG kernels (`darcy2d_kernels.metal`, `darcy2d_engine.{h,mm}`, `Makefile` building `libdrwalk_darcy2d.dylib`).
- `backend.py` — ctypes bindings for `libdrwalk_darcy2d.dylib`, `PreparedDarcyWalks`, and heavy-tail variance calibration (`drwalk.cv_stats.pilot_variance_upper`).
- `problems.py` — `DarcyScene`, `DarcyGridScene`, 4 shift regimes, exact multiscale `manufactured_scene`, and official PDEBench split loader.
- `fvm.py` — Independent cell-centered harmonic-face FVM reference, `GeometricMG`, PCG, and `BlockReadout`.
- `sobolev_lift.py` — Trend-preserving DCT-II biharmonic Sobolev filter, harmonic Neumann boundary-layer lifting, `BSpline2D`, and `BSplineGrid2D`.
- `models.py` — Official PDEBench `FNO2d` & `UNet2d` wrappers and Appendix E.1 HINTS `ResidualFNO`.
- `hints.py` — Native two-color `RedBlackSOR`, `NeuralCorrection`, `solve_hints`, `solve_hints_fcg`, and convergence audit.
- `run_darcy.py` — Unified benchmark CLI (`--mode smoke|quick|full`) using `drwalk.cv_stats`.
- `render_figures.py` — Zero-torch, zero-HDF5 publication figure renderer (`fig7a_darcy_debias`, `fig7b_darcy_ewc`, `fig7c_darcy_sobolev`) using `drwalk.viz_style`.
- `assets/` — SHA-256 `manifest.json` for all 4 heavy dataset/checkpoint files and `setup_assets.py` helper.
- `references/` — Compact locked benchmark summary (`darcy_summary.json`) and canonical `#202` design (`canonical_design_202.npz`).
- `tests/` — Self-contained `pytest` verification suite.

## Decoupling Guarantee
This experiment imports only from stdlib, third-party scientific packages, `drwalk.cv_stats`, `drwalk.viz_style`, and its own package, with zero cross-experiment imports.
