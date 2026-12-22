# Suite 6: Real-Laboratory KTC 2023 Saline-Tank EIT Reconstruction

Standalone implementation (part of [DR.Walk](https://github.com/shiningsord/DR.Walk) by [Zixiao Wang](https://shiningsord.github.io/)) reproducing **Sec. 5.4 (final paragraph)**, **App. E.3**, **Fig. 14**, and **Tab. 10**:
- **Real physical data**: Kuopio Tomography Challenge 2023 (KTC 2023, Zenodo `10986692`) 32-electrode circular saline tank ($R = 11.5\,\mathrm{cm}$, $k_0 = 0.793\,\mathrm{S/m}$, contact impedance $z = 10^{-6}\,\Omega\!\cdot\!\mathrm{m}^2$).
- **Perturbation-split 2D CEM Walk-on-Stars Metal engine** (`metal/`): exact Fourier-Galerkin homogeneous lead fields $\psi_{0,m}$ + Apple Metal piecewise-constant interface/corner/stiff-Robin WoSt walks for $v_m = \psi_m - \psi_{0,m}$ and cyclic 3-stream adjoint gradients.
- **Zero-leakage frozen OOD neural prior** (`models.py`): purely convolutional 16×16 2D U-Net (`647,792` params) trained strictly on 512 synthetic 1–2 single-contrast circle phantoms (`ID R^2 = 0.9991`, `OOD 38–40%` error, zero real KTC scans).
- **Equal-wall-clock comparison** (`run_ktc_eit.py`): Pure Neural GD, Vanilla DiffWoS, Fixed $\beta=1$, and **DR.Walk (Ours)** evaluated with the official KTC 2023 `Mesh_dense` P2 FEM solver (`KTCFwd`) and official two-class `KTCScoring` SSIM.

---

## Quick Start

Run from `experiments/ktc2023_eit/`:

```bash
# 1. Stage official KTC 2023 Zenodo 10986692 archives & frozen surrogate checkpoint
python3 -m experiments.ktc2023_eit.assets.setup_assets --download --verify
# Or link from an existing local cache:
python3 -m experiments.ktc2023_eit.assets.setup_assets --local-source /path/to/ktc2023_cache --verify

# 2. Fast end-to-end smoke test (auto-falls back to synthetic 32-el phantom if Zenodo data not staged)
./reproduce.sh --mode smoke
./reproduce.sh --mode smoke --synthetic-fallback

# 3. Render Fig. 14 directly from compact locked summary data (zero GPU/download required)
./reproduce.sh --mode render

# 4. Full Tab. 10 & Fig. 14 reproduction on Apple Metal GPU
./reproduce.sh --mode full
```

Common flags for `./reproduce.sh`:
- `--mode smoke|full|render`
- `--data-dir <dir>` — directory holding staged KTC 2023 Zenodo archives & `eit_surrogate_g16.pt` (default: `outputs/assets`, or `DRWALK_KTC2023_DIR`)
- `--local-source <dir>` — link/verify archives & checkpoint from a local folder before running
- `--out-dir <dir>` — output directory (default: `outputs/<mode>`)
- `--synthetic-fallback` — run self-contained synthetic 32-electrode CEM smoke test with zero downloads
- `--python <bin>` — explicit Python executable
- `--skip-build` — skip `make -C metal all`

---

## Locked Paper Reference Metrics (`Tab. 10`, `Fig. 14`, Apple M5 Pro)

| Real-Lab Case | Active / Occl. | Method | Official FEM Active Rel. Err. $\downarrow$ | Occluded-Arc Rel. Err. $\downarrow$ | KTC SSIM $\uparrow$ | Inclusion Dice $\uparrow$ |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: |
| `train_data1` (3-seed mean) | 2,356 / 0 | Pure Neural GD | `0.2100` | — | `0.7289` | `0.8003` |
| `train_data1` (3-seed mean) | 2,356 / 0 | Vanilla DiffWoS | `0.2633` | — | `0.7164` | `0.7994` |
| `train_data1` (3-seed mean) | 2,356 / 0 | Fixed $\beta=1$ | `0.2549` | — | `0.7862` | `0.8307` |
| `train_data1` (3-seed mean) | 2,356 / 0 | **DR.Walk (Ours)** | **`0.2212`** | — | **`0.7815`** | **`0.8287`** |
| `L4_d1` (Triangle + pentagon) | 1,200 / 6 | Pure Neural GD | `0.2965` | `0.2733` | `0.7428` | `0.7834` |
| `L4_d1` (Triangle + pentagon) | 1,200 / 6 | **DR.Walk (Ours)** | **`0.2517`** | `0.3145` | **`0.7544`** | **`0.7979`** |
| `L6_d3` (Finland + split disc) | 630 / 10 | Pure Neural GD | `0.2421` | `0.6507` | `0.3338` | `0.6168` |
| `L6_d3` (Finland + split disc) | 630 / 10 | **DR.Walk (Ours)** | **`0.1971`** | **`0.3467`** | **`0.3740`** | **`0.6951`** |
| `L7_d2` (4 dense inclusions) | 513 / 12 | Pure Neural GD | `0.4186` | `0.6057` | `0.2133` | `0.5211` |
| `L7_d2` (4 dense inclusions) | 513 / 12 | **DR.Walk (Ours)** | **`0.3424`** | `0.6454` | `0.2055` | `0.5058` |

- **Saline drift (`train_data4`)**: all methods recover $\hat{\alpha} \approx 1.075$ (`+7.5%` physical drift vs. `+8.3%` diagnosis).
- **Corrupted-prior stress test (`-2x` inverted prior)**: Fixed $\beta=1$ inflates gradient variance by `11,239x`; **DR.Walk** closes its cost gate (`gate_open_rate = 0.0`, `mean_beta = 0.0`), recovering exact `1.00x` vanilla parity (`0.0` paired gradient discrepancy).

---

## Directory Layout

- `metal/` — Native Apple Metal 2D CEM WoSt engine (`eit2d_engine.{h,mm}`, `eit2d_kernels.metal`, `Makefile` $\to$ `libdrwalk_eit2d.dylib`).
- `assets/` — SHA-256 `manifest.json` and `setup_assets.py` for the official KTC 2023 Zenodo `10986692` archives and frozen `eit_surrogate_g16.pt` checkpoint.
- `data/ktc2023_summary.json` — Compact (`~117 KB`) locked summary & gallery reconstruction maps for Fig. 14 and Tab. 10.
- `ktc_data.py` — Official KTC 2023 Zenodo SHA-256 verifier, `DiskCEM` Fourier-Galerkin background solver, `KTCFEM` wrapper, and FFT `scoring_function`.
- `backend.py` — `MetalEngine` ctypes bridge, `MetalCEM` forward/3-stream adjoint estimator, and `drwalk.cv_stats`-backed cost-gated pilot fitter.
- `models.py` — Purely convolutional `EITOperator`, differentiable `SurrogateCEM`, and offline cut-cell `SyntheticCEM` label generator.
- `run_ktc_eit.py` — Equal-wall-clock benchmark CLI (`--mode smoke|full`, plus `--synthetic-fallback`).
- `render_figures.py` — Vector PDF/PNG generator for `Fig. 14` (`fig14_ktc_recon_gallery.{pdf,png}`).
- `tests/` — Self-contained `pytest` verification suite.

## Decoupling Guarantee

This suite imports strictly from the Python standard library, third-party scientific packages, shared `drwalk` primitives (`drwalk.cv_stats`, `drwalk.viz_style`), and its own package (`experiments.ktc2023_eit`). Zero cross-experiment imports.
