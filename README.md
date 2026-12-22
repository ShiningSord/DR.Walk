# DR.Walk: Differentiable Residual Walks Beyond Surrogate Bias

Official open-source implementation of **DR.Walk** (*Differentiable Residual Walks Beyond Surrogate Bias*) by [Zixiao Wang](https://shiningsord.github.io/) (Microelectronics Thrust, HKUST(GZ)).

**Repository:** <https://github.com/shiningsord/DR.Walk>

<p align="center">
  <img src="experiments/icml_sculpt_3d/assets/teaser_preview.png" alt="DR.Walk 3D Four-Physics Inverse Sculpting Teaser (Fig. 1)" width="96%"/>
</p>

**Phase 1 (Available Now):** Complete, standalone, one-click reproducible **3D Four-Physics Inverse Sculpting & Mode-B $p$-Scaling** suite (**Fig. 1**, **Sec. 5.3**, **Fig. 8a–c**, **Tab. 2–4**, **App. D.1–D.2**, **Fig. 10**, and **App. C.1–C.3**), featuring our native Apple Metal Walk-on-Stars / Walkin' Robin engines, biharmonic DCT-II Sobolev lifting, LargeSteps + VectorAdam + Botsch–Kobbelt watertight mesh pipeline, GPU Metal LBVH Fast-SDF autograd, prospective Eq. (19) Dirichlet curvature verification, 3D Mode-B $p$-scaling ($p \in \{126, 486, 1926, 7686\}$), and frozen 3D FNO / 3D ResUNet / Coarse FVM priors.

---

## Key Idea

Direct gradient optimization through an out-of-distribution (OOD) neural PDE surrogate chases surrogate bias (*optimization mirage*): surrogate loss collapses while true PDE error stalls or degrades. **DR.Walk** instead lifts any frozen surrogate (a standard 3D FNO trained strictly on convex primitives, a 3D ResUNet, or a coarse FVM solver) into a smooth cubic B-spline control variate inside an unbiased, meshless, three-stream differentiable Walk-on-Stars / Walkin' Robin estimator. Because the walk estimator cancels surrogate bias pathwise via cross-fitted control variates, optimization converges faithfully to the true PDE solution across all four boundary/source physics simultaneously (**Volumetric Source** `I`, **Robin** `C`, **Dirichlet** `M`, **Pure Neumann** `L`), while maintaining $O(1)$ adjoint prior cost with respect to mesh parameter dimension $p$.

---

## Requirements & Installation

- **Platform:** Native C++/Objective-C++ Metal builds target Apple Silicon macOS (M1–M5) with Xcode Command Line Tools (`clang++`, linking Apple's `Metal` & `Foundation` frameworks with runtime Metal 3.1 MSL shader compilation). CPU walk fallback (`--backend cpu`) is supported on macOS builds for unit testing and inspection; MPS-only custom shaders (GPU Fast-SDF and Mode-A dense-spline profiling) require Apple Silicon MPS with PyTorch `torch.mps.compile_shader`.
- **Python:** 3.11+ (tested on Python 3.11 with PyTorch >= 2.8 MPS, NumPy, SciPy >= 1.12, scikit-image, Matplotlib, and optional Mitsuba 3 / Trimesh).

```bash
git clone https://github.com/shiningsord/DR.Walk.git
cd DR.Walk
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
```

Build the native Apple Metal engines and Botsch–Kobbelt remeshing library from source (also triggered automatically on first run):

```bash
make -C drwalk/metal all
make -C experiments/icml_sculpt_3d/p_scaling/metal all
```

Run the self-contained verification test suite:

```bash
pytest experiments/icml_sculpt_3d/tests/
```

---

## One-Click Reproduction (Phase 1: `Fig. 1`, `Sec. 5.3`, `Fig. 8a–c`, `Tab. 2–4`, `App. D.1–D.2`, `Fig. 10`)

### 1. Instant Zero-Checkpoint Smoke Tests (~10 s on Apple Silicon)

Verifies native Metal compilation, three-stream walk gradients, watertight LargeSteps/remeshing updates, prospective curvature correction, and 3D Mode-B $p$-scaling **without downloading any neural checkpoints**:

```bash
./reproduce_fig1.sh --mode smoke
./reproduce_fig1.sh --mode curvature --quick
./reproduce_fig1.sh --mode pscaling --quick
```

### 2. Frozen Neural Prior Checkpoints (3D FNO, 3D ResUNet, and Fig. 8c $p$-Scaling Operators)

Large `.pt` weights are tracked by exact SHA-256 in [`experiments/icml_sculpt_3d/checkpoints/manifest.json`](experiments/icml_sculpt_3d/checkpoints/manifest.json) rather than committed into git:

```bash
# Inspect checkpoint specs and availability
python3 -m experiments.icml_sculpt_3d.checkpoints.setup_checkpoints --list

# Option A: Link/verify local checkpoints (repeatable --local-source)
python3 -m experiments.icml_sculpt_3d.checkpoints.setup_checkpoints \
  --local-source /path/to/checkpoints --verify

# Option B: Download published release weights (SHA-256 verified)
python3 -m experiments.icml_sculpt_3d.checkpoints.setup_checkpoints --download --verify

# Option C: Train frozen OOD priors completely from scratch (zero letters, zero u_ref)
./reproduce_fig1.sh --mode train-fno
./reproduce_fig1.sh --mode train-resunet
```

### 3. Reproduce Page-1 `Fig. 1`, `Sec. 5.3` (`360 s`), `Fig. 8a–c`, `Tab. 3–4`, and `App. D.1–D.2` (`720 s`)

```bash
# Page-1 Fig. 1 (360 s DR.Walk + 3D FNO + blind raw4k audit + Fig. 1 figure render)
./reproduce_fig1.sh

# Full 6-method 360 s benchmark (Sec. 5.3, Fig. 8a-b, Tab. 4)
./reproduce_fig1.sh --mode benchmark360

# Extended 3-method 720 s benchmark (App. D.2, Tab. 4, Fig. 10)
./reproduce_fig1.sh --mode benchmark720

# 16-repeat 9-arm dual-channel split ablation (App. D.1, Tab. 3)
./reproduce_fig1.sh --mode ablation

# Prospective Eq. (19) Dirichlet curvature verification (App. D.1: analytic shell + 8 shapes)
./reproduce_fig1.sh --mode curvature

# 3D Mode-B p-scaling benchmark (Fig. 8c, p in {126, 486, 1926, 7686})
./reproduce_fig1.sh --mode pscaling
```

See [`experiments/icml_sculpt_3d/README.md`](experiments/icml_sculpt_3d/README.md) for detailed mode flags, expected metrics (`Tab. 3` & `Tab. 4`), and customization options.

---

## Repository Architecture

Every benchmark under `experiments/` is **strictly decoupled**: it imports only from the thin shared `drwalk/` core library and its own directory (verified automatically by an AST test in `tests/`).

```text
.
├── drwalk/                             # Thin reusable core library
│   ├── metal/                          # Native Apple Metal 3D WoSt/Walkin' Robin engine & remesher
│   ├── cv_stats.py                     # K-fold cross-fitting, sample-split CV, Catoni/Bernstein CIs, U-stats
│   ├── sobolev_lift.py                 # Biharmonic DCT-II Sobolev filter & cubic B-spline lifting
│   ├── mesh_opt.py                     # LargeSteps, VectorAdam, Botsch-Kobbelt remesh & guards
│   ├── fast_sdf.py                     # GPU Metal LBVH Fast-SDF autograd & exact fallback
│   └── viz_style.py                    # Shared publication matplotlib style & palette
├── experiments/
│   ├── icml_sculpt_3d/                 # Phase 1: 3D Four-Physics Sculpting, Curvature & p-Scaling (COMPLETE)
│   │   ├── p_scaling/                  # Fig. 8c 3D Mode-B p-scaling engine, models & reference data
│   │   └── verify_curvature.py         # App. D.1 analytical shell & 8-shape Dirichlet curvature audit
│   ├── comsol_gradcheck_2d/            # Phase 2: 2D COMSOL gradient verification (staged)
│   ├── pdebench_darcy/                 # Phase 3: PDEBench 2D Darcy ablations (staged)
│   ├── v100_heatsink_3d/               # Phase 4: 3D V100 copper heatsink (staged)
│   ├── spot_cow_and_baselines/         # Phase 5: Spot Cow & DiffWoS/DWoSt baselines (staged)
│   └── ktc2023_eit/                    # Phase 6: Real-lab KTC 2023 saline-tank EIT (staged)
├── reproduce_fig1.sh                   # Top-level 1-click Phase 1 launcher
├── pyproject.toml
└── requirements.txt
```

---

## Staged Open-Source Release Roadmap

| Phase | Directory | Paper Section / Figures / Tables | Status |
| :---: | :--- | :--- | :---: |
| **1** | [`experiments/icml_sculpt_3d/`](experiments/icml_sculpt_3d/README.md) | **Fig. 1**, **Sec. 5.3**, **Fig. 8a–c**, **Tab. 2–4**, **App. C.1–C.3**, **App. D.1–D.2**, **Fig. 10** | **Released & Verified** |
| **2** | [`experiments/comsol_gradcheck_2d/`](experiments/comsol_gradcheck_2d/README.md) | **Sec. 5.1**, **Fig. 6a–b**, **App. C.2** (2D COMSOL moving-Robin & Dirichlet gradient verification) | Planned |
| **3** | [`experiments/pdebench_darcy/`](experiments/pdebench_darcy/README.md) | **Sec. 5.2**, **Fig. 7a–c**, **App. E.1**, **Tab. 7–8** (PDEBench 2D Darcy ablations & prior spectrum) | Planned |
| **4** | [`experiments/v100_heatsink_3d/`](experiments/v100_heatsink_3d/README.md) | **Sec. 5.4**, **Fig. 9a–b**, **App. E.2**, **Fig. 13**, **Tab. 9** (3D V100 copper heatsink inverse design) | Planned |
| **5** | [`experiments/spot_cow_and_baselines/`](experiments/spot_cow_and_baselines/README.md) | **App. D.3–D.4**, **Fig. 11–12**, **Tab. 5–6** (Multi-material Spot Cow & DiffWoS / DWoSt comparisons) | Planned |
| **6** | [`experiments/ktc2023_eit/`](experiments/ktc2023_eit/README.md) | **App. E.3**, **Fig. 14**, **Tab. 10** (Real-laboratory KTC 2023 saline-tank EIT) | Planned |

---

## Citation

```bibtex
@misc{wang2026drwalk,
  author       = {Zixiao Wang},
  title        = {{DR.Walk}: Differentiable Residual Walks Beyond Surrogate Bias},
  year         = {2026},
  howpublished = {\url{https://github.com/shiningsord/DR.Walk}},
  note         = {Microelectronics Thrust, HKUST(GZ)}
}
```

## License

Released under the [MIT License](LICENSE) — Copyright (c) 2026 Zixiao Wang.
