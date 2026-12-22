# Suite 4: 3D NVIDIA V100 Copper Heatsink Inverse Thermal Design

**Paper Reference:** `Sec. 5.4`, `Fig. 9a–b`, `App. E.2`, `Fig. 13`, `Tab. 9`

## Overview
Engineering-scale 3D Moving-Robin thermal inverse design of high-aspect-ratio copper fin and pin-fin heatsinks mounted on an authentic **NVIDIA V100 CoWoS 2.5D chiplet package** (`44 × 38 mm` active interposer inside a `60 × 60 × 15 mm` copper spreader, `249 W` total heat load across 11 GPU macros + 4 dual-tier HBM2 stacks, `k_Cu = 400 W/(m·K)`, `h_top = 2000 W/(m²·K)`, `T_amb = 45 °C`).

This entire suite uses a fast (`< 5 ms`) **analytic homogenized thermal-slab prior** for DR.Walk control variates — **zero neural network checkpoints are required**, making the suite 100% self-contained.

## Published Results (`Tab. 9`, COMSOL 6.2 P2-FEM Blind Verification)

| Design | Copper Volume | Peak Junction `T_max` | Delta vs. Matched | Active LSE (`tau = 2 K`) | Metal-2048 Parity (`|Delta T_max|`) |
|---|---:|---:|---:|---:|---:|
| Classical 15-fin (`FPFHS-15y`) | `21.60 cm³` | `63.15 °C` | — | `59.38 °C` | — |
| **DR.Walk 15-fin (final step 52)** | **`20.40 cm³` (`-5.5%`)** | **`59.29 °C`** | **`-3.86 K`** | **`56.50 °C`** | **`0.10 K`** |
| Classical 15×15-pin (`PFHS-15×15`) | `21.60 cm³` | `63.88 °C` | — | `59.95 °C` | — |
| **DR.Walk 15×15-pin (final step 40)** | **`21.05 cm³` (`-2.5%`)** | **`60.25 °C`** | **`-3.63 K`** | **`56.87 °C`** | **`0.08 K`** |

## Directory Structure
- `metal/` — Native Apple Metal 3D Moving-Robin WoSt + control-variate engine (`heatsink_kernels.metal`, `heatsink_engine.{h,mm}`, `Makefile` -> `libheatsink3d_metal.dylib`, `backend.py`)
- `v100_floorplan.py` — Exact 15-macro 249 W V100 floorplan and area-exact heat-flux rasterizer
- `fem_oracle.py` — Body-fitted 3D Q1 hexahedral FEM reference oracle
- `parametric_fins.py`, `parametric_pins.py` — Watertight 15-fin & 15×15-pin CAD parameterizations, analytic homogenized thermal-slab priors, and exact weak-form Moving-Robin vertex shape derivatives
- `heatsink_adjoint.py`, `common.py` — 3-stream-isolated Mode B Moving-Robin adjoint, 2-half cross-fit CV estimator, and 4-way bilateral symmetry operators
- `optimize_fins.py`, `optimize_pins.py` — Two-stage KKT-constrained DR.Walk optimizers reproducing `Fig. 9b` & `Fig. 13`
- `eval_parity.py` — Full-domain 168-sensor 2048-walk unbiased cross-fit Metal WoSt vs. COMSOL 6.2 parity audit
- `verify_comsol.py`, `comsol_verify/` — Exact native COMSOL 6.2 P2-FEM BREP CAD Java verifiers (`VerifyDRWalkFins.java`, `VerifyDRWalkPins.java`) and log parsers
- `render_copper_tiles.py`, `render_figures.py` — Mitsuba 3 brushed-copper tile renderer and publication figure builder (`fig9a_v100_chip`, `fig9b_fins_pair`, `fig13_pins_pair`)
- `data/` — Locked COMSOL 6.2 P2-FEM grids, final-step design parameters, Metal-2048 parity audit, and brushed-copper render tiles
- `tests/test_v100_heatsink_3d.py` — Self-contained verification and decoupling test suite

## Quick Start

```bash
# 1. Fast end-to-end smoke test (builds Metal engine, runs 1-step fin & pin opt, parity check, and figure render)
bash experiments/v100_heatsink_3d/reproduce.sh --mode smoke

# 2. Render publication figures (Fig. 9a, Fig. 9b, Fig. 13)
bash experiments/v100_heatsink_3d/reproduce.sh --mode render

# 3. Full 2048-walk Metal vs. COMSOL parity audit
bash experiments/v100_heatsink_3d/reproduce.sh --mode parity

# 4. Full 15-fin (52 steps) or 15x15-pin (40 steps) optimization from uniform classical starts
bash experiments/v100_heatsink_3d/reproduce.sh --mode fins
bash experiments/v100_heatsink_3d/reproduce.sh --mode pins
```

## Decoupling Guarantee
This suite is 100% self-contained: it imports only from the Python standard library, third-party scientific packages, `drwalk`, and `experiments.v100_heatsink_3d`.
