# Phase 3: PDEBench 2D Darcy Inverse Recovery & Ablations (Planned)

**Paper Reference:** `Sec. 5.2`, `Fig. 7a–c`, `App. E.1`, `Tab. 7–8`

## Scope
Large-scale 2D variable-coefficient Darcy flow inverse design and surrogate-quality ablation benchmark on PDEBench, demonstrating:
- Cross-fitted control-variate immunity to corrupt / adversarial / OOD FNO priors (`Fig. 7a–c`)
- Full prior-quality spectrum and Sobolev lifting ablation (`Tab. 7–8`)
- Escape from pure-surrogate optimization mirage under OOD permeability contrasts

## Planned Contents
- `reproduce.sh` — 1-click launcher for PDEBench Darcy optimization, ablations, and `Fig. 7` rendering
- `darcy_solver.py` — Variable-coefficient 2D Walk-on-Spheres/Stars + FNO prior wrapper
- `configs/` — Locked PDEBench evaluation & ablation configs
- `tests/` — Self-contained verification tests (imports only from `drwalk/` and this directory)

## Decoupling Guarantee
This experiment will remain 100% self-contained and will never import from any sibling directory under `experiments/`.
