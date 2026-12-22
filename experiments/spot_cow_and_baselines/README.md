# Phase 5: Multi-Material Spot Cow & DiffWoS / DWoSt Baselines (Planned)

**Paper Reference:** `App. D.3–D.4`, `Fig. 11–12`, `Tab. 5–6`

## Scope
Additional 3D geometry benchmarks and direct head-to-head comparisons against meshless differentiable random-walk baselines:
- **App. D.3 (`Fig. 11`, `Tab. 5`):** Multi-material 3D Spot Cow inverse reconstruction
- **App. D.4 (`Fig. 12`, `Tab. 6`):** Head-to-head variance-reduction and convergence comparison against DiffWoS and DWoSt

## Planned Contents
- `reproduce.sh` — 1-click launcher for Spot Cow sculpting and baseline benchmark tables
- `spot_cow_scene.py` — Multi-material Spot Cow setup and blind evaluator
- `baselines_compare.py` — Matched-budget DiffWoS / DWoSt comparison harness
- `tests/` — Self-contained verification tests (imports only from `drwalk/` and this directory)

## Decoupling Guarantee
This experiment will remain 100% self-contained and will never import from any sibling directory under `experiments/`.
