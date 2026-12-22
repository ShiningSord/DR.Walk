# Phase 4: 3D V100 Copper Heatsink Inverse Thermal Design (Planned)

**Paper Reference:** `Sec. 5.4`, `Fig. 9a–b`, `App. E.2`, `Fig. 13`, `Tab. 9`

## Scope
Engineering-scale 3D conjugate thermal inverse design of a multi-fin V100 copper heatsink under convective Robin cooling and non-uniform die heat flux, validating **DR.Walk** on high-aspect-ratio thin fins with realistic material conductivity and Biot numbers.

## Planned Contents
- `reproduce.sh` — 1-click launcher for heatsink optimization, blind thermal audit, and `Fig. 9` / `Fig. 13` rendering
- `heatsink_scene.py` — Parametric & mesh-based 3D V100 heatsink geometry, boundary conditions, and objective
- `configs/` — Locked physical constants, thermal budgets, and schedule configs (`Tab. 9`)
- `tests/` — Self-contained verification tests (imports only from `drwalk/` and this directory)

## Decoupling Guarantee
This experiment will remain 100% self-contained and will never import from any sibling directory under `experiments/`.
