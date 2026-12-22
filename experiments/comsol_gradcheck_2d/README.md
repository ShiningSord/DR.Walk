# Phase 2: 2D COMSOL Moving-Boundary Gradient Verification (Planned)

**Paper Reference:** `Sec. 5.1`, `Fig. 6a–b`, `App. C.2`

## Scope
Standalone 2D numerical gradient verification comparing **DR.Walk** moving-boundary shape derivatives (`Eq. 12` moving-Robin, `Tab. 1` Neumann/Dirichlet/Volumetric-Source, and `Eq. 19` Dirichlet curvature correction) against high-resolution COMSOL Multiphysics finite-element finite-difference references across smooth and high-curvature deformations.

## Planned Contents
- `reproduce.sh` — 1-click runner for the 2D gradient-check sweep and `Fig. 6a–b` generation
- `gradcheck_2d.py` — 2D Walk-on-Stars / Walkin' Robin shape-sensitivity verifier
- `references/` — Lightweight COMSOL finite-element reference CSV/JSON tables
- `tests/` — Self-contained unit & zero-bias checks (imports only from `drwalk/` and this directory)

## Decoupling Guarantee
This experiment will remain 100% self-contained and will never import from any sibling directory under `experiments/`.
