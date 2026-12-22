# Phase 6: Real-Laboratory KTC 2023 Saline-Tank EIT Reconstruction (Planned)

**Paper Reference:** `App. E.3`, `Fig. 14`, `Tab. 10`

## Scope
Real experimental validation on the **Kuopio Tomography Challenge (KTC 2023)** saline-tank Electrical Impedance Tomography (EIT) dataset, recovering real physical inclusions from laboratory boundary electrode voltage measurements using **DR.Walk** with frozen OOD priors.

## Planned Contents
- `reproduce.sh` — 1-click launcher for KTC 2023 evaluation across difficulty levels (`Fig. 14`, `Tab. 10`)
- `eit_forward_adjoint.py` — Complete electrode model (CEM) / Robin boundary walk-on-stars EIT estimator
- `configs/` — Locked KTC 2023 electrode geometry and evaluation settings
- `tests/` — Self-contained verification tests (imports only from `drwalk/` and this directory)

## Decoupling Guarantee
This experiment will remain 100% self-contained and will never import from any sibling directory under `experiments/`.
