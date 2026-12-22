#!/usr/bin/env bash
# Top-level 1-click launcher for DR.Walk Phase 1 (Fig. 1, Sec. 5.3, Fig. 8a-c, Tab. 2-4, App. D.1-D.2, Fig. 10)
#
# Examples:
#   ./reproduce_fig1.sh --mode smoke                    # Zero-checkpoint 3-step smoke test (Coarse FVM)
#   ./reproduce_fig1.sh                                 # Full 360 s Fig. 1 reproduction (DR.Walk + 3D FNO)
#   ./reproduce_fig1.sh --mode benchmark360             # All 6 methods at 360 s (Sec. 5.3, Fig. 8a-b, Tab. 4)
#   ./reproduce_fig1.sh --mode benchmark720             # Extended 3 methods at 720 s (App. D.2, Tab. 4, Fig. 10)
#   ./reproduce_fig1.sh --mode ablation                 # 16-repeat dual-channel split ablation (App. D.1, Tab. 3)
#   ./reproduce_fig1.sh --mode curvature                # App. D.1 Dirichlet curvature verification (add --quick for fast check)
#   ./reproduce_fig1.sh --mode pscaling                 # Fig. 8c 3D Mode-B p-scaling benchmark (add --quick for p=126 smoke)

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec "${REPO_ROOT}/experiments/icml_sculpt_3d/reproduce.sh" "$@"
