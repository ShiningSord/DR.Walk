#!/usr/bin/env bash
# Unified 1-click launcher for Phase 3: PDEBench 2D Darcy Inverse Recovery & Surrogate Ablations
#
# Modes:
#   smoke   Compile native Metal library, run fast Darcy Metal/CPU + Sobolev + Catoni + SOR smoke test, and render Fig. 7a-c
#   quick   Run 12-design official PDEBench Darcy benchmark across all 4 regimes + B2 frontier on Apple Metal MPS (requires assets/) + render Fig. 7a-c
#   full    Run full 32-design official PDEBench Darcy benchmark + B2 frontier + App. E.1 HINTS audit on Apple Metal MPS (requires assets/) + render Fig. 7a-c
#   render  Zero-torch/zero-HDF5 publication rendering of Fig. 7a-c from references/darcy_summary.json (or --json)
#
# Note: --backend auto|metal|cpu applies to `--mode smoke`. `--mode quick|full` require Apple Metal MPS (`--backend metal` or `auto`).

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

MODE="smoke"
ASSETS_DIR="${SCRIPT_DIR}/assets"
OUT_DIR=""
JSON_PATH=""
PYTHON_BIN="${PYTHON_BIN:-python3}"
BACKEND="auto"
SKIP_BUILD=0
RESUME=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --mode)
      MODE="$2"
      shift 2
      ;;
    --assets-dir)
      ASSETS_DIR="$2"
      shift 2
      ;;
    --out-dir)
      OUT_DIR="$2"
      shift 2
      ;;
    --json)
      JSON_PATH="$2"
      shift 2
      ;;
    --python)
      PYTHON_BIN="$2"
      shift 2
      ;;
    --backend)
      BACKEND="$2"
      shift 2
      ;;
    --skip-build)
      SKIP_BUILD=1
      shift
      ;;
    --resume)
      RESUME=1
      shift
      ;;
    -h|--help)
      sed -n '2,12p' "$0"
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      exit 2
      ;;
  esac
done

export PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/drwalk_mpl_cache}"
export PYTORCH_ENABLE_MPS_FALLBACK="${PYTORCH_ENABLE_MPS_FALLBACK:-0}"
mkdir -p "${MPLCONFIGDIR}"

if [[ "${SKIP_BUILD}" -eq 0 && "${MODE}" != "render" ]]; then
  echo "[Build] Compiling native Metal 2D Darcy engine in experiments/pdebench_darcy/metal/ ..."
  make -C "${SCRIPT_DIR}/metal" all
fi

case "${MODE}" in
  smoke)
    OUT_DIR="${OUT_DIR:-${SCRIPT_DIR}/outputs/smoke}"
    echo "[Smoke] Running PDEBench 2D Darcy smoke verification (backend=${BACKEND}) ..."
    "${PYTHON_BIN}" -B -m experiments.pdebench_darcy.run_darcy \
      --mode smoke \
      --assets-dir "${ASSETS_DIR}" \
      --out-dir "${OUT_DIR}" \
      --backend "${BACKEND}"
    echo "[Smoke] Rendering Fig. 7a-c ..."
    "${PYTHON_BIN}" -B -m experiments.pdebench_darcy.render_figures \
      --out-dir "${OUT_DIR}/figures"
    ;;

  quick)
    OUT_DIR="${OUT_DIR:-${SCRIPT_DIR}/outputs/quick}"
    echo "[Quick] Running 12-design 4-regime PDEBench Darcy benchmark (backend=${BACKEND}) ..."
    QUICK_CMD=(
      "${PYTHON_BIN}" -B -m experiments.pdebench_darcy.run_darcy
      --mode quick
      --assets-dir "${ASSETS_DIR}"
      --out-dir "${OUT_DIR}"
      --backend "${BACKEND}"
    )
    if [[ "${RESUME}" -eq 1 ]]; then
      QUICK_CMD+=(--resume)
    fi
    "${QUICK_CMD[@]}"
    "${PYTHON_BIN}" -B -m experiments.pdebench_darcy.render_figures \
      --json "${OUT_DIR}/darcy_quick_results.json" \
      --out-dir "${OUT_DIR}/figures"
    ;;

  full)
    OUT_DIR="${OUT_DIR:-${SCRIPT_DIR}/outputs/full}"
    echo "[Full] Running full 32-design 4-regime PDEBench Darcy benchmark & App. E.1 HINTS audit (backend=${BACKEND}) ..."
    FULL_CMD=(
      "${PYTHON_BIN}" -B -m experiments.pdebench_darcy.run_darcy
      --mode full
      --assets-dir "${ASSETS_DIR}"
      --out-dir "${OUT_DIR}"
      --backend "${BACKEND}"
    )
    if [[ "${RESUME}" -eq 1 ]]; then
      FULL_CMD+=(--resume)
    fi
    "${FULL_CMD[@]}"
    "${PYTHON_BIN}" -B -m experiments.pdebench_darcy.render_figures \
      --json "${OUT_DIR}/darcy_full_results.json" \
      --out-dir "${OUT_DIR}/figures"
    ;;

  render)
    OUT_DIR="${OUT_DIR:-${SCRIPT_DIR}/outputs/figures}"
    RENDER_ARGS=(--out-dir "${OUT_DIR}")
    if [[ -n "${JSON_PATH}" ]]; then
      RENDER_ARGS+=(--json "${JSON_PATH}")
    fi
    echo "[Render] Generating Fig. 7a-c (zero torch/HDF5 dependency) ..."
    "${PYTHON_BIN}" -B -m experiments.pdebench_darcy.render_figures "${RENDER_ARGS[@]}"
    ;;

  *)
    echo "Unsupported --mode '${MODE}'. Expected: smoke|quick|full|render" >&2
    exit 2
    ;;
esac
