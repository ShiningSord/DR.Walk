#!/usr/bin/env bash
# Unified 1-click launcher for Phase 2: 2D COMSOL Moving-Boundary Gradient Verification
#
# Modes:
#   smoke   Build C++17 engines, verify kernels, run 1-seed 3-lobe & blind 4-lobe smoke eval, and render Fig. 6a-b
#   eval    Run full 16-seed 3-lobe grid-reuse benchmark + verification + Fig. 6a-b rendering (requires prior.pt)
#   blind   Run blind 4-lobe cavity verification (and optional 16-seed live evaluation with --live)
#   render  Zero-torch publication rendering of Fig. 6a-b from references/ (or --runs-dir)
#   train   Generate strictly convex P1 FEM dataset, train FNO2d from scratch, and select Sobolev gamma

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

MODE="smoke"
CKPT_DIR="${SCRIPT_DIR}/checkpoints"
OUT_DIR=""
RUNS_DIR=""
PYTHON_BIN="${PYTHON_BIN:-python3}"
THREADS=18
SKIP_BUILD=0
LIVE_BLIND=0
EWC_TIMING=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --mode)
      MODE="$2"
      shift 2
      ;;
    --ckpt-dir)
      CKPT_DIR="$2"
      shift 2
      ;;
    --out-dir)
      OUT_DIR="$2"
      shift 2
      ;;
    --runs-dir)
      RUNS_DIR="$2"
      shift 2
      ;;
    --python)
      PYTHON_BIN="$2"
      shift 2
      ;;
    --threads)
      THREADS="$2"
      shift 2
      ;;
    --live)
      LIVE_BLIND=1
      shift
      ;;
    --ewc-timing)
      EWC_TIMING=1
      shift
      ;;
    --skip-build)
      SKIP_BUILD=1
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
mkdir -p "${MPLCONFIGDIR}"

if [[ "${SKIP_BUILD}" -eq 0 && "${MODE}" != "render" ]]; then
  echo "[Build] Compiling C++17 Walkin' Robin engines in experiments/comsol_gradcheck_2d/cpp/ ..."
  make -C "${SCRIPT_DIR}/cpp" all
fi

case "${MODE}" in
  smoke)
    OUT_DIR="${OUT_DIR:-${SCRIPT_DIR}/outputs/smoke}"
    echo "[Smoke] Running 3-lobe & blind 4-lobe kernel + walk verification ..."
    "${PYTHON_BIN}" -B -m experiments.comsol_gradcheck_2d.eval_gridreuse \
      --smoke \
      --ckpt-dir "${CKPT_DIR}" \
      --out-dir "${OUT_DIR}" \
      --threads "${THREADS}"
    echo "[Smoke] Running frozen COMSOL & blind 4-lobe reference audits ..."
    "${PYTHON_BIN}" -B -m experiments.comsol_gradcheck_2d.verify \
      --ckpt-dir "${CKPT_DIR}" \
      --n-kernel-points 512
    "${PYTHON_BIN}" -B -m experiments.comsol_gradcheck_2d.blind_cavity.verify_blind \
      --ckpt-dir "${CKPT_DIR}" \
      --n-kernel-points 512
    echo "[Smoke] Rendering Fig. 6a-b ..."
    "${PYTHON_BIN}" -B -m experiments.comsol_gradcheck_2d.render_figures \
      --out-dir "${OUT_DIR}/figures"
    ;;

  eval)
    OUT_DIR="${OUT_DIR:-${SCRIPT_DIR}/outputs/eval}"
    EVAL_CMD=(
      "${PYTHON_BIN}" -B -m experiments.comsol_gradcheck_2d.eval_gridreuse
      --cavity 3lobe
      --variant gridreuse_k16
      --ckpt-dir "${CKPT_DIR}"
      --out-dir "${OUT_DIR}"
      --threads "${THREADS}"
    )
    if [[ "${EWC_TIMING}" -eq 1 ]]; then
      EVAL_CMD+=(--ewc-timing)
    fi
    echo "[Eval] Running 16-seed 3-lobe grid-reuse (k=16) evaluation ..."
    "${EVAL_CMD[@]}"
    "${PYTHON_BIN}" -B -m experiments.comsol_gradcheck_2d.verify \
      --ckpt-dir "${CKPT_DIR}"
    "${PYTHON_BIN}" -B -m experiments.comsol_gradcheck_2d.render_figures \
      --runs-dir "${OUT_DIR}/3lobe_gridreuse_k16" \
      --out-dir "${OUT_DIR}/figures"
    ;;

  blind)
    OUT_DIR="${OUT_DIR:-${SCRIPT_DIR}/outputs/blind}"
    echo "[Blind] Running blind 4-lobe cavity reference & source-isolation verification ..."
    "${PYTHON_BIN}" -B -m experiments.comsol_gradcheck_2d.blind_cavity.verify_blind \
      --ckpt-dir "${CKPT_DIR}" \
      --out "${OUT_DIR}/blind_verification.json"
    if [[ "${LIVE_BLIND}" -eq 1 ]]; then
      echo "[Blind] Running live 16-seed blind 4-lobe grid-reuse evaluation ..."
      "${PYTHON_BIN}" -B -m experiments.comsol_gradcheck_2d.eval_gridreuse \
        --cavity 4lobe \
        --variant gridreuse_k16 \
        --ckpt-dir "${CKPT_DIR}" \
        --out-dir "${OUT_DIR}" \
        --threads "${THREADS}"
    fi
    ;;

  render)
    OUT_DIR="${OUT_DIR:-${SCRIPT_DIR}/outputs/figures}"
    RENDER_ARGS=(--out-dir "${OUT_DIR}")
    if [[ -n "${RUNS_DIR}" ]]; then
      RENDER_ARGS+=(--runs-dir "${RUNS_DIR}")
    fi
    echo "[Render] Generating Fig. 6a-b (zero torch dependency) ..."
    "${PYTHON_BIN}" -B -m experiments.comsol_gradcheck_2d.render_figures "${RENDER_ARGS[@]}"
    ;;

  train)
    OUT_DIR="${OUT_DIR:-${SCRIPT_DIR}/outputs/train}"
    echo "[Train] Generating strictly convex P1 FEM dataset and training FNO2d prior from scratch ..."
    "${PYTHON_BIN}" -B -m experiments.comsol_gradcheck_2d.train \
      --out-dir "${OUT_DIR}"
    ;;

  *)
    echo "Unsupported --mode '${MODE}'. Expected: smoke|eval|blind|render|train" >&2
    exit 2
    ;;
esac
