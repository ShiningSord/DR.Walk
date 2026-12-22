#!/usr/bin/env bash
# Unified 1-click launcher for Phase 1: 3D Four-Physics ICML Inverse Sculpting Benchmark
#
# Modes:
#   smoke          Fast end-to-end verification (3 steps + blind evaluation; defaults to zero-ckpt drwalk_fvm)
#   fig1           Reproduce Page-1 Fig. 1 (360 s DR.Walk + 3D FNO + blind audit + Fig. 1 render)
#   benchmark360   Full 6-method 360 s benchmark (Sec. 5.3, Fig. 8a-b, Tab. 4) + blind raw4k audit
#   benchmark720   Extended 3-method 720 s benchmark (App. D.2, Tab. 4, Fig. 10) + blind raw4k audit
#   ablation       16-repeat 9-arm dual-channel split ablation (App. D.1, Tab. 3)
#   curvature      Prospective Dirichlet curvature verification (App. D.1, Eq. 19; pass --quick for 2-shape check)
#   pscaling       3D Mode-B parameter-dimension scaling p in {126..7686} (Fig. 8c; pass --quick for p=126 smoke)
#   train-fno      Generate strictly convex 4-primitive dataset & train 3D FNO priors from scratch
#   train-resunet  Generate non-letter 5-primitive dataset & train 3D ResUNet priors from scratch
#   render         Render Fig. 1, Fig. 8b, and Fig. 8c from an existing output directory

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

MODE="fig1"
METHOD=""
CKPT_DIR="${SCRIPT_DIR}/checkpoints"
OUT_DIR=""
PYTHON_BIN="${PYTHON_BIN:-python3}"
BACKEND="metal"
SKIP_BUILD=0
QUICK=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --mode)
      MODE="$2"
      shift 2
      ;;
    --method)
      METHOD="$2"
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
    --python)
      PYTHON_BIN="$2"
      shift 2
      ;;
    --backend)
      BACKEND="$2"
      shift 2
      ;;
    --quick)
      QUICK=1
      shift
      ;;
    --skip-build)
      SKIP_BUILD=1
      shift
      ;;
    -h|--help)
      sed -n '2,18p' "$0"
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
export DRJIT_CACHE_DIR="${DRJIT_CACHE_DIR:-/tmp/drwalk_drjit_cache}"
mkdir -p "${MPLCONFIGDIR}" "${DRJIT_CACHE_DIR}"

if [[ "${SKIP_BUILD}" -eq 0 ]]; then
  echo "[Build] Compiling native Metal & remesh libraries in drwalk/metal/ ..."
  make -C "${REPO_ROOT}/drwalk/metal" all
  if [[ "${MODE}" == "pscaling" ]]; then
    echo "[Build] Compiling native Metal p-scaling library in experiments/icml_sculpt_3d/p_scaling/metal/ ..."
    make -C "${SCRIPT_DIR}/p_scaling/metal" all
  fi
fi

case "${MODE}" in
  smoke)
    METHOD="${METHOD:-drwalk_fvm}"
    OUT_DIR="${OUT_DIR:-${SCRIPT_DIR}/outputs/smoke}"
    echo "[Smoke] Running 3-step end-to-end verification (method=${METHOD}, backend=${BACKEND}) ..."
    "${PYTHON_BIN}" -B -m experiments.icml_sculpt_3d.run_sculpt \
      --config "${SCRIPT_DIR}/configs/bench_360s.json" \
      --methods "${METHOD}" \
      --smoke-steps 3 \
      --ckpt-dir "${CKPT_DIR}" \
      --out-dir "${OUT_DIR}" \
      --backend "${BACKEND}"
    echo "[Smoke] Running blind walk + IoU + topology verification ..."
    "${PYTHON_BIN}" -B -m experiments.icml_sculpt_3d.evaluate \
      --runs-dir "${OUT_DIR}" \
      --methods "${METHOD}" \
      --fvm-walks 16 \
      --raw-walks 32 \
      --iou-res 32 \
      --cd-samples 2000 \
      --ckpt-dir "${CKPT_DIR}" \
      --backend "${BACKEND}"
    ;;

  fig1)
    METHOD="${METHOD:-drwalk_fno}"
    OUT_DIR="${OUT_DIR:-${SCRIPT_DIR}/outputs/fig1}"
    echo "[Fig. 1] Running 360 s sculpting (${METHOD}) ..."
    "${PYTHON_BIN}" -B -m experiments.icml_sculpt_3d.run_sculpt \
      --config "${SCRIPT_DIR}/configs/bench_360s.json" \
      --methods "${METHOD}" \
      --ckpt-dir "${CKPT_DIR}" \
      --out-dir "${OUT_DIR}" \
      --backend "${BACKEND}"
    echo "[Fig. 1] Running independent blind raw4k audit ..."
    "${PYTHON_BIN}" -B -m experiments.icml_sculpt_3d.evaluate \
      --runs-dir "${OUT_DIR}" \
      --methods "${METHOD}" \
      --ckpt-dir "${CKPT_DIR}" \
      --backend "${BACKEND}"
    echo "[Fig. 1] Rendering Fig. 1 teaser ..."
    "${PYTHON_BIN}" -B -m experiments.icml_sculpt_3d.render_figures \
      --figure fig1 \
      --runs-dir "${OUT_DIR}" \
      --method "${METHOD}" \
      --out-dir "${OUT_DIR}/figures" \
      --backend "${BACKEND}"
    ;;

  benchmark360)
    METHOD="${METHOD:-all}"
    OUT_DIR="${OUT_DIR:-${SCRIPT_DIR}/outputs/bench_360s}"
    "${PYTHON_BIN}" -B -m experiments.icml_sculpt_3d.run_sculpt \
      --config "${SCRIPT_DIR}/configs/bench_360s.json" \
      --methods "${METHOD}" \
      --ckpt-dir "${CKPT_DIR}" \
      --out-dir "${OUT_DIR}" \
      --backend "${BACKEND}"
    "${PYTHON_BIN}" -B -m experiments.icml_sculpt_3d.evaluate \
      --runs-dir "${OUT_DIR}" \
      --ckpt-dir "${CKPT_DIR}" \
      --save-face-fields "${OUT_DIR}/face_fields_360s.npz" \
      --backend "${BACKEND}"
    "${PYTHON_BIN}" -B -m experiments.icml_sculpt_3d.render_figures \
      --figure all \
      --runs-dir "${OUT_DIR}" \
      --out-dir "${OUT_DIR}/figures" \
      --backend "${BACKEND}"
    ;;

  benchmark720)
    METHOD="${METHOD:-all}"
    OUT_DIR="${OUT_DIR:-${SCRIPT_DIR}/outputs/bench_720s}"
    "${PYTHON_BIN}" -B -m experiments.icml_sculpt_3d.run_sculpt \
      --config "${SCRIPT_DIR}/configs/bench_720s.json" \
      --methods "${METHOD}" \
      --ckpt-dir "${CKPT_DIR}" \
      --out-dir "${OUT_DIR}" \
      --backend "${BACKEND}"
    "${PYTHON_BIN}" -B -m experiments.icml_sculpt_3d.evaluate \
      --runs-dir "${OUT_DIR}" \
      --ckpt-dir "${CKPT_DIR}" \
      --save-face-fields "${OUT_DIR}/face_fields_720s.npz" \
      --backend "${BACKEND}"
    ;;

  ablation)
    OUT_DIR="${OUT_DIR:-${SCRIPT_DIR}/outputs/ablation}"
    "${PYTHON_BIN}" -B -m experiments.icml_sculpt_3d.run_ablation \
      --config "${SCRIPT_DIR}/configs/channel_ablation.json" \
      --ckpt-dir "${CKPT_DIR}" \
      --out "${OUT_DIR}/channel_ablation_summary.json" \
      --backend "${BACKEND}"
    ;;

  curvature)
    OUT_DIR="${OUT_DIR:-${SCRIPT_DIR}/outputs/curvature}"
    CURV_MODE="full"
    if [[ "${QUICK}" -eq 1 ]]; then
      CURV_MODE="quick"
    fi
    "${PYTHON_BIN}" -B -m experiments.icml_sculpt_3d.verify_curvature \
      --mode "${CURV_MODE}" \
      --ckpt-dir "${CKPT_DIR}" \
      --out "${OUT_DIR}/curvature_verification.json" \
      --backend "${BACKEND}"
    ;;

  pscaling)
    OUT_DIR="${OUT_DIR:-${SCRIPT_DIR}/outputs/pscaling}"
    if [[ "${QUICK}" -eq 1 ]]; then
      PS_MODE="smoke"
      PS_JSON="${OUT_DIR}/pscaling_smoke.json"
      "${PYTHON_BIN}" -B -m experiments.icml_sculpt_3d.p_scaling.run_pscaling \
        --mode "${PS_MODE}" \
        --ckpt-dir "${CKPT_DIR}" \
        --out "${PS_JSON}" \
        --backend "${BACKEND}"
      echo "[p-scaling smoke] Note: --quick benchmarks p=126 only (${PS_JSON})."
      echo "[p-scaling smoke] Rendering Fig. 8c from locked 4-resolution reference JSON (p_scaling/data/pscaling_results.json); omit --quick to render freshly swept 4-resolution data."
      "${PYTHON_BIN}" -B -m experiments.icml_sculpt_3d.render_figures \
        --figure fig8c \
        --out-dir "${OUT_DIR}/figures"
    else
      PS_MODE="full"
      PS_JSON="${OUT_DIR}/pscaling_results.json"
      "${PYTHON_BIN}" -B -m experiments.icml_sculpt_3d.p_scaling.run_pscaling \
        --mode "${PS_MODE}" \
        --ckpt-dir "${CKPT_DIR}" \
        --out "${PS_JSON}" \
        --backend "${BACKEND}"
      "${PYTHON_BIN}" -B -m experiments.icml_sculpt_3d.render_figures \
        --figure fig8c \
        --pscaling-json "${PS_JSON}" \
        --out-dir "${OUT_DIR}/figures"
    fi
    ;;

  train-fno)
    OUT_DIR="${OUT_DIR:-${SCRIPT_DIR}/outputs/trained_fno}"
    "${PYTHON_BIN}" -B -m experiments.icml_sculpt_3d.train_priors \
      --model fno \
      --out-dir "${OUT_DIR}" \
      --backend "${BACKEND}"
    ;;

  train-resunet)
    OUT_DIR="${OUT_DIR:-${SCRIPT_DIR}/outputs/trained_resunet}"
    "${PYTHON_BIN}" -B -m experiments.icml_sculpt_3d.train_priors \
      --model resunet \
      --out-dir "${OUT_DIR}" \
      --backend "${BACKEND}"
    ;;

  render)
    OUT_DIR="${OUT_DIR:-${SCRIPT_DIR}/outputs/fig1}"
    METHOD="${METHOD:-drwalk_fno}"
    "${PYTHON_BIN}" -B -m experiments.icml_sculpt_3d.render_figures \
      --figure all \
      --runs-dir "${OUT_DIR}" \
      --method "${METHOD}" \
      --out-dir "${OUT_DIR}/figures" \
      --backend "${BACKEND}"
    ;;

  *)
    echo "Unsupported --mode '${MODE}'. Expected: smoke|fig1|benchmark360|benchmark720|ablation|curvature|pscaling|train-fno|train-resunet|render" >&2
    exit 2
    ;;
esac
