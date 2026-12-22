#!/usr/bin/env bash
# Unified 1-click launcher for Suite 4: 3D NVIDIA V100 Copper Heatsink Inverse Thermal Design
#
# Modes:
#   smoke   Fast 1-step 15-fin + 15x15-pin gradient smoke test + figure rendering
#   fins    Full 52-step 3D Moving-Robin DR.Walk 15-fin copper heatsink optimization (Fig. 9b, Tab. 9)
#   pins    Full 40-step 3D Moving-Robin DR.Walk 15x15-pin copper heatsink optimization (Fig. 13, Tab. 9)
#   parity  Full-domain 168-sensor 2048-walk unbiased Metal WoSt vs. COMSOL 6.2 parity audit (Tab. 9)
#   render  Render publication figures fig9a_v100_chip, fig9b_fins_pair, and fig13_pins_pair

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

MODE="smoke"
OUT_DIR=""
PYTHON_BIN="${PYTHON_BIN:-python3}"
BACKEND="metal"
SKIP_BUILD=0
WALKS_PARITY=2048

while [[ $# -gt 0 ]]; do
  case "$1" in
    --mode)
      MODE="$2"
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
    --walks)
      WALKS_PARITY="$2"
      shift 2
      ;;
    --skip-build)
      SKIP_BUILD=1
      shift
      ;;
    -h|--help)
      sed -n '2,10p' "$0"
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

if [[ "${SKIP_BUILD}" -eq 0 && "${MODE}" != "render" ]]; then
  echo "[Build] Compiling native Metal heatsink engine in experiments/v100_heatsink_3d/metal/ ..."
  make -C "${SCRIPT_DIR}/metal" all
fi

case "${MODE}" in
  smoke)
    OUT_DIR="${OUT_DIR:-${SCRIPT_DIR}/outputs/smoke}"
    echo "[Smoke] Running 1-step 15-fin & 15x15-pin Moving-Robin optimization + parity + figure render ..."
    "${PYTHON_BIN}" -B -m experiments.v100_heatsink_3d.optimize_fins \
      --name smoke_15fin --n-steps 1 --stage1-steps 1 \
      --walks-bot 32 --walks-top 16 --walks-eval 32 \
      --out-dir "${OUT_DIR}" --backend "${BACKEND}"
    "${PYTHON_BIN}" -B -m experiments.v100_heatsink_3d.optimize_pins \
      --name smoke_15x15pin --n-steps 1 --stage1-steps 1 \
      --walks-bot 32 --walks-top 16 --walks-eval 32 \
      --out-dir "${OUT_DIR}" --backend "${BACKEND}"
    "${PYTHON_BIN}" -B -m experiments.v100_heatsink_3d.eval_parity \
      --walks 32 --out "${OUT_DIR}/parity_smoke.json" --backend "${BACKEND}"
    "${PYTHON_BIN}" -B -m experiments.v100_heatsink_3d.render_figures \
      --out-dir "${OUT_DIR}/figures"
    ;;

  fins)
    OUT_DIR="${OUT_DIR:-${SCRIPT_DIR}/outputs/fins}"
    echo "[Fins] Running full 52-step DR.Walk 15-fin copper heatsink optimization (backend=${BACKEND}) ..."
    "${PYTHON_BIN}" -B -m experiments.v100_heatsink_3d.optimize_fins \
      --name drwalk_15fin_final \
      --out-dir "${OUT_DIR}" \
      --backend "${BACKEND}"
    ;;

  pins)
    OUT_DIR="${OUT_DIR:-${SCRIPT_DIR}/outputs/pins}"
    echo "[Pins] Running full 40-step DR.Walk 15x15-pin copper heatsink optimization (backend=${BACKEND}) ..."
    "${PYTHON_BIN}" -B -m experiments.v100_heatsink_3d.optimize_pins \
      --name drwalk_15x15pin_final \
      --out-dir "${OUT_DIR}" \
      --backend "${BACKEND}"
    ;;

  parity)
    OUT_DIR="${OUT_DIR:-${SCRIPT_DIR}/outputs/parity}"
    echo "[Parity] Running ${WALKS_PARITY}-walk Metal WoSt vs. COMSOL 6.2 parity audit (backend=${BACKEND}) ..."
    "${PYTHON_BIN}" -B -m experiments.v100_heatsink_3d.eval_parity \
      --walks "${WALKS_PARITY}" \
      --out "${OUT_DIR}/metal${WALKS_PARITY}_parity.json" \
      --backend "${BACKEND}"
    ;;

  render)
    OUT_DIR="${OUT_DIR:-${SCRIPT_DIR}/outputs/figures}"
    echo "[Render] Rendering Fig. 9a, Fig. 9b, and Fig. 13 into ${OUT_DIR} ..."
    "${PYTHON_BIN}" -B -m experiments.v100_heatsink_3d.render_figures \
      --out-dir "${OUT_DIR}"
    ;;

  *)
    echo "Unsupported --mode '${MODE}'. Expected: smoke|fins|pins|parity|render" >&2
    exit 2
    ;;
esac
