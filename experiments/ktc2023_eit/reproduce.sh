#!/usr/bin/env bash
# Unified 1-click launcher for Suite 6: Real-Laboratory KTC 2023 Saline-Tank EIT
# (Sec. 5.4 final para., App. E.3, Fig. 14, Tab. 10)
#
# Modes:
#   smoke    Fast end-to-end verification (uses KTC 2023 archives if staged, else synthetic 32-el fallback)
#   full     Full Tab. 10 & Fig. 14 benchmark (3-seed canonical, gallery L4/L6/L7, saline drift, 7-level ladder)
#   render   Render Fig. 14 (fig14_ktc_recon_gallery.{pdf,png}) from locked data/ktc2023_summary.json

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

MODE="smoke"
DATA_DIR="${DRWALK_KTC2023_DIR:-${SCRIPT_DIR}/outputs/assets}"
LOCAL_SOURCE=""
OUT_DIR=""
PYTHON_BIN="${PYTHON_BIN:-python3}"
SYNTHETIC_FALLBACK=0
SKIP_BUILD=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --mode)
      MODE="$2"
      shift 2
      ;;
    --data-dir)
      DATA_DIR="$2"
      shift 2
      ;;
    --local-source)
      LOCAL_SOURCE="$2"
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
    --synthetic-fallback)
      SYNTHETIC_FALLBACK=1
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

if [[ -n "${LOCAL_SOURCE}" ]]; then
  echo "[Assets] Staging KTC 2023 Zenodo archives & checkpoint from ${LOCAL_SOURCE} -> ${DATA_DIR} ..."
  "${PYTHON_BIN}" -B -m experiments.ktc2023_eit.assets.setup_assets \
    --dest "${DATA_DIR}" \
    --local-source "${LOCAL_SOURCE}" \
    --verify
fi

if [[ "${SKIP_BUILD}" -eq 0 && "${MODE}" != "render" ]]; then
  echo "[Build] Compiling native Metal EIT library in experiments/ktc2023_eit/metal/ ..."
  make -C "${SCRIPT_DIR}/metal" all
fi

case "${MODE}" in
  smoke)
    OUT_DIR="${OUT_DIR:-${SCRIPT_DIR}/outputs/smoke}"
    echo "[Smoke] Running KTC 2023 EIT smoke verification -> ${OUT_DIR} ..."
    if [[ "${SYNTHETIC_FALLBACK}" -eq 1 ]]; then
      "${PYTHON_BIN}" -B -m experiments.ktc2023_eit.run_ktc_eit \
        --mode smoke \
        --data-dir "${DATA_DIR}" \
        --out-dir "${OUT_DIR}" \
        --synthetic-fallback
    else
      "${PYTHON_BIN}" -B -m experiments.ktc2023_eit.run_ktc_eit \
        --mode smoke \
        --data-dir "${DATA_DIR}" \
        --out-dir "${OUT_DIR}"
    fi
    ;;

  full)
    OUT_DIR="${OUT_DIR:-${SCRIPT_DIR}/outputs/full}"
    echo "[Full] Running complete KTC 2023 EIT benchmark (Tab. 10 & Fig. 14) -> ${OUT_DIR} ..."
    "${PYTHON_BIN}" -B -m experiments.ktc2023_eit.run_ktc_eit \
      --mode full \
      --data-dir "${DATA_DIR}" \
      --out-dir "${OUT_DIR}"
    echo "[Full] Rendering Fig. 14 from freshly produced results ..."
    "${PYTHON_BIN}" -B -m experiments.ktc2023_eit.render_figures \
      --summary "${OUT_DIR}/ktc2023_full_results.json" \
      --out-dir "${OUT_DIR}/figures" \
      --no-verify-locked
    ;;

  render)
    OUT_DIR="${OUT_DIR:-${SCRIPT_DIR}/outputs/figures}"
    echo "[Render] Rendering Fig. 14 from locked data/ktc2023_summary.json -> ${OUT_DIR} ..."
    "${PYTHON_BIN}" -B -m experiments.ktc2023_eit.render_figures \
      --out-dir "${OUT_DIR}"
    ;;

  *)
    echo "Unsupported --mode '${MODE}'. Expected: smoke|full|render" >&2
    exit 2
    ;;
esac
