#!/usr/bin/env bash
# =============================================================================
# DR.Walk One-Click Full 6-Suite Reproduction & Paper-Parity Launcher
# =============================================================================
#
# Sequentially reproduces ALL 6 paper benchmark suites in full paper mode
# (zero GPU contention across equal-clock budgets, zero neural prior retraining),
# runs independent COMSOL 6.2 P4-FEM / P2-FEM verification when COMSOL is
# available, re-renders all 22 publication vector PDFs (15 experiment figures +
# 7 method schematics) into <out-dir>/figures/, and writes an automated
# Paper-Parity Audit Report (<out-dir>/PAPER_PARITY_REPORT.md + JSON).
#
# Usage:
#   bash reproduce_all.sh [OPTIONS]
#
# Options:
#   --out-dir <DIR>       Output root directory (default: outputs/full_repro)
#   --assets-root <DIR>   Local root for linking & SHA-256-verifying locked
#                         checkpoints/datasets (or set DRWALK_ASSETS_ROOT)
#   --only <LIST>         Comma-separated stages to run:
#                         assets,suite1,suite2,suite3,suite4,suite5,suite6,schematics,audit
#   --resume              Skip substages with existing markers under <out-dir>/markers/
#   --dry-run             Print complete execution plan & audit dry-run without running GPU/COMSOL
#   --skip-comsol         Skip independent COMSOL 6.2 batch verification
#   --comsol-bin <PATH>   Explicit path to COMSOL CLI binary (or set COMSOL_BIN)
#   --python <PATH>       Python interpreter override (or set PYTHON_BIN)
#   --allow-download      Download missing assets from manifest URLs when --assets-root is absent
#   --comsol-threads <N>  CPU threads for COMSOL batch solves (default: 6)
#   --no-caffeinate       Disable automatic macOS `caffeinate -i` sleep prevention
#   -h, --help            Show this help message
#
# Compatible with macOS stock /bin/bash 3.2.57 (no Bash 4+ features).
# =============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="${SCRIPT_DIR}"

OUT_DIR="${REPO_ROOT}/outputs/full_repro"
ASSETS_ROOT="${DRWALK_ASSETS_ROOT:-}"
ONLY_CSV=""
RESUME=0
DRY_RUN=0
SKIP_COMSOL=0
COMSOL_BIN="${COMSOL_BIN:-}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
ALLOW_DOWNLOAD=0
COMSOL_THREADS="${COMSOL_THREADS:-6}"
NO_CAFFEINATE=0
ORIG_ARGS_COUNT=$#

# Preserve original arguments for optional caffeinate re-exec (Bash 3.2 safe)
ORIG_ARGS=()
if [[ $# -gt 0 ]]; then
  ORIG_ARGS=("$@")
fi

while [[ $# -gt 0 ]]; do
  case "$1" in
    --out-dir)
      OUT_DIR="$2"
      shift 2
      ;;
    --assets-root)
      ASSETS_ROOT="$2"
      shift 2
      ;;
    --only)
      ONLY_CSV="$2"
      shift 2
      ;;
    --resume)
      RESUME=1
      shift
      ;;
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    --skip-comsol)
      SKIP_COMSOL=1
      shift
      ;;
    --comsol-bin)
      COMSOL_BIN="$2"
      shift 2
      ;;
    --python)
      PYTHON_BIN="$2"
      shift 2
      ;;
    --allow-download)
      ALLOW_DOWNLOAD=1
      shift
      ;;
    --comsol-threads)
      COMSOL_THREADS="$2"
      shift 2
      ;;
    --no-caffeinate)
      NO_CAFFEINATE=1
      shift
      ;;
    -h|--help)
      sed -n '2,35p' "$0"
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      echo "Run '$0 --help' for usage." >&2
      exit 2
      ;;
  esac
done

# Keep macOS awake during long sequential GPU/COMSOL runs (skip in --dry-run)
if [[ "${DRY_RUN}" -eq 0 && "${NO_CAFFEINATE}" -eq 0 && -z "${DRWALK_CAFFEINATED:-}" ]]; then
  if command -v caffeinate >/dev/null 2>&1; then
    export DRWALK_CAFFEINATED=1
    if [[ "${ORIG_ARGS_COUNT}" -gt 0 ]]; then
      exec caffeinate -i /bin/bash "$0" "${ORIG_ARGS[@]}"
    else
      exec caffeinate -i /bin/bash "$0"
    fi
  fi
fi

# Resolve OUT_DIR to an absolute path cleanly
case "${OUT_DIR}" in
  /*) ;;
  *) OUT_DIR="${REPO_ROOT}/${OUT_DIR}" ;;
esac

if [[ -n "${ASSETS_ROOT}" ]]; then
  case "${ASSETS_ROOT}" in
    /*) ;;
    *) ASSETS_ROOT="${REPO_ROOT}/${ASSETS_ROOT}" ;;
  esac
fi

export PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export PYTHONDONTWRITEBYTECODE=1
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/drwalk_mpl_cache}"
export DRJIT_CACHE_DIR="${DRJIT_CACHE_DIR:-/tmp/drwalk_drjit_cache}"
export PYTORCH_ENABLE_MPS_FALLBACK="${PYTORCH_ENABLE_MPS_FALLBACK:-0}"

STAGED_ASSETS="${OUT_DIR}/assets"
LOG_DIR="${OUT_DIR}/logs"
MARKER_DIR="${OUT_DIR}/markers"
FIGURES_DIR="${OUT_DIR}/figures"
TIMINGS_JSON="${OUT_DIR}/timings.json"

ALL_STAGES="assets suite1 suite2 suite3 suite4 suite5 suite6 schematics audit"

stage_selected() {
  local target="$1"
  if [[ -z "${ONLY_CSV}" ]]; then
    return 0
  fi
  local padded=",${ONLY_CSV},"
  case "${padded}" in
    *",${target},"*) return 0 ;;
    *) return 1 ;;
  esac
}

validate_only_csv() {
  if [[ -z "${ONLY_CSV}" ]]; then
    return 0
  fi
  local old_ifs="${IFS}"
  IFS=","
  local item=""
  for item in ${ONLY_CSV}; do
    case "${item}" in
      assets|suite1|suite2|suite3|suite4|suite5|suite6|schematics|audit) ;;
      *)
        IFS="${old_ifs}"
        echo "ERROR: Unknown stage '${item}' in --only." >&2
        echo "Valid stages: assets,suite1,suite2,suite3,suite4,suite5,suite6,schematics,audit" >&2
        exit 2
        ;;
    esac
  done
  IFS="${old_ifs}"
}

detect_comsol() {
  if [[ "${SKIP_COMSOL}" -eq 1 ]]; then
    return 1
  fi
  if [[ -n "${COMSOL_BIN}" ]]; then
    if [[ -x "${COMSOL_BIN}" ]]; then
      echo "${COMSOL_BIN}"
      return 0
    fi
    echo "ERROR: --comsol-bin '${COMSOL_BIN}' does not exist or is not executable." >&2
    exit 2
  fi
  if command -v comsol >/dev/null 2>&1; then
    command -v comsol
    return 0
  fi
  local cand=""
  for cand in /Applications/COMSOL*/Multiphysics/bin/comsol; do
    if [[ -x "${cand}" ]]; then
      echo "${cand}"
      return 0
    fi
  done
  return 1
}

record_timing() {
  local substage="$1"
  local elapsed="$2"
  local status_str="$3"
  "${PYTHON_BIN}" -B - "${TIMINGS_JSON}" "${substage}" "${elapsed}" "${status_str}" <<'PY'
import json
from pathlib import Path
import sys

path = Path(sys.argv[1])
name = sys.argv[2]
elapsed = float(sys.argv[3])
status = sys.argv[4]
path.parent.mkdir(parents=True, exist_ok=True)
data = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {"stages": {}}
data.setdefault("stages", {})[name] = {"elapsed_s": elapsed, "status": status}
tmp = path.with_suffix(".json.tmp")
tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
tmp.replace(path)
PY
}

# Execute a substage with logging, wall-clock timing, --resume marker, and --dry-run printout
run_substage() {
  local substage="$1"
  local desc="$2"
  local fn_name="$3"
  local marker="${MARKER_DIR}/${substage}.done"
  local log_file="${LOG_DIR}/${substage}.log"

  if [[ "${DRY_RUN}" -eq 1 ]]; then
    if [[ "${RESUME}" -eq 1 && -f "${marker}" ]]; then
      printf "  [SKIP-RESUME] %-28s %s (marker exists)\n" "${substage}" "${desc}"
    else
      printf "  [PLAN       ] %-28s %s\n" "${substage}" "${desc}"
    fi
    return 0
  fi

  if [[ "${RESUME}" -eq 1 && -f "${marker}" ]]; then
    echo ">>> [RESUME SKIP] ${substage}: ${desc} (marker ${marker} present)"
    return 0
  fi

  mkdir -p "${LOG_DIR}" "${MARKER_DIR}" "${MPLCONFIGDIR}" "${DRJIT_CACHE_DIR}"
  echo ""
  echo "================================================================================"
  echo ">>> [START] ${substage} — ${desc}"
  echo "    Log: ${log_file}"
  echo "================================================================================"
  local t0
  t0="$(date +%s)"

  if "${fn_name}" 2>&1 | tee "${log_file}"; then
    local t1 elapsed
    t1="$(date +%s)"
    elapsed=$((t1 - t0))
    date -u +"%Y-%m-%dT%H:%M:%SZ" > "${marker}"
    record_timing "${substage}" "${elapsed}" "ok"
    echo ">>> [DONE ] ${substage} completed in ${elapsed}s"
  else
    local rc=$?
    local t1 elapsed
    t1="$(date +%s)"
    elapsed=$((t1 - t0))
    record_timing "${substage}" "${elapsed}" "failed_rc_${rc}"
    echo ">>> [FAIL ] ${substage} exited with code ${rc} after ${elapsed}s (see ${log_file})" >&2
    exit "${rc}"
  fi
}

copy_if_exists() {
  local src="$1"
  local dst_name="$2"
  if [[ -f "${src}" ]]; then
    cp -f "${src}" "${FIGURES_DIR}/${dst_name}"
  fi
}

collect_figures() {
  if [[ "${DRY_RUN}" -eq 1 ]]; then
    return 0
  fi
  mkdir -p "${FIGURES_DIR}"
  # Suite 1
  copy_if_exists "${OUT_DIR}/icml_sculpt_3d/bench_360s/figures/fig1_teaser.pdf" "fig1_teaser.pdf"
  copy_if_exists "${OUT_DIR}/icml_sculpt_3d/bench_360s/figures/fig1_teaser.png" "fig1_teaser.png"
  copy_if_exists "${OUT_DIR}/icml_sculpt_3d/bench_360s/figures/fig8b_prior_spectrum.pdf" "fig8b_prior_spectrum.pdf"
  copy_if_exists "${OUT_DIR}/icml_sculpt_3d/bench_360s/figures/fig8b_prior_spectrum.png" "fig8b_prior_spectrum.png"
  copy_if_exists "${OUT_DIR}/icml_sculpt_3d/pscaling/figures/fig8c_3d_pscaling.pdf" "fig8c_3d_pscaling.pdf"
  copy_if_exists "${OUT_DIR}/icml_sculpt_3d/pscaling/figures/fig8c_3d_pscaling.png" "fig8c_3d_pscaling.png"
  # Suite 2
  copy_if_exists "${OUT_DIR}/comsol_gradcheck_2d/figures/fig6a_adj_errors.pdf" "fig6a_adj_errors.pdf"
  copy_if_exists "${OUT_DIR}/comsol_gradcheck_2d/figures/fig6a_adj_errors.png" "fig6a_adj_errors.png"
  copy_if_exists "${OUT_DIR}/comsol_gradcheck_2d/figures/fig6b_robin_curve.pdf" "fig6b_robin_curve.pdf"
  copy_if_exists "${OUT_DIR}/comsol_gradcheck_2d/figures/fig6b_robin_curve.png" "fig6b_robin_curve.png"
  copy_if_exists "${OUT_DIR}/comsol_gradcheck_2d/figures/fig6_preview.png" "fig6_preview.png"
  # Suite 3
  copy_if_exists "${OUT_DIR}/pdebench_darcy/figures/fig7a_darcy_debias.pdf" "fig7a_darcy_debias.pdf"
  copy_if_exists "${OUT_DIR}/pdebench_darcy/figures/fig7a_darcy_debias.png" "fig7a_darcy_debias.png"
  copy_if_exists "${OUT_DIR}/pdebench_darcy/figures/fig7b_darcy_ewc.pdf" "fig7b_darcy_ewc.pdf"
  copy_if_exists "${OUT_DIR}/pdebench_darcy/figures/fig7b_darcy_ewc.png" "fig7b_darcy_ewc.png"
  copy_if_exists "${OUT_DIR}/pdebench_darcy/figures/fig7c_darcy_sobolev.pdf" "fig7c_darcy_sobolev.pdf"
  copy_if_exists "${OUT_DIR}/pdebench_darcy/figures/fig7c_darcy_sobolev.png" "fig7c_darcy_sobolev.png"
  copy_if_exists "${OUT_DIR}/pdebench_darcy/figures/fig7_preview.png" "fig7_preview.png"
  # Suite 4
  copy_if_exists "${OUT_DIR}/v100_heatsink_3d/figures/fig9a_v100_chip.pdf" "fig9a_v100_chip.pdf"
  copy_if_exists "${OUT_DIR}/v100_heatsink_3d/figures/fig9a_v100_chip.png" "fig9a_v100_chip.png"
  copy_if_exists "${OUT_DIR}/v100_heatsink_3d/figures/fig9b_fins_pair.pdf" "fig9b_fins_pair.pdf"
  copy_if_exists "${OUT_DIR}/v100_heatsink_3d/figures/fig9b_fins_pair.png" "fig9b_fins_pair.png"
  copy_if_exists "${OUT_DIR}/v100_heatsink_3d/figures/fig13_pins_pair.pdf" "fig13_pins_pair.pdf"
  copy_if_exists "${OUT_DIR}/v100_heatsink_3d/figures/fig13_pins_pair.png" "fig13_pins_pair.png"
  copy_if_exists "${OUT_DIR}/v100_heatsink_3d/figures/fig9_preview.png" "fig9_preview.png"
  # Suite 5
  copy_if_exists "${OUT_DIR}/spot_cow_and_baselines/figures/fig11a_spot_cow_showcase.pdf" "fig11a_spot_cow_showcase.pdf"
  copy_if_exists "${OUT_DIR}/spot_cow_and_baselines/figures/fig11a_spot_cow_showcase.png" "fig11a_spot_cow_showcase.png"
  copy_if_exists "${OUT_DIR}/spot_cow_and_baselines/figures/fig11b_spot_cow_refraction.pdf" "fig11b_spot_cow_refraction.pdf"
  copy_if_exists "${OUT_DIR}/spot_cow_and_baselines/figures/fig11b_spot_cow_refraction.png" "fig11b_spot_cow_refraction.png"
  copy_if_exists "${OUT_DIR}/spot_cow_and_baselines/figures/fig12_baselines.pdf" "fig12_baselines.pdf"
  copy_if_exists "${OUT_DIR}/spot_cow_and_baselines/figures/fig12_baselines.png" "fig12_baselines.png"
  # Suite 6
  copy_if_exists "${OUT_DIR}/ktc2023_eit/figures/fig14_ktc_recon_gallery.pdf" "fig14_ktc_recon_gallery.pdf"
  copy_if_exists "${OUT_DIR}/ktc2023_eit/figures/fig14_ktc_recon_gallery.png" "fig14_ktc_recon_gallery.png"
  # Schematics (all 7 PDFs + PNG previews)
  local sch=""
  for sch in fig2a_wost fig2b_residual_cv fig3_pipeline fig3a_interface_c0 fig3b_biharmonic_lift fig4a_frozen_load fig4b_moving_robin; do
    copy_if_exists "${OUT_DIR}/schematics/${sch}.pdf" "${sch}.pdf"
    copy_if_exists "${OUT_DIR}/schematics/${sch}.png" "${sch}.png"
  done
}

run_incremental_audit() {
  if [[ "${DRY_RUN}" -eq 1 ]]; then
    return 0
  fi
  collect_figures
  "${PYTHON_BIN}" -B "${REPO_ROOT}/scripts/audit_paper_parity.py" \
    --out-dir "${OUT_DIR}" \
    --timings "${TIMINGS_JSON}"
}

# =============================================================================
# STAGE 0: LINK & SHA-256 VERIFY LOCKED CHECKPOINTS & DATASETS (ZERO RETRAINING)
# =============================================================================

_stage_suite1_assets() {
  local dest="${STAGED_ASSETS}/icml_sculpt_3d"
  mkdir -p "${dest}"
  if [[ -n "${ASSETS_ROOT}" ]]; then
    if [[ -d "${ASSETS_ROOT}/icml_sculpt_3d" && -d "${ASSETS_ROOT}/sculpt_3d/surrogate" ]]; then
      "${PYTHON_BIN}" -B -m experiments.icml_sculpt_3d.checkpoints.setup_checkpoints \
        --dest "${dest}" \
        --local-source "${ASSETS_ROOT}/icml_sculpt_3d" \
        --local-source "${ASSETS_ROOT}/sculpt_3d/surrogate" \
        --verify && return 0
    fi
    "${PYTHON_BIN}" -B -m experiments.icml_sculpt_3d.checkpoints.setup_checkpoints \
      --dest "${dest}" \
      --local-source "${ASSETS_ROOT}" \
      --verify
  elif [[ "${ALLOW_DOWNLOAD}" -eq 1 ]]; then
    "${PYTHON_BIN}" -B -m experiments.icml_sculpt_3d.checkpoints.setup_checkpoints \
      --dest "${dest}" --download --verify
  else
    "${PYTHON_BIN}" -B -m experiments.icml_sculpt_3d.checkpoints.setup_checkpoints \
      --dest "${dest}" \
      --local-source "${REPO_ROOT}/experiments/icml_sculpt_3d/checkpoints" \
      --verify
  fi
}

_stage_suite2_assets() {
  local dest="${STAGED_ASSETS}/comsol_gradcheck_2d"
  mkdir -p "${dest}"
  if [[ -n "${ASSETS_ROOT}" ]]; then
    if [[ -d "${ASSETS_ROOT}/validation_robin_2d" ]]; then
      "${PYTHON_BIN}" -B -m experiments.comsol_gradcheck_2d.checkpoints.setup_checkpoints \
        --dest "${dest}" \
        --local-source "${ASSETS_ROOT}/validation_robin_2d" \
        --verify && return 0
    fi
    "${PYTHON_BIN}" -B -m experiments.comsol_gradcheck_2d.checkpoints.setup_checkpoints \
      --dest "${dest}" \
      --local-source "${ASSETS_ROOT}" \
      --verify
  elif [[ "${ALLOW_DOWNLOAD}" -eq 1 ]]; then
    "${PYTHON_BIN}" -B -m experiments.comsol_gradcheck_2d.checkpoints.setup_checkpoints \
      --dest "${dest}" --download --verify
  else
    "${PYTHON_BIN}" -B -m experiments.comsol_gradcheck_2d.checkpoints.setup_checkpoints \
      --dest "${dest}" \
      --local-source "${REPO_ROOT}/experiments/comsol_gradcheck_2d/checkpoints" \
      --verify
  fi
}

_stage_suite3_assets() {
  local dest="${STAGED_ASSETS}/pdebench_darcy"
  mkdir -p "${dest}"
  if [[ -n "${ASSETS_ROOT}" ]]; then
    if [[ -d "${ASSETS_ROOT}/.cache" ]]; then
      "${PYTHON_BIN}" -B -m experiments.pdebench_darcy.assets.setup_assets \
        --dest "${dest}" \
        --local-source "${ASSETS_ROOT}/.cache" \
        --verify && return 0
    fi
    "${PYTHON_BIN}" -B -m experiments.pdebench_darcy.assets.setup_assets \
      --dest "${dest}" \
      --local-source "${ASSETS_ROOT}" \
      --verify
  elif [[ "${ALLOW_DOWNLOAD}" -eq 1 ]]; then
    "${PYTHON_BIN}" -B -m experiments.pdebench_darcy.assets.setup_assets \
      --dest "${dest}" --download --verify
  else
    "${PYTHON_BIN}" -B -m experiments.pdebench_darcy.assets.setup_assets \
      --dest "${dest}" \
      --local-source "${REPO_ROOT}/experiments/pdebench_darcy/assets" \
      --verify
  fi
}

_stage_suite6_assets() {
  local dest="${STAGED_ASSETS}/ktc2023_eit"
  mkdir -p "${dest}"
  if [[ -n "${ASSETS_ROOT}" ]]; then
    if [[ -d "${ASSETS_ROOT}/.cache/ktc2023" ]]; then
      "${PYTHON_BIN}" -B -m experiments.ktc2023_eit.assets.setup_assets \
        --dest "${dest}" \
        --local-source "${ASSETS_ROOT}/.cache/ktc2023" \
        --verify && return 0
    fi
    "${PYTHON_BIN}" -B -m experiments.ktc2023_eit.assets.setup_assets \
      --dest "${dest}" \
      --local-source "${ASSETS_ROOT}" \
      --verify
  elif [[ "${ALLOW_DOWNLOAD}" -eq 1 ]]; then
    "${PYTHON_BIN}" -B -m experiments.ktc2023_eit.assets.setup_assets \
      --dest "${dest}" --download --verify
  else
    "${PYTHON_BIN}" -B -m experiments.ktc2023_eit.assets.setup_assets \
      --dest "${dest}" \
      --local-source "${REPO_ROOT}/experiments/ktc2023_eit/outputs/assets" \
      --verify
  fi
}

do_assets() {
  echo "[Assets] Staging & SHA-256-verifying Suite 1 (6 locked .pt checkpoints) ..."
  _stage_suite1_assets
  echo "[Assets] Staging & SHA-256-verifying Suite 2 (locked 2D FNO prior.pt) ..."
  _stage_suite2_assets
  echo "[Assets] Staging & SHA-256-verifying Suite 3 (PDEBench Darcy HDF5 + U-Net/FNO/HINTS) ..."
  _stage_suite3_assets
  echo "[Assets] Staging & SHA-256-verifying Suite 6 (KTC 2023 Zenodo 10986692 + U-Net) ..."
  _stage_suite6_assets
}

# =============================================================================
# STAGE 1: SUITE 1 — icml_sculpt_3d (Fig. 1, Sec. 5.3, Fig. 8, Tabs. 3-4, App. D)
# =============================================================================

do_suite1_bench360() {
  /bin/bash "${REPO_ROOT}/experiments/icml_sculpt_3d/reproduce.sh" \
    --mode benchmark360 \
    --ckpt-dir "${STAGED_ASSETS}/icml_sculpt_3d" \
    --out-dir "${OUT_DIR}/icml_sculpt_3d/bench_360s" \
    --python "${PYTHON_BIN}" \
    --backend metal
}

do_suite1_bench720() {
  /bin/bash "${REPO_ROOT}/experiments/icml_sculpt_3d/reproduce.sh" \
    --mode benchmark720 \
    --ckpt-dir "${STAGED_ASSETS}/icml_sculpt_3d" \
    --out-dir "${OUT_DIR}/icml_sculpt_3d/bench_720s" \
    --python "${PYTHON_BIN}" \
    --backend metal \
    --skip-build
}

do_suite1_ablation() {
  /bin/bash "${REPO_ROOT}/experiments/icml_sculpt_3d/reproduce.sh" \
    --mode ablation \
    --ckpt-dir "${STAGED_ASSETS}/icml_sculpt_3d" \
    --out-dir "${OUT_DIR}/icml_sculpt_3d/ablation" \
    --python "${PYTHON_BIN}" \
    --backend metal \
    --skip-build
}

do_suite1_curvature() {
  /bin/bash "${REPO_ROOT}/experiments/icml_sculpt_3d/reproduce.sh" \
    --mode curvature \
    --ckpt-dir "${STAGED_ASSETS}/icml_sculpt_3d" \
    --out-dir "${OUT_DIR}/icml_sculpt_3d/curvature" \
    --python "${PYTHON_BIN}" \
    --backend metal \
    --skip-build
}

do_suite1_pscaling() {
  /bin/bash "${REPO_ROOT}/experiments/icml_sculpt_3d/reproduce.sh" \
    --mode pscaling \
    --ckpt-dir "${STAGED_ASSETS}/icml_sculpt_3d" \
    --out-dir "${OUT_DIR}/icml_sculpt_3d/pscaling" \
    --python "${PYTHON_BIN}" \
    --backend metal
}

# =============================================================================
# STAGE 2: SUITE 2 — comsol_gradcheck_2d (Sec. 5.1, Fig. 6, App. C.2 + COMSOL)
# =============================================================================

do_suite2_eval() {
  /bin/bash "${REPO_ROOT}/experiments/comsol_gradcheck_2d/reproduce.sh" \
    --mode eval \
    --ewc-timing \
    --ckpt-dir "${STAGED_ASSETS}/comsol_gradcheck_2d" \
    --out-dir "${OUT_DIR}/comsol_gradcheck_2d" \
    --python "${PYTHON_BIN}"
  # Re-render Fig. 6a-b using canonical representative seed 314167 from the fresh 16-seed run
  "${PYTHON_BIN}" -B -m experiments.comsol_gradcheck_2d.render_figures \
    --runs-dir "${OUT_DIR}/comsol_gradcheck_2d/3lobe_gridreuse_k16" \
    --seed 314167 \
    --out-dir "${OUT_DIR}/comsol_gradcheck_2d/figures"
}

do_suite2_blind() {
  /bin/bash "${REPO_ROOT}/experiments/comsol_gradcheck_2d/reproduce.sh" \
    --mode blind \
    --live \
    --ckpt-dir "${STAGED_ASSETS}/comsol_gradcheck_2d" \
    --out-dir "${OUT_DIR}/comsol_gradcheck_2d" \
    --python "${PYTHON_BIN}" \
    --skip-build
}

do_suite2_comsol() {
  "${PYTHON_BIN}" -B -m experiments.comsol_gradcheck_2d.run_comsol \
    --cavity 3lobe \
    --out-dir "${OUT_DIR}/comsol_gradcheck_2d/comsol_3lobe" \
    --comsol-bin "${DETECTED_COMSOL}" \
    --threads "${COMSOL_THREADS}"
  "${PYTHON_BIN}" -B -m experiments.comsol_gradcheck_2d.run_comsol \
    --cavity 4lobe \
    --out-dir "${OUT_DIR}/comsol_gradcheck_2d/comsol_4lobe" \
    --comsol-bin "${DETECTED_COMSOL}" \
    --threads "${COMSOL_THREADS}"
}

# =============================================================================
# STAGE 3: SUITE 3 — pdebench_darcy (Sec. 5.2, Fig. 7, App. E.1, Tabs. 7-8)
# =============================================================================

do_suite3_full() {
  local cmd=(
    /bin/bash "${REPO_ROOT}/experiments/pdebench_darcy/reproduce.sh"
    --mode full
    --assets-dir "${STAGED_ASSETS}/pdebench_darcy"
    --out-dir "${OUT_DIR}/pdebench_darcy"
    --python "${PYTHON_BIN}"
    --backend metal
  )
  if [[ "${RESUME}" -eq 1 ]]; then
    cmd+=(--resume)
  fi
  "${cmd[@]}"
}

# =============================================================================
# STAGE 4: SUITE 4 — v100_heatsink_3d (Sec. 5.4, Fig. 9, Fig. 13, Tab. 9 + COMSOL)
# =============================================================================

do_suite4_fins() {
  /bin/bash "${REPO_ROOT}/experiments/v100_heatsink_3d/reproduce.sh" \
    --mode fins \
    --out-dir "${OUT_DIR}/v100_heatsink_3d/designs" \
    --python "${PYTHON_BIN}" \
    --backend metal
}

do_suite4_pins() {
  /bin/bash "${REPO_ROOT}/experiments/v100_heatsink_3d/reproduce.sh" \
    --mode pins \
    --out-dir "${OUT_DIR}/v100_heatsink_3d/designs" \
    --python "${PYTHON_BIN}" \
    --backend metal \
    --skip-build
}

do_suite4_comsol() {
  local designs_dir="${OUT_DIR}/v100_heatsink_3d/designs"
  local comsol_dir="${OUT_DIR}/v100_heatsink_3d/comsol"
  local bundle_dir="${OUT_DIR}/v100_heatsink_3d/bundle"
  mkdir -p "${comsol_dir}" "${bundle_dir}"

  if [[ -n "${DETECTED_COMSOL}" ]]; then
    "${PYTHON_BIN}" -B -m experiments.v100_heatsink_3d.verify_comsol \
      --kind fin --name drwalk_15fin_final \
      --data-dir "${designs_dir}" --out-dir "${comsol_dir}" --generate
    "${PYTHON_BIN}" -B -m experiments.v100_heatsink_3d.verify_comsol \
      --kind pin --name drwalk_15x15pin_final \
      --data-dir "${designs_dir}" --out-dir "${comsol_dir}" --generate

    (
      cd "${comsol_dir}"
      mkdir -p .prefs .tmp
      "${DETECTED_COMSOL}" -prefsdir "${comsol_dir}/.prefs" -tmpdir "${comsol_dir}/.tmp" \
        compile VerifyDRWalk_drwalk_15fin_final.java
      "${DETECTED_COMSOL}" -prefsdir "${comsol_dir}/.prefs" -tmpdir "${comsol_dir}/.tmp" \
        -np "${COMSOL_THREADS}" batch -inputfile VerifyDRWalk_drwalk_15fin_final.class -nosave \
        > "${comsol_dir}/comsol_fins.log" 2>&1
      "${DETECTED_COMSOL}" -prefsdir "${comsol_dir}/.prefs" -tmpdir "${comsol_dir}/.tmp" \
        compile VerifyDRWalk_drwalk_15x15pin_final.java
      "${DETECTED_COMSOL}" -prefsdir "${comsol_dir}/.prefs" -tmpdir "${comsol_dir}/.tmp" \
        -np "${COMSOL_THREADS}" batch -inputfile VerifyDRWalk_drwalk_15x15pin_final.class -nosave \
        > "${comsol_dir}/comsol_pins.log" 2>&1
    )

    "${PYTHON_BIN}" -B -m experiments.v100_heatsink_3d.verify_comsol \
      --kind fin --name drwalk_15fin_final \
      --data-dir "${designs_dir}" --out-dir "${comsol_dir}" \
      --parse "${comsol_dir}/comsol_fins.log"
    "${PYTHON_BIN}" -B -m experiments.v100_heatsink_3d.verify_comsol \
      --kind pin --name drwalk_15x15pin_final \
      --data-dir "${designs_dir}" --out-dir "${comsol_dir}" \
      --parse "${comsol_dir}/comsol_pins.log"

    "${PYTHON_BIN}" -B -m experiments.v100_heatsink_3d.verify_comsol \
      --merge-bundle "${bundle_dir}" \
      --designs-dir "${designs_dir}" \
      --comsol-dir "${comsol_dir}"
  else
    echo "[V100] COMSOL skipped/unavailable: assembling bundle with freshly optimized designs + locked COMSOL grids."
    "${PYTHON_BIN}" -B -m experiments.v100_heatsink_3d.verify_comsol \
      --merge-bundle "${bundle_dir}" \
      --designs-dir "${designs_dir}" \
      --comsol-dir "${comsol_dir}" \
      --fallback-locked-comsol
  fi
}

do_suite4_parity_and_render() {
  local bundle_dir="${OUT_DIR}/v100_heatsink_3d/bundle"
  local tiles_dir="${OUT_DIR}/v100_heatsink_3d/render_tiles"
  local figs_dir="${OUT_DIR}/v100_heatsink_3d/figures"

  "${PYTHON_BIN}" -B -m experiments.v100_heatsink_3d.eval_parity \
    --data-dir "${bundle_dir}" \
    --walks 2048 \
    --backend metal \
    --out "${OUT_DIR}/v100_heatsink_3d/metal2048_parity.json"

  "${PYTHON_BIN}" -B -m experiments.v100_heatsink_3d.render_copper_tiles \
    --data-dir "${bundle_dir}" \
    --out-dir "${tiles_dir}" \
    --spp 64

  "${PYTHON_BIN}" -B -m experiments.v100_heatsink_3d.render_figures \
    --data-dir "${bundle_dir}" \
    --tiles-dir "${tiles_dir}" \
    --out-dir "${figs_dir}"
}

# =============================================================================
# STAGE 5: SUITE 5 — spot_cow_and_baselines (App. D.3-D.4, Figs. 11-12, Tabs. 5-6)
# =============================================================================

do_suite5_spot_robin() {
  local sr_dir="${OUT_DIR}/spot_cow_and_baselines/spot_robin"
  local figs_dir="${OUT_DIR}/spot_cow_and_baselines/figures"
  make -C "${REPO_ROOT}/experiments/spot_cow_and_baselines/spot_robin/metal" all

  "${PYTHON_BIN}" -B -m experiments.spot_cow_and_baselines.spot_robin.run_spot_robin \
    --stage all --budget 360 --ceiling-budget 360 --backend metal --out-dir "${sr_dir}"

  "${PYTHON_BIN}" -B -m experiments.spot_cow_and_baselines.spot_robin.export_slices \
    --metrics "${sr_dir}/metrics.json" \
    --mesh-dir "${sr_dir}/meshes" \
    --out "${sr_dir}/xz_slices.npz" \
    --backend metal

  "${PYTHON_BIN}" -B -m experiments.spot_cow_and_baselines.spot_robin.render_tiles \
    --all \
    --metrics "${sr_dir}/metrics.json" \
    --mesh-dir "${sr_dir}/meshes" \
    --box-fields "${sr_dir}/box_fields.npz" \
    --out-dir "${sr_dir}/tiles" \
    --size 720 --spp 81

  "${PYTHON_BIN}" -B -m experiments.spot_cow_and_baselines.spot_robin.render_spot_cow \
    --data-dir "${sr_dir}" \
    --out-dir "${figs_dir}" \
    --no-verify-locked
}

do_suite5_track1() {
  local t1_dir="${OUT_DIR}/spot_cow_and_baselines/track1_diffwos"
  make -C "${REPO_ROOT}/experiments/spot_cow_and_baselines/baselines/track1_diffwos/metal" all

  "${PYTHON_BIN}" -B -m experiments.spot_cow_and_baselines.baselines.track1_diffwos.run_spot_sculpt \
    --mode full --budget 600 --blind-walks 131072 --backend metal --out-dir "${t1_dir}"
}

do_suite5_track2() {
  local t2_dir="${OUT_DIR}/spot_cow_and_baselines/track2_dwost_fish"
  mkdir -p "${t2_dir}"
  make -C "${REPO_ROOT}/experiments/spot_cow_and_baselines/baselines/track2_dwost_fish/cpp" all

  "${PYTHON_BIN}" -B -m experiments.spot_cow_and_baselines.baselines.track2_dwost_fish.run_fd_audit \
    --reps 32 --out "${t2_dir}/track2_fish_fd_audit.json"

  "${PYTHON_BIN}" -B -m experiments.spot_cow_and_baselines.baselines.track2_dwost_fish.run_track2_opt \
    --out "${t2_dir}/track2_fish_opt.json"
}

do_suite5_render_fig12() {
  local t1_dir="${OUT_DIR}/spot_cow_and_baselines/track1_diffwos"
  local t2_dir="${OUT_DIR}/spot_cow_and_baselines/track2_dwost_fish"
  local figs_dir="${OUT_DIR}/spot_cow_and_baselines/figures"

  "${PYTHON_BIN}" -B -m experiments.spot_cow_and_baselines.baselines.render_baselines \
    --t1-json "${t1_dir}/spot_sculpt_results.json" \
    --t2-audit-json "${t2_dir}/track2_fish_fd_audit.json" \
    --t2-opt-json "${t2_dir}/track2_fish_opt.json" \
    --tiles-dir "${t1_dir}/tiles" \
    --out-dir "${figs_dir}" \
    --re-render --spp 64
}

# =============================================================================
# STAGE 6: SUITE 6 — ktc2023_eit (App. E.3, Fig. 14, Tab. 10)
# =============================================================================

do_suite6_full() {
  /bin/bash "${REPO_ROOT}/experiments/ktc2023_eit/reproduce.sh" \
    --mode full \
    --data-dir "${STAGED_ASSETS}/ktc2023_eit" \
    --out-dir "${OUT_DIR}/ktc2023_eit" \
    --python "${PYTHON_BIN}"
}

# =============================================================================
# STAGE 7: METHOD SCHEMATICS — paper_schematics (Figs. 2a, 2b, 3, 4a, 4b, 5a, 5b)
# =============================================================================

do_schematics() {
  "${PYTHON_BIN}" -B -m paper_schematics.render_all \
    --out-dir "${OUT_DIR}/schematics" \
    --png
}

# =============================================================================
# STAGE 8: UNIFIED FIGURE GALLERY & FINAL PAPER-PARITY AUDIT
# =============================================================================

do_final_audit() {
  collect_figures
  "${PYTHON_BIN}" -B "${REPO_ROOT}/scripts/audit_paper_parity.py" \
    --out-dir "${OUT_DIR}" \
    --timings "${TIMINGS_JSON}"
}

# =============================================================================
# MAIN ORCHESTRATION
# =============================================================================

validate_only_csv

DETECTED_COMSOL=""
if [[ "${SKIP_COMSOL}" -eq 0 ]]; then
  if DETECTED_COMSOL="$(detect_comsol)"; then
    :
  else
    DETECTED_COMSOL=""
  fi
fi

echo "================================================================================"
echo "DR.Walk Full 6-Suite Reproduction & Paper-Parity Commander"
echo "================================================================================"
echo "  Repo Root    : ${REPO_ROOT}"
echo "  Output Dir   : ${OUT_DIR}"
echo "  Assets Root  : ${ASSETS_ROOT:-<none — using pre-staged or manifest>}"
echo "  Python Bin   : ${PYTHON_BIN}"
if [[ "${SKIP_COMSOL}" -eq 1 ]]; then
  echo "  COMSOL 6.2   : SKIPPED (--skip-comsol)"
elif [[ -n "${DETECTED_COMSOL}" ]]; then
  echo "  COMSOL 6.2   : ${DETECTED_COMSOL} (threads=${COMSOL_THREADS})"
else
  echo "  COMSOL 6.2   : NOT DETECTED (will skip COMSOL 2D recompute & use locked Suite 4 grids)"
fi
echo "  Stages       : ${ONLY_CSV:-ALL (${ALL_STAGES})}"
echo "  Resume Mode  : ${RESUME}"
echo "  Dry-Run Mode : ${DRY_RUN}"
echo "  Caffeinated  : ${DRWALK_CAFFEINATED:-0}"
echo "================================================================================"

if [[ "${DRY_RUN}" -eq 1 ]]; then
  echo ""
  echo "Execution Plan (sequential, zero GPU contention, zero neural prior retraining):"
fi

if stage_selected "assets"; then
  run_substage "assets_stage_verify" "Link & SHA-256-verify all 16 locked checkpoints/datasets (zero retraining)" do_assets
fi

if stage_selected "suite1"; then
  run_substage "suite1_bench360"  "Suite 1: 6-method 360 s sculpting + blind raw4k audit + Fig. 1 & Fig. 8b" do_suite1_bench360
  run_substage "suite1_bench720"  "Suite 1: 3-method 720 s sculpting + blind raw4k audit (App. D.2, Tab. 4)" do_suite1_bench720
  run_substage "suite1_ablation"  "Suite 1: 16-repeat 9-arm dual-channel split ablation (App. D.1, Tab. 3)" do_suite1_ablation
  run_substage "suite1_curvature" "Suite 1: Analytic shell + 8-shape Dirichlet curvature FD audit (App. D.1)" do_suite1_curvature
  run_substage "suite1_pscaling"  "Suite 1: 3D Mode-B p-scaling p=126..7686 + fresh Fig. 8c render" do_suite1_pscaling
  run_incremental_audit
fi

if stage_selected "suite2"; then
  run_substage "suite2_eval"  "Suite 2: 16-seed 3-lobe eval + EWC timing + verify + fresh Fig. 6a-b" do_suite2_eval
  run_substage "suite2_blind" "Suite 2: Blind 4-lobe verification + live 16-seed 4-lobe eval" do_suite2_blind
  if [[ -n "${DETECTED_COMSOL}" ]]; then
    run_substage "suite2_comsol" "Suite 2: Independent COMSOL 6.2 P4-FEM 61-solve recompute (3-lobe & 4-lobe)" do_suite2_comsol
  else
    echo "  [NOTE       ] suite2_comsol skipped (COMSOL unavailable or --skip-comsol)"
  fi
  run_incremental_audit
fi

if stage_selected "suite3"; then
  run_substage "suite3_full" "Suite 3: Full 32-design PDEBench 2D Darcy B1 + B2 + HINTS + fresh Fig. 7a-c" do_suite3_full
  run_incremental_audit
fi

if stage_selected "suite4"; then
  run_substage "suite4_fins" "Suite 4: Full 52-step 3D Moving-Robin 15-fin V100 optimization" do_suite4_fins
  run_substage "suite4_pins" "Suite 4: Full 40-step 3D Moving-Robin 15x15-pin V100 optimization" do_suite4_pins
  if [[ -n "${DETECTED_COMSOL}" ]]; then
    run_substage "suite4_comsol" "Suite 4: Independent COMSOL 6.2 P2-FEM CAD verify (15-fin & 15x15-pin) + bundle" do_suite4_comsol
  else
    run_substage "suite4_comsol" "Suite 4: Assemble bundle (fresh designs + locked COMSOL fallback)" do_suite4_comsol
  fi
  run_substage "suite4_parity_render" "Suite 4: 2048-walk Metal-vs-COMSOL parity + Mitsuba copper tiles + Figs. 9 & 13" do_suite4_parity_and_render
  run_incremental_audit
fi

if stage_selected "suite5"; then
  run_substage "suite5_spot_robin"   "Suite 5: Spot Cow Robin 360s+360s ceiling + slices + tiles + fresh Fig. 11a-b" do_suite5_spot_robin
  run_substage "suite5_track1"       "Suite 5: Track 1 DiffWoS 3-method 600s + 131k-walk blind eval (Tab. 6)" do_suite5_track1
  run_substage "suite5_track2"       "Suite 5: Track 2 DWoSt Fish K=32 FD audit + 3-DOF & 21-DOF opt (Tab. 6)" do_suite5_track2
  run_substage "suite5_render_fig12" "Suite 5: Fresh Fig. 12 render from fresh Track 1 + Track 2 JSONs & tiles" do_suite5_render_fig12
  run_incremental_audit
fi

if stage_selected "suite6"; then
  run_substage "suite6_full" "Suite 6: Full real-lab KTC 2023 saline-tank EIT benchmark + fresh Fig. 14" do_suite6_full
  run_incremental_audit
fi

if stage_selected "schematics"; then
  run_substage "schematics_all" "Schematics: Render all 7 vector method PDFs (Figs. 2a-5b) + PNG previews" do_schematics
  run_incremental_audit
fi

if stage_selected "audit"; then
  run_substage "final_paper_parity_audit" "Collect 22 PDFs into figures/ + write PAPER_PARITY_REPORT.md & JSON" do_final_audit
fi

if [[ "${DRY_RUN}" -eq 1 ]]; then
  echo ""
  echo "[Dry-Run] Complete. No GPU or COMSOL workloads were executed."
  echo "[Dry-Run] Expected outputs when executed live:"
  echo "  - Figures gallery : ${FIGURES_DIR}/ (22 vector PDFs + PNG previews)"
  echo "  - Parity report   : ${OUT_DIR}/PAPER_PARITY_REPORT.md"
  echo "  - Parity JSON     : ${OUT_DIR}/paper_parity_report.json"
  echo "  - Stage timings   : ${TIMINGS_JSON}"
  echo "  - Stage logs      : ${LOG_DIR}/"
else
  echo ""
  echo "================================================================================"
  echo "ALL SELECTED STAGES COMPLETED SUCCESSFULLY."
  echo "  Parity Report : ${OUT_DIR}/PAPER_PARITY_REPORT.md"
  echo "  Parity JSON   : ${OUT_DIR}/paper_parity_report.json"
  echo "  Figures Dir   : ${FIGURES_DIR}/"
  echo "  Timings JSON  : ${TIMINGS_JSON}"
  echo "================================================================================"
fi
