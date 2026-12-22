#!/usr/bin/env bash
set -euo pipefail

SUITE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SUITE_DIR}/../.." && pwd)"
PYTHON="${PYTHON:-python3}"
BACKEND="${BACKEND:-metal}"
MODE="smoke"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --mode)
      MODE="${2:?missing value for --mode}"
      shift 2
      ;;
    --backend)
      BACKEND="${2:?missing value for --backend}"
      shift 2
      ;;
    -h|--help)
      echo "Usage: $0 [--mode smoke|spot-robin|track1|track2|render] [--backend metal|cpu]"
      exit 0
      ;;
    *)
      echo "Unknown argument: $1" >&2
      exit 2
      ;;
  esac
done

export PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export PYTHONDONTWRITEBYTECODE=1

build_native() {
  make -C "${SUITE_DIR}/spot_robin/metal" all
  make -C "${SUITE_DIR}/baselines/track1_diffwos/metal" all
  make -C "${SUITE_DIR}/baselines/track2_dwost_fish/cpp" all
}

case "${MODE}" in
  smoke)
    build_native
    "${PYTHON}" -B -m experiments.spot_cow_and_baselines.spot_robin.run_spot_robin \
      --stage smoke --smoke-steps 2 --backend "${BACKEND}"
    "${PYTHON}" -B -m experiments.spot_cow_and_baselines.baselines.track1_diffwos.run_spot_sculpt \
      --mode smoke --backend "${BACKEND}"
    "${PYTHON}" -B -m experiments.spot_cow_and_baselines.baselines.track2_dwost_fish.run_track2_opt \
      --smoke
    ;;
  spot-robin)
    build_native
    "${PYTHON}" -B -m experiments.spot_cow_and_baselines.spot_robin.run_spot_robin \
      --stage all --budget 360 --ceiling-budget 360 --backend "${BACKEND}"
    ;;
  track1)
    build_native
    "${PYTHON}" -B -m experiments.spot_cow_and_baselines.baselines.track1_diffwos.run_spot_sculpt \
      --mode full --budget 600 --backend "${BACKEND}"
    ;;
  track2)
    make -C "${SUITE_DIR}/baselines/track2_dwost_fish/cpp" all
    "${PYTHON}" -B -m experiments.spot_cow_and_baselines.baselines.track2_dwost_fish.run_fd_audit
    "${PYTHON}" -B -m experiments.spot_cow_and_baselines.baselines.track2_dwost_fish.run_track2_opt
    ;;
  render)
    "${PYTHON}" -B -m experiments.spot_cow_and_baselines.spot_robin.render_spot_cow
    "${PYTHON}" -B -m experiments.spot_cow_and_baselines.baselines.render_baselines
    ;;
  *)
    echo "Unsupported --mode '${MODE}'. Expected: smoke | spot-robin | track1 | track2 | render" >&2
    exit 2
    ;;
esac
