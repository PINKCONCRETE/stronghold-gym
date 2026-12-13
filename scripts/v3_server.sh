#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"

case "${1:-probe}" in
  setup)
    git submodule update --init --recursive
    uv sync --frozen --extra sim --extra data --extra dev --extra rl
    npm ci --prefix third_party/stronghold-protocol --omit=dev --ignore-scripts
    uv run --no-sync python scripts/v7/install_native.py
    ;;
  probe)
    uv run --no-sync python -m ash_rl.diagnostics
    lscpu
    free -h
    for path in /sys/fs/cgroup/cpu.max /sys/fs/cgroup/memory.max /sys/fs/cgroup/cpuset.cpus.effective; do
      if [[ -r "$path" ]]; then echo "$path $(cat "$path")"; fi
    done
    if command -v nvidia-smi >/dev/null; then
      nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv
      nvidia-smi topo -m
    fi
    ;;
  verify)
    cargo test --locked
    uv run --no-sync python -c 'import ash_battle_batch'
    uv run --no-sync pytest tests/test_native_battle_batch.py tests/test_competitive_v3.py tests/test_stronghold_bench.py
    ;;
  train) shift; exec uv run --no-sync python -m ash_rl.competitive_ppo "$@" ;;
  eval) shift; exec uv run --no-sync python -m ash_rl.competitive_eval "$@" ;;
  scan) shift; exec uv run --no-sync python scripts/scan_competitive.py "$@" ;;
  *) echo 'Usage: bash scripts/v3_server.sh {setup|probe|verify|train|eval|scan}' >&2; exit 2 ;;
esac
