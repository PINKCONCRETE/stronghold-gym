#!/usr/bin/env bash
# Turnkey 4x B20Z Launcher for Neural Battle Surrogate (v4 Milestone 1).
#
# Stage 1 (CPU-only, GPU 2 stays keeping_alive!):
#   Parallel harvest of clean + tactically perturbed Battle.js samples.
# Stage 2 (4x B20Z DDP BF16 + torch.compile):
#   Train BOTH accurate_35m and fast_8m BattleSurrogateNet with paired sensitivity eval.

set -euo pipefail

RUN_ROOT="runs/b20z_surrogate_v4"
TARGET_SAMPLES="400000"
COLLECT_WORKERS="48"
PERTURB_PER_ROUND="1"
BOT_REHEARSAL="1"
EPOCHS="30"
BATCH_SIZE="1024"
LR="4e-4"
GPUS="4"
PRESETS="accurate_35m,fast_8m"
SKIP_COLLECT="0"
SKIP_TRAIN="0"
DATA_DIR=""
COMPILE_FLAG="--compile"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --run-root) RUN_ROOT="$2"; shift 2 ;;
    --target-samples) TARGET_SAMPLES="$2"; shift 2 ;;
    --workers) COLLECT_WORKERS="$2"; shift 2 ;;
    --perturb-per-round) PERTURB_PER_ROUND="$2"; shift 2 ;;
    --bot-rehearsal) BOT_REHEARSAL="$2"; shift 2 ;;
    --epochs) EPOCHS="$2"; shift 2 ;;
    --batch-size) BATCH_SIZE="$2"; shift 2 ;;
    --lr) LR="$2"; shift 2 ;;
    --gpus) GPUS="$2"; shift 2 ;;
    --presets) PRESETS="$2"; shift 2 ;;
    --data-dir) DATA_DIR="$2"; shift 2 ;;
    --skip-collect) SKIP_COLLECT="1"; shift 1 ;;
    --skip-train) SKIP_TRAIN="1"; shift 1 ;;
    --compile) COMPILE_FLAG="--compile"; shift 1 ;;
    --no-compile) COMPILE_FLAG=""; shift 1 ;;
    *) echo "Unknown arg: $1" >&2; exit 2 ;;
  esac
done

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NCCL_DEBUG=WARN
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

if [[ -z "$DATA_DIR" ]]; then
  DATA_DIR="${RUN_ROOT}/surrogate_data"
fi
mkdir -p "${RUN_ROOT}"

if [[ "$SKIP_COLLECT" != "1" ]]; then
  echo "=================================================================="
  echo "Stage 1: Parallel Battle Surrogate Collection (${TARGET_SAMPLES} samples, ${COLLECT_WORKERS} workers)"
  echo "  out=${DATA_DIR} | perturb_per_round=${PERTURB_PER_ROUND} | bot_rehearsal=${BOT_REHEARSAL}"
  echo "=================================================================="
  uv run ash-surrogate-collect \
    --out-dir "${DATA_DIR}" \
    --target-samples "${TARGET_SAMPLES}" \
    --num-workers "${COLLECT_WORKERS}" \
    --loadout-preset meta_v3_1_1 \
    --diy-preset none \
    --bot-rehearsal "${BOT_REHEARSAL}" \
    --perturb-per-round "${PERTURB_PER_ROUND}"
fi

if [[ "$SKIP_TRAIN" != "1" ]]; then
  IFS=',' read -ra PRESET_ARR <<< "$PRESETS"
  for preset in "${PRESET_ARR[@]}"; do
    ckpt_dir="${RUN_ROOT}/${preset}"
    echo "=================================================================="
    echo "Stage 2: 4-GPU DDP Battle Surrogate Training | preset=${preset} | epochs=${EPOCHS}"
    echo "  data=${DATA_DIR} | ckpt=${ckpt_dir} | batch/gpu=${BATCH_SIZE} | lr=${LR}"
    echo "=================================================================="
    uv run torchrun \
      --standalone \
      --nproc_per_node="${GPUS}" \
      --master_port="29701" \
      -m ash_rl.surrogate \
      --data-dir "${DATA_DIR}" \
      --checkpoint-dir "${ckpt_dir}" \
      --preset "${preset}" \
      --epochs "${EPOCHS}" \
      --batch-size "${BATCH_SIZE}" \
      --lr "${LR}" \
      ${COMPILE_FLAG}
  done
fi

echo "Battle Surrogate pipeline finished: ${RUN_ROOT}"
