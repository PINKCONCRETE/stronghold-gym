#!/usr/bin/env bash
# Turnkey 4x NVIDIA B20Z DDP PPO launcher with Async VecEnv, Multi-Env Mixture & Full-vs-Blind Ablation.
#
# Examples:
#   # Recommended 100M Dense (sweet spot for 122-token RL) running 2+2 parallel Full & Blind ablations:
#   bash scripts/train_b20z_ablation.sh --preset large_120m --visibility both --parallel --multi-env --timesteps 15000000
#
#   # 568M Dense (xl_600m) 2+2 parallel multi-env ablation:
#   bash scripts/train_b20z_ablation.sh --preset xl_600m --visibility both --parallel --multi-env --timesteps 12000000
#
#   # Sequential 4-GPU curriculum run:
#   bash scripts/train_b20z_ablation.sh --preset large_120m --visibility both --curriculum --timesteps 20000000

set -euo pipefail

PRESET="large_120m"
VISIBILITY="both"
TIMESTEPS="4500000"
NUM_ENVS_PER_GPU="14"
NUM_STEPS="256"
MINIBATCH="1024"
UPDATE_EPOCHS="4"
LR="1e-4"
TARGET_KL="0.02"
DEADLINE_HOURS="6.0"
TARGET_ULT_WIN="0.75"
LOADOUT_PRESET="meta_v3_1_1"
DIY_PRESET="meta_v3_1_1"
GPUS="4"
START_STAGE="0"
GRAD_CKPT=""
COMPILE_FLAG="--compile"
OVERLAP_FLAG="--overlap-rollout"
SCHEDULE_FLAG="--multi-env"
PARALLEL_ABLATION="0"
RUN_ROOT="runs/b20z"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --preset) PRESET="$2"; shift 2 ;;
    --visibility) VISIBILITY="$2"; shift 2 ;;
    --timesteps) TIMESTEPS="$2"; shift 2 ;;
    --envs-per-gpu) NUM_ENVS_PER_GPU="$2"; shift 2 ;;
    --num-steps) NUM_STEPS="$2"; shift 2 ;;
    --minibatch) MINIBATCH="$2"; shift 2 ;;
    --update-epochs) UPDATE_EPOCHS="$2"; shift 2 ;;
    --lr) LR="$2"; shift 2 ;;
    --target-kl) TARGET_KL="$2"; shift 2 ;;
    --deadline-hours) DEADLINE_HOURS="$2"; shift 2 ;;
    --target-ultimate-win-rate) TARGET_ULT_WIN="$2"; shift 2 ;;
    --loadout-preset) LOADOUT_PRESET="$2"; shift 2 ;;
    --diy-preset) DIY_PRESET="$2"; shift 2 ;;
    --gpus) GPUS="$2"; shift 2 ;;
    --start-stage) START_STAGE="$2"; shift 2 ;;
    --grad-checkpoint) GRAD_CKPT="--grad-checkpoint"; shift 1 ;;
    --compile) COMPILE_FLAG="--compile"; shift 1 ;;
    --no-compile) COMPILE_FLAG=""; shift 1 ;;
    --overlap-rollout) OVERLAP_FLAG="--overlap-rollout"; shift 1 ;;
    --no-overlap-rollout) OVERLAP_FLAG=""; shift 1 ;;
    --multi-env) SCHEDULE_FLAG="--multi-env"; shift 1 ;;
    --curriculum) SCHEDULE_FLAG="--curriculum --curriculum-start ${START_STAGE}"; shift 1 ;;
    --parallel) PARALLEL_ABLATION="1"; shift 1 ;;
    --run-root) RUN_ROOT="$2"; shift 2 ;;
    *) echo "Unknown arg: $1" >&2; exit 2 ;;
  esac
done

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NCCL_DEBUG=WARN
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

run_variant() {
  local vis="$1"
  local gpu_count="$2"
  local master_port="$3"
  local cuda_devs="$4"
  local tag="${PRESET}_${vis}"
  local ckpt_dir="${RUN_ROOT}/${tag}/checkpoints"
  local tb_dir="${RUN_ROOT}/tb/${tag}"

  echo "=================================================================="
  echo "Launching B20Z DDP PPO | preset=${PRESET} | visibility=${vis} | CUDA=${cuda_devs}"
  echo "  GPUs=${gpu_count} | envs/gpu=${NUM_ENVS_PER_GPU} (total=$((gpu_count * NUM_ENVS_PER_GPU)) async Node workers)"
  echo "  Schedule:   ${SCHEDULE_FLAG}"
  echo "  Objective:  Zero Leak Penalty | Victory (+6.0) #1 > Boss Share MVP #2"
  echo "  Checkpoints: ${ckpt_dir} | TensorBoard: ${tb_dir}"
  echo "=================================================================="

  CUDA_VISIBLE_DEVICES="${cuda_devs}" uv run torchrun \
    --standalone \
    --nproc_per_node="${gpu_count}" \
    --master_port="${master_port}" \
    -m ash_rl.train \
    --game-version act3autochess@V3_1_1 \
    --model-preset "${PRESET}" \
    --teammates mixed \
    --teammate-visibility "${vis}" \
    --loadout-preset "${LOADOUT_PRESET}" \
    --diy-preset "${DIY_PRESET}" \
    ${SCHEDULE_FLAG} \
    --boss-fps 20 \
    --boss-jitter \
    --total-timesteps "${TIMESTEPS}" \
    --num-envs "${NUM_ENVS_PER_GPU}" \
    --num-steps "${NUM_STEPS}" \
    --update-epochs "${UPDATE_EPOCHS}" \
    --minibatch-size "${MINIBATCH}" \
    --lr "${LR}" \
    --target-kl "${TARGET_KL}" \
    --deadline-hours "${DEADLINE_HOURS}" \
    --target-ultimate-win-rate "${TARGET_ULT_WIN}" \
    --victory-bonus 6.0 \
    --defeat-boss-progress-weight 1.5 \
    --boss-share-weight 4.0 \
    --lp-loss-penalty 0.0 \
    --perfect-round-bonus 0.0 \
    --round-clear-bonus 0.16 \
    --save-every-updates 50 \
    --checkpoint-dir "${ckpt_dir}" \
    --tb-dir "${tb_dir}" \
    ${GRAD_CKPT} \
    ${COMPILE_FLAG} \
    ${OVERLAP_FLAG}
}

if [[ "$VISIBILITY" == "both" && "$PARALLEL_ABLATION" == "1" ]]; then
  half_gpus=$((GPUS / 2))
  if [[ "$half_gpus" -lt 1 ]]; then half_gpus=1; fi
  mkdir -p "${RUN_ROOT}"
  run_variant "full" "${half_gpus}" "29501" "0,1" > "${RUN_ROOT}/train-full.log" 2>&1 &
  pid_full=$!
  run_variant "blind" "${half_gpus}" "29502" "2,3" > "${RUN_ROOT}/train-blind.log" 2>&1 &
  pid_blind=$!
  wait "$pid_full"
  wait "$pid_blind"
elif [[ "$VISIBILITY" == "both" ]]; then
  run_variant "full" "${GPUS}" "29501" "0,1,2,3"
  run_variant "blind" "${GPUS}" "29501" "0,1,2,3"
else
  run_variant "$VISIBILITY" "${GPUS}" "29501" "0,1,2,3"
fi

echo "All runs finished. View side-by-side Full vs Blind curves with:"
echo "  uv run tensorboard --logdir ${RUN_ROOT}/tb --bind_all"
