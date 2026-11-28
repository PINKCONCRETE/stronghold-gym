#!/usr/bin/env bash
# Turnkey 4x NVIDIA B20Z DDP PPO launcher with Zero-Prior Curriculum & Full-vs-Blind Ablation.
#
# Examples:
#   # Recommended 4B Sparse MoE (~4.1B total / ~630M active) running BOTH full & blind ablations:
#   bash scripts/train_b20z_ablation.sh --preset moe_4b --visibility both --timesteps 20000000
#
#   # 4B Dense BF16 with gradient checkpointing (full visibility only):
#   bash scripts/train_b20z_ablation.sh --preset dense_4b --visibility full --grad-checkpoint
#
#   # Fast 120M dense sanity benchmark before scaling to 4B:
#   bash scripts/train_b20z_ablation.sh --preset large_120m --visibility both --timesteps 5000000

set -euo pipefail

PRESET="moe_4b"
VISIBILITY="both"
TIMESTEPS="20000000"
NUM_ENVS_PER_GPU="16"
NUM_STEPS="128"
MINIBATCH="256"
LR="1.5e-4"
GPUS="4"
START_STAGE="0"
GRAD_CKPT=""
RUN_ROOT="runs/b20z"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --preset) PRESET="$2"; shift 2 ;;
    --visibility) VISIBILITY="$2"; shift 2 ;;
    --timesteps) TIMESTEPS="$2"; shift 2 ;;
    --envs-per-gpu) NUM_ENVS_PER_GPU="$2"; shift 2 ;;
    --num-steps) NUM_STEPS="$2"; shift 2 ;;
    --minibatch) MINIBATCH="$2"; shift 2 ;;
    --lr) LR="$2"; shift 2 ;;
    --gpus) GPUS="$2"; shift 2 ;;
    --start-stage) START_STAGE="$2"; shift 2 ;;
    --grad-checkpoint) GRAD_CKPT="--grad-checkpoint"; shift 1 ;;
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
  local tag="${PRESET}_${vis}"
  local ckpt_dir="${RUN_ROOT}/${tag}/checkpoints"
  local tb_dir="${RUN_ROOT}/tb/${tag}"

  echo "=================================================================="
  echo "Launching 4x B20Z DDP PPO | preset=${PRESET} | visibility=${vis}"
  echo "  GPUs=${GPUS} | envs/gpu=${NUM_ENVS_PER_GPU} (total=$((GPUS * NUM_ENVS_PER_GPU)) Node workers)"
  echo "  Curriculum: Stage ${START_STAGE} (solo_rapid -> standard -> hazard -> extreme -> ultimate)"
  echo "  Objective:  Victory-Gated Zero-Sum Boss DPS Share MVP"
  echo "  Checkpoints: ${ckpt_dir} | TensorBoard: ${tb_dir}"
  echo "=================================================================="

  uv run torchrun --standalone --nproc_per_node="${GPUS}" \
    -m ash_rl.train \
    --game-version act3autochess@V3_1 \
    --model-preset "${PRESET}" \
    --teammates mixed \
    --teammate-visibility "${vis}" \
    --curriculum \
    --curriculum-start "${START_STAGE}" \
    --boss-fps 20 \
    --boss-jitter \
    --total-timesteps "${TIMESTEPS}" \
    --num-envs "${NUM_ENVS_PER_GPU}" \
    --num-steps "${NUM_STEPS}" \
    --minibatch-size "${MINIBATCH}" \
    --lr "${LR}" \
    --victory-bonus 2.0 \
    --boss-share-weight 4.0 \
    --save-every-updates 25 \
    --checkpoint-dir "${ckpt_dir}" \
    --tb-dir "${tb_dir}" \
    ${GRAD_CKPT}
}

if [[ "$VISIBILITY" == "both" ]]; then
  run_variant "full"
  run_variant "blind"
else
  run_variant "$VISIBILITY"
fi

echo "All runs finished. View side-by-side Full vs Blind curves with:"
echo "  uv run tensorboard --logdir ${RUN_ROOT}/tb --bind_all"
