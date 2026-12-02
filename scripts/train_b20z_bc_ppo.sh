#!/usr/bin/env bash
# Turnkey 4x B20Z v3 Pipeline:
#   Stage 1: Parallel Filtered BC Expert Collection from upstream bot.js (56 CPU cores, ~5-10 min)
#   Stage 2: Pure-GPU DDP BC + Dual-Head Critic Joint Pretraining (4x B20Z, ~3-5 min, >90% GPU)
#   Stage 3: Overlapped Async Actor-Learner PPO Fine-Tuning with Critic Warmup, Annealed BC KL
#            Anchor, and Strictly Non-Negative Rewards (zero stalling arbitrage!)
#
# Example (2+2 parallel Full vs Blind ablation on 4x B20Z):
#   bash scripts/train_b20z_bc_ppo.sh \
#     --preset large_120m --visibility both --parallel \
#     --bc-samples 300000 --bc-epochs 12 --timesteps 4500000 \
#     --run-root /workspace/wdh_ws/stronghold-runs/20261129-v3-bc-ppo/b20z

set -euo pipefail

PRESET="large_120m"
VISIBILITY="both"
PARALLEL_ABLATION="1"
GPUS="4"
RUN_ROOT="runs/b20z_bc_ppo"

# Stage 1: BC collection
BC_SAMPLES="300000"
BC_WORKERS="28"
BC_REHEARSAL="2"
BC_MIN_ROUNDS_ALLIANCE="11"
BC_SEED_START="10000"
HUMAN_DATA_DIR=""
HUMAN_REPEAT="8"

# Stage 2: GPU BC + Critic pretraining
BC_EPOCHS="12"
BC_BATCH="1024"
BC_LR="3e-4"

# Stage 3: Overlapped PPO fine-tuning
TIMESTEPS="4500000"
NUM_ENVS_PER_GPU="14"
NUM_STEPS="256"
MINIBATCH="1024"
UPDATE_EPOCHS="4"
PPO_LR="3e-5"
TARGET_KL="0.03"
KL_ANCHOR="0.02"
CRITIC_WARMUP="8"
ENT_COEF="0.004"
DEADLINE_HOURS="4.5"
TARGET_ULT_WIN="0.75"
LOADOUT_PRESET="meta_v3_1_1"
DIY_PRESET="none"
COMPILE_FLAG="--compile"
OVERLAP_FLAG="--overlap-rollout"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --preset) PRESET="$2"; shift 2 ;;
    --visibility) VISIBILITY="$2"; shift 2 ;;
    --parallel) PARALLEL_ABLATION="1"; shift 1 ;;
    --sequential) PARALLEL_ABLATION="0"; shift 1 ;;
    --gpus) GPUS="$2"; shift 2 ;;
    --run-root) RUN_ROOT="$2"; shift 2 ;;
    --bc-samples) BC_SAMPLES="$2"; shift 2 ;;
    --bc-workers) BC_WORKERS="$2"; shift 2 ;;
    --bc-rehearsal) BC_REHEARSAL="$2"; shift 2 ;;
    --bc-min-rounds) BC_MIN_ROUNDS_ALLIANCE="$2"; shift 2 ;;
    --bc-seed-start) BC_SEED_START="$2"; shift 2 ;;
    --human-data-dir) HUMAN_DATA_DIR="$2"; shift 2 ;;
    --human-repeat) HUMAN_REPEAT="$2"; shift 2 ;;
    --bc-epochs) BC_EPOCHS="$2"; shift 2 ;;
    --bc-batch) BC_BATCH="$2"; shift 2 ;;
    --bc-lr) BC_LR="$2"; shift 2 ;;
    --timesteps) TIMESTEPS="$2"; shift 2 ;;
    --envs-per-gpu) NUM_ENVS_PER_GPU="$2"; shift 2 ;;
    --num-steps) NUM_STEPS="$2"; shift 2 ;;
    --minibatch) MINIBATCH="$2"; shift 2 ;;
    --update-epochs) UPDATE_EPOCHS="$2"; shift 2 ;;
    --ppo-lr) PPO_LR="$2"; shift 2 ;;
    --target-kl) TARGET_KL="$2"; shift 2 ;;
    --kl-anchor) KL_ANCHOR="$2"; shift 2 ;;
    --critic-warmup) CRITIC_WARMUP="$2"; shift 2 ;;
    --deadline-hours) DEADLINE_HOURS="$2"; shift 2 ;;
    --target-ultimate-win-rate) TARGET_ULT_WIN="$2"; shift 2 ;;
    --loadout-preset) LOADOUT_PRESET="$2"; shift 2 ;;
    --diy-preset) DIY_PRESET="$2"; shift 2 ;;
    --compile) COMPILE_FLAG="--compile"; shift 1 ;;
    --no-compile) COMPILE_FLAG=""; shift 1 ;;
    --overlap-rollout) OVERLAP_FLAG="--overlap-rollout"; shift 1 ;;
    --no-overlap-rollout) OVERLAP_FLAG=""; shift 1 ;;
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
  local master_port_bc="$3"
  local master_port_ppo="$4"
  local cuda_devs="$5"
  local seed_offset="$6"

  local tag="${PRESET}_${vis}"
  local bc_data_dir="${RUN_ROOT}/bc_data/${vis}"
  local bc_ckpt_dir="${RUN_ROOT}/${tag}/bc_checkpoints"
  local ppo_ckpt_dir="${RUN_ROOT}/${tag}/checkpoints"
  local tb_bc_dir="${RUN_ROOT}/tb/${tag}_bc"
  local tb_ppo_dir="${RUN_ROOT}/tb/${tag}_ppo"

  echo "=================================================================="
  echo "[Stage 1/3] Collecting Filtered BC Demos | vis=${vis} | target=${BC_SAMPLES}"
  echo "=================================================================="
  if [[ ! -f "${bc_data_dir}/meta.json" ]]; then
    uv run python -m ash_rl.bc_collect \
      --out-dir "${bc_data_dir}" \
      --target-samples "${BC_SAMPLES}" \
      --workers "${BC_WORKERS}" \
      --visibility "${vis}" \
      --loadout-preset "${LOADOUT_PRESET}" \
      --teammates mixed \
      --bot-rehearsal "${BC_REHEARSAL}" \
      --min-rounds-alliance "${BC_MIN_ROUNDS_ALLIANCE}" \
      --min-rounds-solo 8 \
      --seed-start "$((BC_SEED_START + seed_offset))"
  else
    echo "Reusing existing BC dataset at ${bc_data_dir}"
  fi

  local human_args=()
  if [[ -n "$HUMAN_DATA_DIR" && -d "$HUMAN_DATA_DIR" ]]; then
    human_args+=(--human-data-dir "$HUMAN_DATA_DIR" --human-repeat "$HUMAN_REPEAT")
  fi

  echo "=================================================================="
  echo "[Stage 2/3] Pure-GPU BC + Critic Pretrain | preset=${PRESET} | vis=${vis} | CUDA=${cuda_devs}"
  echo "=================================================================="
  CUDA_VISIBLE_DEVICES="${cuda_devs}" uv run torchrun \
    --standalone \
    --nproc_per_node="${gpu_count}" \
    --master_port="${master_port_bc}" \
    -m ash_rl.bc \
    --data-dir "${bc_data_dir}" \
    ${human_args[@]+"${human_args[@]}"} \
    --out-dir "${bc_ckpt_dir}" \
    --model-preset "${PRESET}" \
    --epochs "${BC_EPOCHS}" \
    --batch-size "${BC_BATCH}" \
    --lr "${BC_LR}" \
    --label-smoothing 0.02 \
    --vf-coef 0.25 \
    --tb-dir "${tb_bc_dir}" \
    ${COMPILE_FLAG}

  local bc_init="${bc_ckpt_dir}/bc_best.pt"
  if [[ ! -f "$bc_init" ]]; then
    bc_init="${bc_ckpt_dir}/bc_latest.pt"
  fi

  echo "=================================================================="
  echo "[Stage 3/3] Overlapped PPO Fine-Tune | resume=${bc_init} | vis=${vis} | CUDA=${cuda_devs}"
  echo "=================================================================="
  CUDA_VISIBLE_DEVICES="${cuda_devs}" uv run torchrun \
    --standalone \
    --nproc_per_node="${gpu_count}" \
    --master_port="${master_port_ppo}" \
    -m ash_rl.train \
    --game-version act3autochess@V3_1_1 \
    --model-preset "${PRESET}" \
    --resume "${bc_init}" \
    --teammates mixed \
    --teammate-visibility "${vis}" \
    --loadout-preset "${LOADOUT_PRESET}" \
    --diy-preset "${DIY_PRESET}" \
    --multi-env \
    --multi-env-phase2-frac 0.0 \
    --shaping-anneal-frac 0.0 \
    --boss-fps 20 \
    --boss-jitter \
    --total-timesteps "${TIMESTEPS}" \
    --num-envs "${NUM_ENVS_PER_GPU}" \
    --num-steps "${NUM_STEPS}" \
    --update-epochs "${UPDATE_EPOCHS}" \
    --minibatch-size "${MINIBATCH}" \
    --lr "${PPO_LR}" \
    --min-lr-ratio 0.20 \
    --target-kl "${TARGET_KL}" \
    --kl-anchor-coef "${KL_ANCHOR}" \
    --critic-warmup-updates "${CRITIC_WARMUP}" \
    --ent-coef "${ENT_COEF}" \
    --deadline-hours "${DEADLINE_HOURS}" \
    --target-ultimate-win-rate "${TARGET_ULT_WIN}" \
    --elimination-penalty 0.0 \
    --victory-bonus 6.0 \
    --defeat-boss-progress-weight 1.5 \
    --boss-share-weight 4.0 \
    --lp-loss-penalty 0.0 \
    --perfect-round-bonus 0.0 \
    --round-clear-bonus 0.16 \
    --save-every-updates 50 \
    --checkpoint-dir "${ppo_ckpt_dir}" \
    --tb-dir "${tb_ppo_dir}" \
    ${COMPILE_FLAG} \
    ${OVERLAP_FLAG}
}

mkdir -p "${RUN_ROOT}"

if [[ "$VISIBILITY" == "both" && "$PARALLEL_ABLATION" == "1" ]]; then
  half_gpus=$((GPUS / 2))
  if [[ "$half_gpus" -lt 1 ]]; then half_gpus=1; fi
  run_variant "full" "${half_gpus}" "29701" "29711" "0,1" "0" > "${RUN_ROOT}/bc-ppo-full.log" 2>&1 &
  pid_full=$!
  run_variant "blind" "${half_gpus}" "29702" "29712" "2,3" "0" > "${RUN_ROOT}/bc-ppo-blind.log" 2>&1 &
  pid_blind=$!
  wait "$pid_full"
  wait "$pid_blind"
elif [[ "$VISIBILITY" == "both" ]]; then
  run_variant "full" "${GPUS}" "29701" "29711" "0,1,2,3" "0"
  run_variant "blind" "${GPUS}" "29701" "29711" "0,1,2,3" "0"
else
  run_variant "$VISIBILITY" "${GPUS}" "29701" "29711" "0,1,2,3" "0"
fi

echo "All BC -> PPO runs finished. View curves with:"
echo "  uv run tensorboard --logdir ${RUN_ROOT}/tb --bind_all"
