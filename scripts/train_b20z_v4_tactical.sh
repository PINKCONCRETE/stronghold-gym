#!/usr/bin/env bash
# Turnkey 4x B20Z Launcher for v4 Zero-Crutch End-to-End Tactical RL + Dyna Surrogate (Milestone 2).
#
# Stage 1 (CPU-only, GPU 2 stays keeping_alive!):
#   Parallel harvest of atomic (unit, tile, dir) & (item, unit) demonstrations via bot.js rehearsal=2.
# Stage 2 (4x B20Z DDP BF16):
#   Factorized Atomic BC + Dual-Critic pretraining -> v4_bc_best.pt.
# Stage 3 (4x B20Z DDP BF16):
#   End-to-End Zero-Crutch Tactical Dyna PPO / 4-Seat Self-Play accelerated by fast_8m Battle Surrogate
#   (80% 0-tick GPU settlement + 20% real Battle.js audit + 100% real R14 Boss + online Surrogate finetune).

set -euo pipefail

RUN_ROOT="runs/b20z_v4_tactical"
SURROGATE_CKPT=""
MODEL_PRESET="large_120m"
VISIBILITY="visible"
TARGET_SAMPLES="800000"
MIN_ROUNDS_ALLIANCE="12"
COLLECT_WORKERS="48"
BOT_REHEARSAL="2"
BC_EPOCHS="12"
BC_BATCH_SIZE="512"
BC_LR="3e-4"
EQUIP_LOSS_WEIGHT="3.0"
TOTAL_TIMESTEPS="15000000"
NUM_ENVS="32"
NUM_STEPS="256"
MINIBATCH_SIZE="1024"
RL_LR="3e-5"
SURROGATE_PROB="0.60"
SURROGATE_PROB_FINAL="0.20"
PESSIMISM_BETA="0.12"
ONLINE_SURROGATE_EVERY="10"
ONLINE_SURROGATE_STEPS="32"
SURVIVAL_SCALE_START="1.0"
SURVIVAL_SCALE_FINAL="0.20"
ENDGAME_PROB="0.25"
ENDGAME_MIN_ROUND="11"
ENDGAME_MAX_ROUND="12"
BAND_EXPLORE_PROB="0.25"
GAMMA="1.0"
GAE_LAMBDA="0.97"
CRITIC_WARMUP="15"
KL_ANCHOR_COEF="0.06"
KL_ANCHOR_FINAL="0.02"
DEADLINE_HOURS="6.0"
GPUS="4"
SKIP_COLLECT="0"
SKIP_BC="0"
SKIP_RL="0"
DATA_DIR=""
BC_CKPT=""
COMPILE_FLAG="--compile"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --run-root) RUN_ROOT="$2"; shift 2 ;;
    --surrogate-ckpt) SURROGATE_CKPT="$2"; shift 2 ;;
    --model-preset) MODEL_PRESET="$2"; shift 2 ;;
    --visibility) VISIBILITY="$2"; shift 2 ;;
    --target-samples) TARGET_SAMPLES="$2"; shift 2 ;;
    --min-rounds-alliance) MIN_ROUNDS_ALLIANCE="$2"; shift 2 ;;
    --workers) COLLECT_WORKERS="$2"; shift 2 ;;
    --bot-rehearsal) BOT_REHEARSAL="$2"; shift 2 ;;
    --bc-epochs) BC_EPOCHS="$2"; shift 2 ;;
    --bc-batch-size) BC_BATCH_SIZE="$2"; shift 2 ;;
    --bc-lr) BC_LR="$2"; shift 2 ;;
    --equip-loss-weight) EQUIP_LOSS_WEIGHT="$2"; shift 2 ;;
    --total-timesteps) TOTAL_TIMESTEPS="$2"; shift 2 ;;
    --num-envs) NUM_ENVS="$2"; shift 2 ;;
    --num-steps) NUM_STEPS="$2"; shift 2 ;;
    --minibatch-size) MINIBATCH_SIZE="$2"; shift 2 ;;
    --rl-lr) RL_LR="$2"; shift 2 ;;
    --surrogate-prob) SURROGATE_PROB="$2"; shift 2 ;;
    --surrogate-prob-final) SURROGATE_PROB_FINAL="$2"; shift 2 ;;
    --pessimism-beta) PESSIMISM_BETA="$2"; shift 2 ;;
    --online-surrogate-every) ONLINE_SURROGATE_EVERY="$2"; shift 2 ;;
    --online-surrogate-steps) ONLINE_SURROGATE_STEPS="$2"; shift 2 ;;
    --survival-scale-start) SURVIVAL_SCALE_START="$2"; shift 2 ;;
    --survival-scale-final) SURVIVAL_SCALE_FINAL="$2"; shift 2 ;;
    --endgame-prob) ENDGAME_PROB="$2"; shift 2 ;;
    --endgame-min-round) ENDGAME_MIN_ROUND="$2"; shift 2 ;;
    --endgame-max-round) ENDGAME_MAX_ROUND="$2"; shift 2 ;;
    --band-explore-prob) BAND_EXPLORE_PROB="$2"; shift 2 ;;
    --gamma) GAMMA="$2"; shift 2 ;;
    --gae-lambda) GAE_LAMBDA="$2"; shift 2 ;;
    --critic-warmup-updates) CRITIC_WARMUP="$2"; shift 2 ;;
    --kl-anchor-coef) KL_ANCHOR_COEF="$2"; shift 2 ;;
    --kl-anchor-final) KL_ANCHOR_FINAL="$2"; shift 2 ;;
    --deadline-hours) DEADLINE_HOURS="$2"; shift 2 ;;
    --gpus) GPUS="$2"; shift 2 ;;
    --data-dir) DATA_DIR="$2"; shift 2 ;;
    --bc-ckpt) BC_CKPT="$2"; shift 2 ;;
    --skip-collect) SKIP_COLLECT="1"; shift 1 ;;
    --skip-bc) SKIP_BC="1"; shift 1 ;;
    --skip-rl) SKIP_RL="1"; shift 1 ;;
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
  DATA_DIR="${RUN_ROOT}/v4_bc_data"
fi
BC_DIR="${RUN_ROOT}/bc_${MODEL_PRESET}"
RL_DIR="${RUN_ROOT}/rl_${MODEL_PRESET}"
TB_DIR="${RUN_ROOT}/tb_${MODEL_PRESET}"
mkdir -p "${RUN_ROOT}"

if [[ "$SKIP_COLLECT" != "1" ]]; then
  echo "=================================================================="
  echo "Stage 1: Parallel v4 Atomic BC Collection (${TARGET_SAMPLES} samples, ${COLLECT_WORKERS} workers)"
  echo "  out=${DATA_DIR} | vis=${VISIBILITY} | bot_rehearsal=${BOT_REHEARSAL}"
  echo "=================================================================="
  uv run ash-v4-bc-collect \
    --out-dir "${DATA_DIR}" \
    --target-samples "${TARGET_SAMPLES}" \
    --num-workers "${COLLECT_WORKERS}" \
    --teammate-visibility "${VISIBILITY}" \
    --loadout-preset meta_v3_1_1 \
    --diy-preset none \
    --bot-rehearsal "${BOT_REHEARSAL}" \
    --min-rounds-alliance "${MIN_ROUNDS_ALLIANCE}" \
    --gamma "${GAMMA}"
fi

if [[ "$SKIP_BC" != "1" ]]; then
  BC_VISIBILITY_ARGS=()
  if [[ "$VISIBILITY" == "full" ]]; then BC_VISIBILITY_ARGS+=(--allow-full-observations); fi
  echo "=================================================================="
  echo "Stage 2: ${GPUS}-GPU DDP v4.2 Factorized Atomic BC (${MODEL_PRESET}, ${BC_EPOCHS} epochs)"
  echo "  data=${DATA_DIR} | ckpt=${BC_DIR} | batch/gpu=${BC_BATCH_SIZE} | lr=${BC_LR} | eq_w=${EQUIP_LOSS_WEIGHT}"
  echo "=================================================================="
  uv run torchrun \
    --standalone \
    --nproc_per_node="${GPUS}" \
    --master_port="29711" \
    -m ash_rl.tactical_bc \
    "${BC_VISIBILITY_ARGS[@]}" \
    --data-dir "${DATA_DIR}" \
    --checkpoint-dir "${BC_DIR}" \
    --model-preset "${MODEL_PRESET}" \
    --epochs "${BC_EPOCHS}" \
    --batch-size "${BC_BATCH_SIZE}" \
    --lr "${BC_LR}" \
    --equip-loss-weight "${EQUIP_LOSS_WEIGHT}" \
    ${COMPILE_FLAG}
fi

if [[ -z "$BC_CKPT" ]]; then
  if [[ -f "${BC_DIR}/v4_bc_best.pt" ]]; then
    BC_CKPT="${BC_DIR}/v4_bc_best.pt"
  elif [[ -f "${BC_DIR}/v4_bc_latest.pt" ]]; then
    BC_CKPT="${BC_DIR}/v4_bc_latest.pt"
  fi
fi

if [[ "$SKIP_RL" != "1" ]]; then
  RESUME_ARGS=()
  if [[ -n "$BC_CKPT" && -f "$BC_CKPT" ]]; then
    RESUME_ARGS=(--resume "${BC_CKPT}")
  fi
  SUR_ARGS=()
  if [[ -n "$SURROGATE_CKPT" && -f "$SURROGATE_CKPT" ]]; then
    SUR_ARGS=(
      --surrogate-ckpt "${SURROGATE_CKPT}"
      --surrogate-prob "${SURROGATE_PROB}"
      --surrogate-prob-final "${SURROGATE_PROB_FINAL}"
      --pessimism-beta "${PESSIMISM_BETA}"
      --online-surrogate-every "${ONLINE_SURROGATE_EVERY}"
      --online-surrogate-steps "${ONLINE_SURROGATE_STEPS}"
    )
  fi
  echo "=================================================================="
  echo "Stage 3: ${GPUS}-GPU DDP v4.3 Zero-Crutch Tactical Dyna PPO (${MODEL_PRESET})"
  echo "  resume=${BC_CKPT:-none} | surrogate=${SURROGATE_CKPT:-none} (p=${SURROGATE_PROB}->${SURROGATE_PROB_FINAL}, beta=${PESSIMISM_BETA})"
  echo "  endgame=${ENDGAME_PROB} (R${ENDGAME_MIN_ROUND}..R${ENDGAME_MAX_ROUND}) | surv_scale=${SURVIVAL_SCALE_START}->${SURVIVAL_SCALE_FINAL}"
  echo "  envs/rank=${NUM_ENVS} | steps=${NUM_STEPS} | total=${TOTAL_TIMESTEPS} | deadline=${DEADLINE_HOURS}h"
  echo "=================================================================="
  uv run torchrun \
    --standalone \
    --nproc_per_node="${GPUS}" \
    --master_port="29712" \
    -m ash_rl.tactical_ppo \
    --model-preset "${MODEL_PRESET}" \
    --teammate-visibility "${VISIBILITY}" \
    --loadout-preset meta_v3_1_1 \
    --diy-preset none \
    --total-timesteps "${TOTAL_TIMESTEPS}" \
    --num-envs "${NUM_ENVS}" \
    --num-steps "${NUM_STEPS}" \
    --minibatch-size "${MINIBATCH_SIZE}" \
    --lr "${RL_LR}" \
    --gamma "${GAMMA}" \
    --gae-lambda "${GAE_LAMBDA}" \
    --critic-warmup-updates "${CRITIC_WARMUP}" \
    --kl-anchor-coef "${KL_ANCHOR_COEF}" \
    --kl-anchor-final "${KL_ANCHOR_FINAL}" \
    --survival-scale-start "${SURVIVAL_SCALE_START}" \
    --survival-scale-final "${SURVIVAL_SCALE_FINAL}" \
    --endgame-prob "${ENDGAME_PROB}" \
    --endgame-min-round "${ENDGAME_MIN_ROUND}" \
    --endgame-max-round "${ENDGAME_MAX_ROUND}" \
    --band-explore-prob "${BAND_EXPLORE_PROB}" \
    --boss-jitter \
    --deadline-hours "${DEADLINE_HOURS}" \
    --checkpoint-dir "${RL_DIR}" \
    --tb-dir "${TB_DIR}" \
    "${RESUME_ARGS[@]}" \
    "${SUR_ARGS[@]}" \
    ${COMPILE_FLAG}
fi

echo "v4 Tactical pipeline finished: ${RUN_ROOT}"
