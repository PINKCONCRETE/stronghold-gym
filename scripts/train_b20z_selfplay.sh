#!/usr/bin/env bash
# Phase 2 Turnkey 4x B20Z Launcher: 4-Seat Async League Self-Play (Full vs Blind Parallel).
#
# Warm-starts from Phase 1 checkpoints (best.pt + snapshots/) and trains all 4 seats with
# 70% 4-AI self-play + 20% frozen historical League snapshots + 10% mixed built-in bot anchor.
#
# Example:
#   bash scripts/train_b20z_selfplay.sh \
#     --phase1-root /workspace/wdh_ws/stronghold-runs/20261129-multienv-12h/async-7fbbc3a/b20z \
#     --run-root /workspace/wdh_ws/stronghold-runs/20261129-selfplay-p2/b20z \
#     --preset large_120m --parallel --deadline-hours 12

set -euo pipefail

PRESET="large_120m"
VISIBILITY="both"
PHASE1_ROOT=""
TIMESTEPS="8000000"
NUM_ENVS_PER_GPU="14"
NUM_STEPS="256"
MINIBATCH="1024"
LR="3e-5"
GAMMA="0.995"
ENT_COEF="0.008"
ENT_COEF_FINAL="0.003"
TARGET_KL="0.03"
KL_COEF="0.01"
KL_FINAL="0.002"
GPUS="4"
DEADLINE_HOURS="7"
MAX_SNAPS="16"
SAVE_EVERY="100"
LOADOUT_PRESET="meta_v3_1_1"
DIY_PRESET="none"
COMPILE_FLAG="--compile"
PARALLEL_ABLATION="1"
RUN_ROOT="runs/b20z_selfplay"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --preset) PRESET="$2"; shift 2 ;;
    --visibility) VISIBILITY="$2"; shift 2 ;;
    --phase1-root) PHASE1_ROOT="$2"; shift 2 ;;
    --timesteps) TIMESTEPS="$2"; shift 2 ;;
    --envs-per-gpu) NUM_ENVS_PER_GPU="$2"; shift 2 ;;
    --num-steps) NUM_STEPS="$2"; shift 2 ;;
    --minibatch) MINIBATCH="$2"; shift 2 ;;
    --lr) LR="$2"; shift 2 ;;
    --gamma) GAMMA="$2"; shift 2 ;;
    --ent-coef) ENT_COEF="$2"; shift 2 ;;
    --ent-coef-final) ENT_COEF_FINAL="$2"; shift 2 ;;
    --target-kl) TARGET_KL="$2"; shift 2 ;;
    --kl-coef) KL_COEF="$2"; shift 2 ;;
    --kl-final) KL_FINAL="$2"; shift 2 ;;
    --gpus) GPUS="$2"; shift 2 ;;
    --deadline-hours) DEADLINE_HOURS="$2"; shift 2 ;;
    --max-snapshots) MAX_SNAPS="$2"; shift 2 ;;
    --save-every) SAVE_EVERY="$2"; shift 2 ;;
    --loadout-preset) LOADOUT_PRESET="$2"; shift 2 ;;
    --diy-preset) DIY_PRESET="$2"; shift 2 ;;
    --compile) COMPILE_FLAG="--compile"; shift 1 ;;
    --no-compile) COMPILE_FLAG=""; shift 1 ;;
    --parallel) PARALLEL_ABLATION="1"; shift 1 ;;
    --sequential) PARALLEL_ABLATION="0"; shift 1 ;;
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

  local resume_args=()
  if [[ -n "$PHASE1_ROOT" ]]; then
    local p1_best_ult="${PHASE1_ROOT}/${tag}/checkpoints/best_ultimate.pt"
    local p1_best="${PHASE1_ROOT}/${tag}/checkpoints/best.pt"
    local p1_latest="${PHASE1_ROOT}/${tag}/checkpoints/latest.pt"
    local p1_snaps="${PHASE1_ROOT}/${tag}/checkpoints/snapshots"
    if [[ -f "$p1_best_ult" ]]; then
      resume_args+=(--resume "$p1_best_ult")
    elif [[ -f "$p1_best" ]]; then
      resume_args+=(--resume "$p1_best")
    elif [[ -f "$p1_latest" ]]; then
      resume_args+=(--resume "$p1_latest")
    fi
    if [[ -d "$p1_snaps" ]]; then
      resume_args+=(--snapshot-dir "$p1_snaps")
    fi
  fi

  echo "=================================================================="
  echo "Launching Phase 2 4-Seat League Self-Play | preset=${PRESET} | vis=${vis} | CUDA=${cuda_devs}"
  echo "  GPUs=${gpu_count} | envs/gpu=${NUM_ENVS_PER_GPU} | Mix=70% selfplay / 20% league / 10% bot"
  echo "  LR=${LR} | gamma=${GAMMA} | ent=${ENT_COEF}->${ENT_COEF_FINAL} | target_kl=${TARGET_KL}"
  echo "  KL anchor=${KL_COEF}->${KL_FINAL} | deadline=${DEADLINE_HOURS}h | max_snapshots=${MAX_SNAPS}"
  echo "  Resume args: ${resume_args[*]:-(scratch)}"
  echo "=================================================================="

  CUDA_VISIBLE_DEVICES="${cuda_devs}" uv run torchrun \
    --standalone \
    --nproc_per_node="${gpu_count}" \
    --master_port="${master_port}" \
    -m ash_rl.selfplay \
    --game-version act3autochess@V3_1_1 \
    --model-preset "${PRESET}" \
    --teammate-visibility "${vis}" \
    --loadout-preset "${LOADOUT_PRESET}" \
    --diy-preset "${DIY_PRESET}" \
    --boss-fps 20 \
    --boss-jitter \
    --total-timesteps "${TIMESTEPS}" \
    --num-envs "${NUM_ENVS_PER_GPU}" \
    --num-steps "${NUM_STEPS}" \
    --minibatch-size "${MINIBATCH}" \
    --lr "${LR}" \
    --gamma "${GAMMA}" \
    --ent-coef "${ENT_COEF}" \
    --ent-coef-final "${ENT_COEF_FINAL}" \
    --target-kl "${TARGET_KL}" \
    --kl-anchor-coef "${KL_COEF}" \
    --kl-anchor-final "${KL_FINAL}" \
    --round-clear-bonus 0.16 \
    --elimination-penalty 0.0 \
    --defeat-boss-progress-weight 1.5 \
    --selfplay-prob 0.70 \
    --league-prob 0.20 \
    --bot-prob 0.10 \
    --save-every-updates "${SAVE_EVERY}" \
    --max-snapshots-on-disk "${MAX_SNAPS}" \
    --max-league-pool 6 \
    --deadline-hours "${DEADLINE_HOURS}" \
    --checkpoint-dir "${ckpt_dir}" \
    --tb-dir "${tb_dir}" \
    ${COMPILE_FLAG} \
    ${resume_args[@]+"${resume_args[@]}"}
}

if [[ "$VISIBILITY" == "both" && "$PARALLEL_ABLATION" == "1" ]]; then
  half_gpus=$((GPUS / 2))
  if [[ "$half_gpus" -lt 1 ]]; then half_gpus=1; fi
  mkdir -p "${RUN_ROOT}"
  run_variant "full" "${half_gpus}" "29601" "0,1" > "${RUN_ROOT}/selfplay-full.log" 2>&1 &
  pid_full=$!
  run_variant "blind" "${half_gpus}" "29602" "2,3" > "${RUN_ROOT}/selfplay-blind.log" 2>&1 &
  pid_blind=$!
  wait "$pid_full"
  wait "$pid_blind"
elif [[ "$VISIBILITY" == "both" ]]; then
  run_variant "full" "${GPUS}" "29601" "0,1,2,3"
  run_variant "blind" "${GPUS}" "29601" "0,1,2,3"
else
  run_variant "$VISIBILITY" "${GPUS}" "29601" "0,1,2,3"
fi

echo "Phase 2 self-play finished. View curves with:"
echo "  uv run tensorboard --logdir ${RUN_ROOT}/tb --bind_all"
