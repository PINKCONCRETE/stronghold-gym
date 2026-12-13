#!/usr/bin/env bash
# Run on the allocated Linux machine, from this checkout in a CUDA-enabled project venv.
set -euo pipefail
cd "$(dirname "$0")/.."
gpu=${1:?Usage: bash scripts/reproduce_v4_local.sh PHYSICAL_GPU NEW_OUTPUT_DIRECTORY}
out=${2:?Supply a new evidence directory}
case "$gpu" in 0|1|3) ;; *) echo "Select an allocated physical GPU 0, 1 or 3" >&2; exit 2;; esac
if [[ -e "$out" ]]; then echo "Output already exists: $out" >&2; exit 2; fi
uuid=$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader)
jobs=$(nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader,nounits)
if [[ -n "$jobs" ]]; then echo "Allocated GPU $gpu has active compute processes" >&2; exit 1; fi
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$uuid"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 UV_THREADPOOL_SIZE=1 RAYON_NUM_THREADS=1
export PYO3_PYTHON="$(command -v python)"
threads=${THREADS:-4}
read -r -a cpus <<< "$(python -c 'import os,sys; print(*sorted(os.sched_getaffinity(0))[:int(sys.argv[1])])' "$threads")"
[[ $threads =~ ^[1-9][0-9]*$ && ${#cpus[@]} -eq $threads ]]
taskset -pc "$(IFS=,; echo "${cpus[*]}")" $$ >/dev/null
python -c 'import torch,ash_rl; assert torch.cuda.device_count()==1 and torch.cuda.is_available(); print(torch.cuda.get_device_name(0), torch.__version__)'
node --input-type=module -e "import 'node:ffi'"
test "$(git -C third_party/stronghold-protocol rev-parse HEAD)" = f25db97670dc3562e12d36600449f99dc8d8e020
mkdir -p "$out"
git rev-parse HEAD > "$out/commit.txt"
lscpu > "$out/cpu.txt"
[ ! -r /sys/fs/cgroup/cpu.max ] || cat /sys/fs/cgroup/cpu.max >> "$out/cpu.txt"
df -h "$out" > "$out/storage.txt"
nvidia-smi -i "$gpu" -q > "$out/gpu.txt"
cargo build --locked --release -p ash-match -p ash-sim
cargo test --locked --release -p ash-sim -p ash-match > "$out/rust-tests.log" 2>&1
python -m maturin build --locked --release -m crates/ash-batch/Cargo.toml -i "$PYO3_PYTHON" --out "$out/wheels"
python -m pip install --no-deps --force-reinstall "$out"/wheels/*.whl
python -m pytest -o addopts= -q -ra > "$out/python-cuda.log"
library=target/release/libash_match.so
node scripts/verify_match_rules.mjs "$library" > "$out/match-rules.json"
python scripts/diff_native_match.py research/v4/raw/paired-candidate.jsonl --library "$library" > "$out/diff.jsonl"
python scripts/diff_native_match.py "$out/generated.jsonl" --generate-seed 93771 --library "$library" >> "$out/diff.jsonl"
python scripts/soak_competitive_replays.py research/v4/raw/paired-candidate.jsonl --controlled-seat 0 --seconds 900 > "$out/persistent.jsonl"
perf_flags=(stat -x , -e instructions,cycles,cache-references,cache-misses,branches,branch-misses)
panel_counters=()
if command -v perf >/dev/null && perf "${perf_flags[@]}" -- true 2>"$out/pmc-check.txt"; then
  panel_counters+=(--perf-counters)
fi
python scripts/bench_match_panel.py --library "$library" --out "$out/panel-v2" --warmups 2 --repeats 3 --cpus "${cpus[@]}" "${panel_counters[@]}"
python scripts/bench_paired_battles.py --cpus "${cpus[0]}" > "$out/paired-battles.jsonl"
mkdir -p "$out/baseline-src" "$out/pools"
git archive 6932bc2 Cargo.toml Cargo.lock crates | tar -x -C "$out/baseline-src"
python -m maturin build --locked --release -m "$out/baseline-src/crates/ash-batch/Cargo.toml" -i "$PYO3_PYTHON" --out "$out/baseline-wheels"
python -m pip install --no-deps --target "$out/baseline-ext" "$out"/baseline-wheels/*.whl
for n in 1 "$threads"; do
  for rep in 0 1; do
    arms=(old current)
    if [[ $rep == 1 ]]; then arms=(current old); fi
    for arm in "${arms[@]}"; do
      bench=(python scripts/bench_async_battles.py --threads "$n" --jobs 48 --repeats 7 --cpus "${cpus[@]}")
      if [[ $arm == old ]]; then
        PYTHONPATH="$out/baseline-ext${PYTHONPATH:+:$PYTHONPATH}" "${bench[@]}" --legacy > "$out/pools/$arm-$n-$rep.json"
      else
        "${bench[@]}" > "$out/pools/$arm-$n-$rep.json"
      fi
    done
  done
done
if (( ${#panel_counters[@]} )); then
  perf "${perf_flags[@]}" -o "$out/pmc.csv" -- python scripts/bench_verified_rust.py --batch 512 --threads "$threads" --repeats 50 > "$out/pmc-workload.jsonl"
fi
python scripts/profile_ppo_stages.py --repeats 2 > "$out/stages.json"
python scripts/bench_v4_learner.py --compare-training-graph --repeats 4 > "$out/graph32.json"
python scripts/bench_v4_learner.py --compare-compact --repeats 5 > "$out/compact32.json"
python scripts/bench_v4_learner.py --compare-devices --repeats 3 --cpu-threads "$threads" --cpus "${cpus[@]}" > "$out/devices.json"
python scripts/bench_complete_updates.py --out "$out/e2e"
resume=(python -m ash_rl.competitive_ppo --run-dir "$out/graph-resume" --seed 99331 --device cuda --model small_4m --minibatch 32 --reward R2 --epochs 2 --reuse-workers --learner-seats 4 --games-per-update 4 --snapshot-every 0 --loss-metrics --audit-tape --training-graph)
"${resume[@]}" --max-updates 1 > "$out/graph-resume-1.log"
"${resume[@]}" --max-updates 3 --resume > "$out/graph-resume-3.log"
python scripts/check_ppo_resume.py "$out/e2e/0-graph" "$out/graph-resume" > "$out/graph-resume.json"
python scripts/collect_exact_bot.py --out "$out/train" --seed 89001 --games 112 --workers "$threads"
python scripts/collect_exact_bot.py --out "$out/test" --seed 91001 --games 8 --workers "$threads" --verify-teacher
python scripts/collect_exact_bot.py --out "$out/pilot-data" --seed 88001 --games 6 --workers "$threads" --verify-teacher
ash-v4-bc --data-dir "$out/pilot-data" --checkpoint-dir "$out/pilot-model" --model-preset small_4m --epochs 4 --batch-size 32 --device cuda --seed 42 | tee "$out/pilot-bc.log"
python scripts/score_bot_shard.py "$out/pilot-model/v4_bc_best.pt" "$out/test" --batch 64 > "$out/pilot-score.json"
python scripts/collect_exact_bot.py --out "$out/extended" --seed 92001 --games 3 --workers "$threads" --extended-actions --verify-teacher
python scripts/collect_exact_bot.py --out "$out/commands" --seed 92001 --games 3 --workers "$threads" --command-actions --verify-teacher
python scripts/diff_native_match.py "$out/command-tape.jsonl" --generate-seed 93901 --command-actions --library "$library" > "$out/command-diff.jsonl"
ash-v4-bc --data-dir "$out/train" --checkpoint-dir "$out/model" --model-preset small_4m --epochs 3 --batch-size 64 --device cuda --seed 42 | tee "$out/bc.log"
checkpoint="$out/model/v4_bc_best.pt"
ash-v4-bc --data-dir "$out/commands" --checkpoint-dir "$out/command-model" --model-preset tiny_1m --epochs 1 --batch-size 32 --device cpu --seed 42 --command-actions | tee "$out/command-bc.log"
python -m ash_rl.competitive_eval "$out/command-model/v4_bc_best.pt" --command-actions --match-library "$library" --device cpu --seed 2000126801 --games 1 --batch 1 --opponent bot --replays --out "$out/command-eval"
python scripts/diff_native_match.py "$out/command-eval/candidate.jsonl" --library "$library" > "$out/command-model-diff.jsonl"
python scripts/score_bot_shard.py "$checkpoint" "$out/test" --batch 64 > "$out/expanded-score.json"
python scripts/bench_attention_kernels.py "$out/test" --batch 32 > "$out/attention.json"
python scripts/probe_ppo_compile.py "$out/test" > "$out/compile.json"
python scripts/run_local_curricula.py "$checkpoint" --out "$out/curricula"
python scripts/bench_complete_updates.py --out "$out/e2e-r13" --pairs 3 --games 2 --updates 2 --seed 97317 --init-policy "$checkpoint" --learner-seats 1 --handover 13 --match-library "$library"
python scripts/summarize_local_v4.py "$out" --out "$out/tables"
