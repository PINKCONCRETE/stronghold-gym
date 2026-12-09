set -eu
source /root/stronghold-v3-bench-20261209-1437/env.sh
export CUDA_VISIBLE_DEVICES=1
cd "$EXP/opt"; export PYTHONPATH="$PWD/src"
BENCH="$PWD/scripts/bench_ppo_resources.py"
for spec in '128 128 small_4m' '128 64 small_4m' '128 32 small_4m' '128 16 small_4m' '128 32 tiny_1m'; do
 read -r games workers model <<< "$spec"
 dest="$EXP/confirm/sweep-g$games-w$workers-$model"
 taskset -c 112-135 python "$BENCH" --out "$dest" --gpu 1 --updates 4 -- --games-per-update "$games" --env-workers "$workers" --learner-seats 4 --device cuda --model "$model" --epochs 2 --minibatch 256 --reward R2 --seed 2042 --reuse-workers --ready-first --cuda-graphs --loss-metrics || { tail -14 "$dest/stdout.log"; exit 1; }
done
best=$(python - <<'PY'
import glob,json,os
from pathlib import Path
scores=[]
for path in Path(os.environ['EXP']).glob('confirm/sweep*small_4m/train/metrics.jsonl'):
 rows=[json.loads(l) for l in path.read_text().splitlines()][1:]
 scores.append((sum(r['nonforced_decisions'] for r in rows)/sum(r['elapsed_s'] for r in rows),int(path.parents[1].name.split('-w')[1].split('-')[0])))
print(max(scores)[1])
PY
)
for side in original optimized; do
 flags=(); cd "$EXP/gym"
 if [[ $side == optimized ]]; then cd "$EXP/opt"; flags=(--env-workers "$best" --reuse-workers --ready-first --cuda-graphs --loss-metrics); fi
 export PYTHONPATH="$PWD/src"
 dest="$EXP/confirm/$side-w$best"
 updates=5; if [[ $side == optimized ]]; then updates=12; fi
 taskset -c 112-135 python "$BENCH" --out "$dest" --gpu 1 --updates "$updates" -- --games-per-update 128 --learner-seats 4 --device cuda --model small_4m --epochs 2 --minibatch 256 --reward R2 --seed 2042 "${flags[@]}"
done

