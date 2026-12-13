# PowerShell 7, run in the project checkout with the accepted local V4 checkpoint bundle.
param(
    [Parameter(Mandatory)][string]$Out,
    [string]$V4 = 'runs/v4-local2',
    [ValidateSet('PPO','Engine','Pool','Learning','Soak','All')][string]$Panel = 'PPO',
    [string]$BaselineDll
)
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true
Set-Location (Join-Path $PSScriptRoot '..')
if (Test-Path -LiteralPath $Out) { throw 'Choose a new local evidence directory.' }
New-Item -ItemType Directory -Path $Out | Out-Null
$python=(Resolve-Path .venv/Scripts/python.exe).Path
$model=Join-Path $V4 'model/v4_bc_best.pt'
$expected='f25db97670dc3562e12d36600449f99dc8d8e020'
if ((git -C third_party/stronghold-protocol rev-parse HEAD) -ne $expected) {throw 'Frozen protocol revision mismatch'}
$build=Join-Path $Out build
$env:PYO3_PYTHON=$python
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:UV_THREADPOOL_SIZE='1'
$env:ASH_V5_BATTLE='0'
$env:ASH_V5_SPATIAL='0'
$env:ASH_V5_HEADLESS='0'
$env:ASH_V5_PARALLEL_FIELDS='0'
$env:ASH_V5_FIELD_GROUP='one'
$env:ASH_V5_LEARNER_FIELDS='0'
$env:ASH_V5_TEACHER_FIELDS='0'
$env:ASH_V5_SKILL='0'
$env:ASH_V5_BUFF='0'
cargo build --locked --release -p ash-match -p ash-sim -p ash-batch --target-dir $build
$dll=Join-Path $build 'release/ash_match.dll'
if (!$BaselineDll) { $BaselineDll=$dll }
$tape='research/v5/raw/r13-boss.jsonl'
$ppo=@('--checkpoint',$model,'--library',$BaselineDll,'--pairs','3','--cpus','0','2','4','6','8','10')
if ($Panel -in 'Engine','All') {
    cargo test --locked --release -p ash-sim -p ash-match --target-dir $build
    node scripts/verify_v5_battle.mjs (Resolve-Path $dll).Path > "$Out/battle-kernel-test.json"
    node scripts/verify_v5_skills.mjs (Resolve-Path $dll).Path > "$Out/skill-methods.json"
    & $python scripts/bench_v5_replay.py $tape --arm node node --arm v4 $BaselineDll --arm v5 $dll --kernel-arm v5 --cpus 2 4 6 8 --out "$Out/replay.jsonl"
    & $python scripts/bench_v5_replay.py $tape --arm base $dll --arm simd $dll --simd-arm simd --cpus 1 3 --out "$Out/simd-replay.jsonl"
    & $python scripts/bench_v5_replay.py $tape --arm base $dll --arm skill $dll --skill-arm skill --cpus 12 14 --out "$Out/skill-replay.jsonl"
    & $python scripts/bench_v5_replay.py $tape --arm base $dll --arm buff $dll --buff-arm buff --cpus 12 14 --out "$Out/buff-replay.jsonl"
    & $python scripts/bench_v5_replay.py $tape --arm base $BaselineDll --arm fields $BaselineDll --active-fields-arm fields --cpus 12 13 14 15 --out "$Out/active-single-replay.jsonl"
    & $python scripts/bench_v5_replay.py $tape --arm split $BaselineDll --arm adaptive $BaselineDll --active-fields-arm split --adaptive-fields-arm adaptive --cpus 12 13 14 15 --out "$Out/adaptive-single-replay.jsonl"
    $env:NODE_OPTIONS='--import=./scripts/profile_v5_events.mjs'
    $env:ASH_SKILL_COUNTS='1'
    $env:ASH_BUFF_COUNTS='1'
    $env:ASH_EVENT_PREFIX="$Out/native-events"
    & $python scripts/bench_v5_replay.py $tape --arm node node --arm hybrid $dll --skill-arm hybrid --buff-arm hybrid --cpus 16 18 --warmups 0 --repeats 1 --out "$Out/native-events-replay.jsonl"
    Remove-Item Env:NODE_OPTIONS,Env:ASH_EVENT_PREFIX,Env:ASH_SKILL_COUNTS,Env:ASH_BUFF_COUNTS
    & $python scripts/bench_match_panel.py --parallel-teacher --library $BaselineDll --out "$Out/hidden-active" --seed 88006 --warmups 1 --repeats 2 --cpus 12 13 14 15 16 17 18 19
    & $python scripts/bench_v5_spatial.py research/v5/raw/geometry.json $dll > "$Out/spatial-gpu.jsonl"
    & $python scripts/bench_v5_events.py (Join-Path $build 'release/ash-sim.exe') --cpu 16 > "$Out/events.jsonl"
    $env:ASH_V5_BATTLE='1'
    & $python scripts/bench_match_panel.py --library $dll --out "$Out/hidden-panel" --seed 88006 --cpus 12 14 16 18 --warmups 1 --repeats 2
    $env:ASH_V5_BATTLE='0'
    $env:ASH_INITIAL_OUT="$Out/hidden-initial.jsonl"
    node --import=./scripts/capture_v5_initial.mjs scripts/capture_v5_hidden.mjs research/v5/raw/hidden-panel/request.json "$Out/hidden-panel/results.jsonl" "$Out/hidden-settlement.json"
    $env:NODE_OPTIONS='--import=./scripts/capture_v5_initial.mjs'
    $env:ASH_INITIAL_OUT="$Out/ppo-initial.jsonl"
    $env:ASH_V5_PARALLEL_FIELDS='1'
    & $python scripts/diff_native_match.py research/v5/raw/ppo-r13-tapes.jsonl --library $dll --witness "$Out/ppo-witness.jsonl" > "$Out/diff.jsonl"
    $env:ASH_V5_PARALLEL_FIELDS='0'
    Remove-Item Env:ASH_INITIAL_OUT
    $env:NODE_OPTIONS='--import=./scripts/profile_v5_match.mjs'
    $env:ASH_PROFILE_OUT="$Out/profile.json"
    $env:ASH_PROFILE_GEOMETRY="$Out/geometry.json"
    & $python scripts/bench_v5_replay.py $tape --arm node node --cpus 12 14 --warmups 0 --repeats 1 --out "$Out/profile-replay.jsonl"
    Remove-Item Env:NODE_OPTIONS,Env:ASH_PROFILE_GEOMETRY,Env:ASH_PROFILE_OUT
}
if ($Panel -in 'Pool','All') {
    $ext=Join-Path $build 'ash_battle_batch.pyd'
    Copy-Item -LiteralPath (Join-Path $build 'release/ash_battle_batch.dll') -Destination $ext
    foreach ($n in 16,32,64,128,256,512,1024) {
        & $python scripts/bench_async_battles.py --extension $ext --recycle --batch $n --jobs 8 --repeats 3 --cpus 13 15 17 19 >> "$Out/pool-recycle.jsonl"
    }
}
if ($Panel -in 'PPO','All') {
    & $python scripts/bench_v5_training.py early --out "$Out/ppo-early" --cpus 0 2 4 6 8 10
    & $python scripts/bench_v5_training.py r13 --out "$Out/ppo-combined" @ppo --parallel-fields
    & $python scripts/bench_v5_training.py r13 --out "$Out/ppo-strict" @ppo --parallel-fields --headless --seed 97319 --updates 1
    & $python scripts/bench_v5_training.py r13 --out "$Out/ppo-final" @ppo --parallel-fields --headless --lookahead
    & $python scripts/bench_v5_training.py r13 --out "$Out/ppo-balanced" @ppo --parallel-fields --headless --lookahead --balanced --compare-split
    & $python scripts/bench_v5_training.py r13 --out "$Out/ppo-active-strict" @ppo --parallel-fields --headless --lookahead --balanced --learner-fields --seed 97319 --updates 1
    & $python scripts/bench_v5_training.py r13 --out "$Out/ppo-active" @ppo --parallel-fields --headless --lookahead --balanced --learner-fields
    $env:ASH_V5_HEADLESS='1'
    $env:ASH_V5_PARALLEL_FIELDS='1'
    $env:ASH_V5_FIELD_GROUP='balanced'
    $env:ASH_V5_LEARNER_FIELDS='1'
    & $python scripts/verify_v5_actions.py research/v5/raw/ppo-r13-tapes.jsonl $BaselineDll --out "$Out/legal-tuples.jsonl" --cpus 12 14 16 18
    $env:ASH_V5_HEADLESS='0'
    $env:ASH_V5_PARALLEL_FIELDS='0'
    $env:ASH_V5_FIELD_GROUP='one'
    $env:ASH_V5_LEARNER_FIELDS='0'
    & $python scripts/bench_v5_policy.py $model $BaselineDll --cpus 12 13 14 15 18 19 > "$Out/policy-panel.jsonl"
    & $python scripts/check_v5_disconnect.py "$Out/ppo-combined/results.jsonl" --out "$Out/retry" --cpus 12 13 14 15 18 19 > "$Out/retry.log"
    $env:ASH_V5_HEADLESS='1'
    $env:ASH_V5_PARALLEL_FIELDS='1'
    & $python scripts/bench_v5_full_scale.py $tape $BaselineDll --cpus 0 2 4 6 8 10 > "$Out/full-env-scale.jsonl"
    $env:ASH_V5_HEADLESS='0'
    $env:ASH_V5_PARALLEL_FIELDS='0'
}
if ($Panel -in 'Learning','All') {
    & $python scripts/v5_learning_panel.py $V4 --out "$Out/learning" --cpus 0 2 4 6 8 10
}
if ($Panel -in 'Soak','All') {
    $env:ASH_V5_PARALLEL_FIELDS='1'
    & $python scripts/soak_competitive_replays.py $tape --seconds 1800 --match-library $dll --cpus 16 18 --monitor-gpu > "$Out/soak-parallel.jsonl"
    & $python scripts/soak_v5_training.py $model $BaselineDll --out "$Out/training-soak" --seconds 1800 --cpus 0 2 4 6 8 10 > "$Out/training-soak-receipt.json"
    & $python scripts/archive_v5_soak.py "$Out/training-soak" "$Out/training-soak-receipt.json" "$Out/training-soak-evidence"
}
