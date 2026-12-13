# PowerShell 7. Run from the repository root in the V5 local benchmark environment.
[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$Out,
    [ValidateSet('Oracle','Battle','Learner','Builds','All')][string]$Panel='All',
    [string]$Model='runs/v4-local2/model/v4_bc_best.pt',
    [string]$V5Dll='runs/v5/build/release/ash_match.dll',
    [string]$HeldoutCandidate,
    [string]$V5Extension
)
$ErrorActionPreference='Stop'
$PSNativeCommandUseErrorActionPreference=$true
if (Test-Path -LiteralPath $Out) {throw "Use a new output directory: $Out"}
$dest=(New-Item -ItemType Directory -Path $Out).FullName
$python=(Resolve-Path '.venv/Scripts/python.exe').Path
$binary=Join-Path $dest 'build/release/ash-sim.exe'
$extension=Join-Path $dest 'ash_battle_batch.pyd'
$baseArgs=@()
if ($V5Extension) {$baseArgs=@('--baseline-extension',$V5Extension)}
$names=@('PATH','PYO3_PYTHON','ASH_PROTOCOL_ROOT','ASH_V6_SIM','ASH_V6_WAVE_RECEIPT','NODE_OPTIONS','PYTHONUTF8','MPLCONFIGDIR')
$previous=@{}
foreach ($name in $names) {$previous[$name]=[Environment]::GetEnvironmentVariable($name)}
try {
    $env:PYO3_PYTHON=$python
    $env:PYTHONUTF8='1'
    $env:ASH_PROTOCOL_ROOT=(Resolve-Path 'third_party/stronghold-protocol').Path
    $env:MPLCONFIGDIR=Join-Path $dest 'mpl'
    if ($Panel -in 'All','Oracle','Battle') {
        cargo build --offline --locked --release -p ash-sim -p ash-batch --target-dir "$dest/build"
        Copy-Item -LiteralPath "$dest/build/release/ash_battle_batch.dll" -Destination $extension
    }
    if ($Panel -in 'All','Oracle') {
        cargo test --locked --release -p ash-sim -p ash-match -- --nocapture *> "$dest/native.log"
        & $python scripts/bench_v5_replay.py research/v5/raw/r13-boss.jsonl --arm fields $V5Dll --active-fields-arm fields --cpus 12 13 14 15 --warmups 1 --repeats 3 --out "$dest/r13-baseline.jsonl"
        & $python scripts/bench_match_panel.py --library $V5Dll --parallel-teacher --out "$dest/hidden" --seed 88006 --warmups 1 --repeats 2 --cpus 12 13 14 15 16 17 18 19
        node scripts/replay_v6_fields.mjs research/v6/raw/r13-fields.json.gz > "$dest/field-replay.jsonl"
        $env:ASH_V6_SIM=$binary
        $env:NODE_OPTIONS='--import=./scripts/oracle_v6_waves.mjs'
        $env:ASH_V6_WAVE_RECEIPT=Join-Path $dest 'r13-uses.json'
        & $python scripts/bench_v5_replay.py research/v5/raw/r13-boss.jsonl --arm oracle node --warmups 0 --repeats 1 --out "$dest/oracle-r13.jsonl"
        $env:ASH_V6_WAVE_RECEIPT=Join-Path $dest 'hidden-uses.json'
        node scripts/capture_v5_hidden.mjs research/v5/raw/hidden-panel/request.json research/v5/raw/hidden-panel/results.jsonl "$dest/oracle-hidden.json"
        [Environment]::SetEnvironmentVariable('NODE_OPTIONS',$previous['NODE_OPTIONS'])
    }
    if ($Panel -in 'All','Builds') {
        & $python scripts/bench_v6_builds.py --out "$dest/variants" > "$dest/builds.jsonl"
    }
    if ($Panel -in 'All','Battle') {
        & $python scripts/bench_v5_events.py $binary --cpu 16 --pairs 5 > "$dest/events.jsonl"
        & $python scripts/bench_v6_cuda_battle.py --binary $binary --threads 6 --cpus 0 2 4 6 8 10 --repeats 7 > "$dest/cuda-final.jsonl"
        $env:PATH=(($env:PATH -split ';' | Where-Object {$_ -and !(Test-Path (Join-Path $_ 'node.exe'))}) -join ';')
        if (Get-Command node.exe -ErrorAction SilentlyContinue) {throw 'Node still on PATH'}
        & $python scripts/bench_v6_resident.py --binary $binary --extension $extension @baseArgs > "$dest/resident.jsonl"
        $env:PATH=$previous['PATH']
    }
    if ($Panel -in 'All','Learner') {
        if ($Panel -eq 'Learner') {cargo build --offline --locked --release -p ash-sim --target-dir "$dest/build"}
        foreach ($course in 'r13','early') {
            $run=Join-Path $dest "deterministic-$course"
            & $python scripts/bench_v6_ppo.py $course --out $run --checkpoint $Model --library $V5Dll --pairs 3 --deterministic-training
            $ref=if ($course -eq 'r13') {'ppo-active-strict'} else {'ppo-early'}
            & $python scripts/archive_v6_training.py $run "$dest/archive-$course" --reference "research/v5/raw/$ref/results.jsonl"
        }
        & $python scripts/verify_v6_courses.py --checkpoint $Model --out "$dest/courses" > "$dest/courses.jsonl"
        & $python scripts/replay_v6_courses.py "$dest/courses" $binary --out "$dest/course-oracle" > "$dest/course-replays.jsonl"
        if (!$HeldoutCandidate) {$HeldoutCandidate="$dest/deterministic-r13/0-packed/latest.pt"}
        & $python -m ash_rl.competitive_eval $HeldoutCandidate --incumbent $Model --survival-tolerance 0 --opponent bot --opponent $Model --seed 2000060000 --games 8 --batch 4 --rotate-seats --device cuda --out "$dest/heldout"
        $env:PATH=(($env:PATH -split ';' | Where-Object {$_ -and !(Test-Path (Join-Path $_ 'node.exe'))}) -join ';')
        if (Get-Command node.exe -ErrorAction SilentlyContinue) {throw 'Node still on PATH'}
        & $python -m ash_rl.tactical_bc --data-dir runs/v4-local2/train --checkpoint-dir "$dest/offline-bc" --device cuda --model-preset small_4m --epochs 1 --batch-size 64 *> "$dest/offline-bc.log"
        & $python scripts/score_bot_shard.py $Model runs/v4-local2/test --training-shard runs/v4-local2/train > "$dest/bc-score.json"
    }
} finally {
    foreach ($name in $names) {[Environment]::SetEnvironmentVariable($name,$previous[$name])}
}
