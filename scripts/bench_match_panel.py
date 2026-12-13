"""Interleave identical full frozen-Bot matches in two resident, prewarmed Node processes."""

import argparse
import json
import os
import subprocess
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import psutil

from ash_rl.competitive_rollout import pinned_competitive_mode
from ash_rl.run_manifest import file_hash
from ash_rl.tactical_eval import rule_fingerprint


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--library", required=True, type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=88006)
    p.add_argument(
        "--parallel-teacher", action="store_true", help="Split independent Bot teacher fields"
    )
    p.add_argument("--warmups", type=int, default=2)
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument(
        "--perf-counters",
        action="store_true",
        help="Wrap each Linux worker in perf stat and save counters for its entire lifetime",
    )
    p.add_argument(
        "--cpus", type=int, nargs="+", help="Logical CPU affinity inherited by both workers"
    )
    args = p.parse_args()
    if min(args.warmups, args.repeats) < 1:
        p.error("require warmup and measured trials")
    if args.cpus:
        psutil.Process().cpu_affinity(args.cpus)
    mode, competitive_rules, encoding = pinned_competitive_mode()
    mode = mode.model_copy(update=dict(teammate_strategies=("legacy",), mode_id="mode_multi_abyss"))
    rules = rule_fingerprint(mode)
    job = dict(
        seed=args.seed,
        mode=mode.model_dump(mode="json"),
        loadout=mode.resolved_loadout(),
        diy=mode.resolved_diy(),
        rehearsal=2,
        record=True,
    )
    args.out.mkdir(parents=True, exist_ok=False)
    metadata = dict(
        parallel_teacher=args.parallel_teacher,
        rules=rules,
        competitive_rules=competitive_rules,
        encoding=encoding,
        library_sha256=file_hash(args.library),
        mode=job["mode"],
        seed=args.seed,
        warmups_per_arm=args.warmups,
        repeats=args.repeats,
        perf_counter_scope="worker lifetime including startup and warmups"
        if args.perf_counters
        else None,
        affinity=psutil.Process().cpu_affinity(),
    )
    (args.out / "manifest.json").write_text(json.dumps(metadata, indent=2), encoding="utf8")
    with ExitStack() as stack:
        workers = {}
        for arm in ("node", "hybrid"):
            env = os.environ.copy()
            env.pop("ASH_MATCH_LIBRARY", None)
            env.update(UV_THREADPOOL_SIZE="1", RAYON_NUM_THREADS="1", OMP_NUM_THREADS="1")
            if arm == "hybrid":
                env["ASH_MATCH_LIBRARY"] = str(args.library.resolve(strict=True))
                if args.parallel_teacher:
                    env.update(
                        ASH_V5_TEACHER_FIELDS="1",
                        ASH_V5_PARALLEL_FIELDS="1",
                        ASH_V5_FIELD_GROUP="balanced",
                    )
            cmd = ["node", "--v8-pool-size=1", str(Path(__file__).with_name("panel_worker.mjs"))]
            if args.perf_counters:
                cmd = [
                    "perf",
                    "stat",
                    "-x",
                    ",",
                    "-e",
                    "instructions,cycles,cache-references,cache-misses,branches,branch-misses",
                    "-o",
                    str(args.out / f"{arm}-perf.csv"),
                    "--",
                    *cmd,
                ]
            worker = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                encoding="utf8",
                env=env,
            )
            stack.enter_context(worker)
            stack.callback(worker.stdin.close)
            workers[arm] = worker
        control = None
        for i in range(args.warmups + args.repeats):
            for arm in ("node", "hybrid") if i % 2 == 0 else ("hybrid", "node"):
                w = workers[arm]
                w.stdin.write(json.dumps(job) + "\n")
                w.stdin.flush()
                row = json.loads(w.stdout.readline())
                tape = row.pop("tape")
                fields = row.pop("fields")
                work = (
                    row["hash"],
                    tape,
                    [
                        (f["stage"], f["round"], f["preview"], f["ticks"], f["equippedCasts"])
                        for f in fields
                    ],
                )
                if control is None:
                    control = work
                    (args.out / "actions.json").write_text(json.dumps(tape), encoding="utf8")
                if control != work:
                    raise ValueError(f"{arm} trial {i} changed the fixed workload")
                groups = defaultdict(list)
                for field in fields:
                    groups[field["stage"]].append(field)
                    if field["equippedCasts"]:
                        groups["equipped_skill"].append(field)
                phases = {}
                for k, v in groups.items():
                    elapsed = [f["ns"] / 1e6 for f in v]
                    phases[k] = dict(
                        equipped_casts=sum(f["equippedCasts"] for f in v),
                        ticks=sum(f["ticks"] for f in v),
                        fields=len(v),
                        step_ms=sum(elapsed),
                        **{
                            f"p{q}_field_ms": float(np.percentile(elapsed, q)) for q in (50, 95, 99)
                        },
                    )
                if args.seed == 88006 and set(phases) != {
                    "early",
                    "mid",
                    "late",
                    "boss",
                    "hidden_boss",
                    "equipped_skill",
                }:
                    raise ValueError(f"Incomplete default panel {list(phases)}")
                result = dict(
                    affinity=psutil.Process().cpu_affinity(),
                    arm=arm,
                    warmup=i < args.warmups,
                    trial=i,
                    seed=args.seed,
                    rules=rules,
                    encoding=encoding,
                    phases=phases,
                    **row,
                )
                with (args.out / "results.jsonl").open("a", encoding="utf8") as stream:
                    stream.write(json.dumps(result) + "\n")
                print(f"{arm} trial {i} {row['seconds']:.3f}s {row['labels']} labels", flush=True)


if __name__ == "__main__":
    main()
