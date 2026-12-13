"""Alternate complete training processes and reject any difference in sampled work."""

import argparse
import json
import os
import sys
from pathlib import Path
from time import perf_counter

import psutil
from bench_complete_updates import measured_process


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("workload", choices=["r13", "early"])
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--library", type=Path)
    p.add_argument("--pairs", type=int, default=3)
    p.add_argument(
        "--parallel-fields",
        action="store_true",
        help="Include independent all-Bot normal fields and packed inference in the R13 candidate",
    )
    p.add_argument("--cpus", type=int, nargs="+")
    p.add_argument("--lookahead", action="store_true", help="Prefill a second group in R13")
    p.add_argument("--headless", action="store_true", help="Omit unconsumed renderer messages")
    p.add_argument("--balanced", action="store_true", help="Offload half of the normal fields")
    p.add_argument(
        "--learner-fields",
        action="store_true",
        help="Offload isolated normal fields after handover as well",
    )
    p.add_argument(
        "--compare-split",
        action="store_true",
        help="Run the optimized single-field assignment as the matched control",
    )
    p.add_argument("--seed", type=int)
    p.add_argument("--updates", type=int)
    args = p.parse_args()
    late = args.workload == "r13"
    if args.balanced and not args.parallel_fields:
        p.error("--balanced requires parallel fields")
    if args.learner_fields and not (args.headless and args.parallel_fields):
        p.error("Learner fields require an exact headless parallel runner")
    if args.compare_split and not args.balanced:
        p.error("--compare-split requires --balanced")
    if args.pairs < 1 or (late and not (args.library and args.checkpoint)):
        p.error("R13 requires a library and BC checkpoint; use positive pairs")
    if args.cpus:
        psutil.Process().cpu_affinity(args.cpus)
    args.out.mkdir(parents=True, exist_ok=False)
    base = [
        sys.executable,
        "-m",
        "ash_rl.competitive_ppo",
        "--seed",
        str(args.seed if args.seed is not None else (97317 if late else 99331)),
        "--device",
        "cuda",
        "--model",
        "small_4m",
        "--minibatch",
        "32",
        "--reward",
        "R2",
        "--epochs",
        "2",
        "--reuse-workers",
        "--learner-seats",
        "1" if late else "4",
        "--games-per-update",
        "2" if late else "4",
        "--max-updates",
        str(args.updates or (2 if late else 3)),
        "--snapshot-every",
        "0",
        "--loss-metrics",
        "--audit-tape",
        "--training-graph",
    ]
    if late:
        base += [
            "--handover",
            "13",
            "2",
            "--match-library",
            str(args.library),
            "--init-policy",
            str(args.checkpoint),
        ]
    env = os.environ | dict(
        OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", UV_THREADPOOL_SIZE="1", ASH_V5_BATTLE="0"
    )
    ref = None
    for pair in range(args.pairs):
        for arm in ["base", "candidate"] if pair % 2 == 0 else ["candidate", "base"]:
            path = args.out / f"{pair}-{arm}"
            command = [*base, "--run-dir", str(path)]
            child_env = env | dict(
                ASH_V5_PARALLEL_FIELDS="0", ASH_V5_HEADLESS="0", ASH_V5_SPATIAL="0"
            )
            if arm == "candidate" or args.compare_split:
                if late:
                    command.append(
                        "--lookahead-handover" if args.lookahead else "--prefetch-handover"
                    )
                else:
                    command.append("--exact-graph-inference")
                if late and args.parallel_fields:
                    child_env["ASH_V5_PARALLEL_FIELDS"] = "1"
                    command.append("--exact-graph-inference")
                if args.headless:
                    child_env["ASH_V5_HEADLESS"] = "1"
            child_env["ASH_V5_LEARNER_FIELDS"] = str(
                int(arm == "candidate" and args.learner_fields)
            )
            child_env["ASH_V5_FIELD_GROUP"] = (
                "balanced" if arm == "candidate" and args.balanced else "single"
            )
            with path.with_suffix(".log").open("w", encoding="utf8") as log:
                start = perf_counter()
                measured_process(command, path, log, child_env)
                process_s = perf_counter() - start
            rows = [json.loads(s) for s in (path / "metrics.jsonl").read_text().splitlines()]
            work = [[r[k] for k in ("tape_sha256", "matches", "optimizer_samples")] for r in rows]
            valid = ref is None or work == ref
            if ref is None:
                ref = work
            with (args.out / "results.jsonl").open("a", encoding="utf8") as f:
                print(
                    json.dumps(
                        dict(
                            workload=args.workload,
                            arm=arm,
                            pair=pair,
                            process_s=process_s,
                            equal_work=valid,
                            affinity=psutil.Process().cpu_affinity(),
                            command=command[1:],
                            parallel_fields=child_env["ASH_V5_PARALLEL_FIELDS"],
                            headless=child_env["ASH_V5_HEADLESS"],
                            field_group=child_env["ASH_V5_FIELD_GROUP"],
                            learner_fields=child_env["ASH_V5_LEARNER_FIELDS"],
                            updates=rows,
                        )
                    ),
                    file=f,
                )
            if not valid:
                raise ValueError(
                    f"Changed actions, frames, settlements or optimizer work in {path}"
                )


if __name__ == "__main__":
    main()
