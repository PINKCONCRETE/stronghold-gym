"""Compare packed actor readback on the successful V5 training workloads."""

import argparse
import json
import os
import sys
from pathlib import Path
from time import perf_counter

import psutil
import torch
from bench_complete_updates import measured_process


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("workload", choices=("early", "r13"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, default=Path("runs/v4-local2/model/v4_bc_best.pt"))
    p.add_argument("--library", type=Path, default=Path("runs/v5/build/release/ash_match.dll"))
    p.add_argument("--pairs", type=int, default=3)
    p.add_argument("--cpus", type=int, nargs="+", default=[0, 2, 4, 6, 8, 10])
    p.add_argument("--deterministic-training", action="store_true")
    args = p.parse_args()
    if args.pairs < 1:
        p.error("expected positive pairs")
    psutil.Process().cpu_affinity(args.cpus)
    args.out.mkdir(parents=True, exist_ok=False)
    late = args.workload == "r13"
    panel = "ppo-active-strict" if late else "ppo-early"
    reference = next(
        row
        for row in map(
            json.loads, Path(f"research/v5/raw/{panel}/results.jsonl").read_text().splitlines()
        )
        if row["arm"] == "candidate"
    )["updates"]
    command = [
        sys.executable,
        "-m",
        "ash_rl.competitive_ppo",
        "--seed",
        str(97319 if late else 99331),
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
        str(1 if late else 4),
        "--games-per-update",
        str(2 if late else 4),
        "--max-updates",
        str(1 if late else 3),
        "--snapshot-every",
        "0",
        "--loss-metrics",
        "--audit-tape",
        "--training-graph",
        "--exact-graph-inference",
    ]
    if args.deterministic_training:
        command.append("--deterministic-training")
    if late:
        command += [
            "--handover",
            "13",
            "2",
            "--require-handover",
            "--match-library",
            str(args.library),
            "--init-policy",
            str(args.checkpoint),
            "--lookahead-handover",
        ]
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith("ASH_V5_") and k != "ASH_MATCH_LIBRARY"
    }
    env.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", UV_THREADPOOL_SIZE="1")
    if late:
        env.update(
            ASH_V5_HEADLESS="1",
            ASH_V5_PARALLEL_FIELDS="1",
            ASH_V5_FIELD_GROUP="balanced",
            ASH_V5_LEARNER_FIELDS="1",
        )
    mismatches = []
    for pair in range(args.pairs):
        states = None
        for arm in ("v5", "packed") if pair % 2 == 0 else ("packed", "v5"):
            path = args.out / f"{pair}-{arm}"
            cmd = [*command, "--run-dir", str(path)]
            if arm == "packed":
                cmd.append("--packed-actor-readback")
            start = perf_counter()
            with path.with_suffix(".log").open("w", encoding="utf8") as log:
                measured_process(cmd, path, log, env)
            wall = perf_counter() - start
            rows = list(map(json.loads, (path / "metrics.jsonl").read_text().splitlines()))
            keys = (
                "tape_sha256",
                "matches",
                "nonforced_decisions",
                "learner_decisions",
                "optimizer_samples",
            )
            if len(rows) != len(reference) or any(
                row[k] != ref[k] for row, ref in zip(rows, reference, strict=True) for k in keys
            ):
                raise ValueError(f"Different workload from the archived successful panel: {path}")
            if late and any(m["start_round"] != 13 for row in rows for m in row["matches"]):
                raise ValueError(f"Failed handover in {path}")
            current = torch.load(path / "latest.pt", map_location="cpu", weights_only=True)[
                "model_state_dict"
            ]
            weight_diff = None
            if states is not None:
                if set(current) != set(states):
                    raise ValueError("Incompatible checkpoint keys")
                different = [k for k, t in current.items() if not torch.equal(t, states[k])]
                weight_diff = dict(
                    changed_tensors=len(different),
                    max_abs=max(
                        ((current[k] - states[k]).abs().max().item() for k in different), default=0
                    ),
                )
                if different:
                    mismatches.append((pair, weight_diff))
            states = current
            with (args.out / "results.jsonl").open("a", encoding="utf8") as out:
                print(
                    json.dumps(
                        dict(
                            workload=args.workload,
                            arm=arm,
                            pair=pair,
                            process_s=wall,
                            command=cmd[1:],
                            affinity=args.cpus,
                            updates=rows,
                            weight_diff=weight_diff,
                        )
                    ),
                    file=out,
                )
    if mismatches:
        raise ValueError(f"Final checkpoint differences in paired runs: {mismatches}")


if __name__ == "__main__":
    main()
