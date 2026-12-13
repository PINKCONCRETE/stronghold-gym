"""Short disjoint-seed R2 experiments from one BC checkpoint; score every candidate from R1."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import psutil

from ash_rl.run_manifest import file_hash


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--eval-games", type=int, default=12)
    p.add_argument("--updates", type=int, default=3)
    p.add_argument("--batch-games", type=int, default=2)
    p.add_argument("--train-seed", type=int, default=97317)
    p.add_argument("--cpus", type=int, nargs="+", help="CPU affinity inherited by all actors")
    p.add_argument("--eval-seed", type=int, default=2_000_114_000)
    p.add_argument(
        "--score-existing",
        action="store_true",
        help="Score completed training and reuse matching completed evaluations",
    )
    args = p.parse_args()
    if args.updates < 2 or min(args.batch_games, args.eval_games) < 1:
        p.error("Invalid small-run budget")
    args.out.mkdir(parents=True, exist_ok=args.score_existing)
    if args.cpus:
        psutil.Process().cpu_affinity(args.cpus)
    env = os.environ | dict(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", UV_THREADPOOL_SIZE="1")

    def run(label, module, flags):
        with (args.out / (label + ".log")).open("w", encoding="utf8") as stream:
            subprocess.run(
                [sys.executable, "-m", module, *map(str, flags)], stdout=stream, check=True, env=env
            )
        print(label, flush=True)

    groups = {
        "solo": (1, ["--curriculum"]),
        "r1": (1, []),
        "r11": (1, ["--handover", 11, args.updates - 1]),
        "r13": (1, ["--handover", 13, args.updates - 1]),
        "two": (2, []),
        "four": (4, []),
    }
    common = [
        "--init-policy",
        args.checkpoint,
        "--device",
        "cuda",
        "--model",
        "small_4m",
        "--reward",
        "R2",
        "--games-per-update",
        args.batch_games,
        "--reuse-workers",
        "--epochs",
        2,
        "--minibatch",
        32,
        "--seed",
        args.train_seed,
        "--max-updates",
        args.updates,
        "--snapshot-every",
        0,
        "--loss-metrics",
        "--training-graph",
    ]
    candidates = {"bc": args.checkpoint}
    for name, (seats, flags) in groups.items():
        if args.score_existing:
            spec = json.loads((args.out / (name + ".log")).read_bytes().splitlines()[0])["spec"]
            metrics = [
                json.loads(s) for s in (args.out / name / "metrics.jsonl").read_bytes().splitlines()
            ]
            handover = [int(name[1:]), args.updates - 1] if name in ("r11", "r13") else None
            if (
                spec["parent_sha256"] != file_hash(args.checkpoint)
                or spec["seed"] != args.train_seed
                or spec["learner_seats"] != seats
                or spec["games_per_update"] != args.batch_games
                or bool(spec["curriculum"]) != (name == "solo")
                or spec.get("handover") != handover
                or spec.get("reward") != "R2"
                or spec["model"] != "small_4m"
                or not spec.get("training_graph")
                or len(metrics) != args.updates
                or [r["update"] for r in metrics] != list(range(1, 1 + args.updates))
                or not (args.out / name / "latest.pt").is_file()
            ):
                raise ValueError(f"Incompatible training run {name}")
        else:
            run(
                name,
                "ash_rl.competitive_ppo",
                ["--run-dir", args.out / name, "--learner-seats", seats, *common, *flags],
            )
        candidates[name] = args.out / name / "latest.pt"
    report = {}
    for name, ckpt in candidates.items():
        target = args.out / f"eval-{name}"
        report_file = target / "report.json"
        if args.score_existing and report_file.is_file():
            stored = json.loads(report_file.read_bytes())
            if (
                stored["candidate"]["sha256"] != file_hash(ckpt)
                or stored["seed"] != args.eval_seed
                or stored["candidate"]["games"] != args.eval_games
                or stored["opponents"] != ["bot"]
                or stored["learner_seat"] != "rotating"
                or stored["start_round"] != 1
            ):
                raise ValueError(f"Incompatible evaluation {name}")
        else:
            run(
                f"score-{name}",
                "ash_rl.competitive_eval",
                [
                    ckpt,
                    "--out",
                    target,
                    "--device",
                    "cuda",
                    "--seed",
                    args.eval_seed,
                    "--games",
                    args.eval_games,
                    "--batch",
                    args.batch_games,
                    "--rotate-seats",
                    "--opponent",
                    "bot",
                    "--replays",
                ],
            )
        rows = [json.loads(s) for s in (target / "candidate.jsonl").read_text().splitlines()]
        seats = sorted((r["seed"], r["learner_seat"]) for r in rows)
        if seats != [(args.eval_seed + i, i % 4) for i in range(args.eval_games)]:
            raise ValueError(f"Evaluation seeds or rows changed in {target}")
        report[name] = [
            {**r["seats"][r["learner_seat"]], "seed": r["seed"], "seat": r["learner_seat"]}
            for r in rows
        ]
    (args.out / "heldout-seats.json").write_text(json.dumps(report, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
