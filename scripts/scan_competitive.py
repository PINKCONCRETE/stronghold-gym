"""Compare complete-match learner throughput after one warmup update per configuration."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from ash_rl.competitive_ppo import PRESETS


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--model", choices=PRESETS, default="small_4m")
    p.add_argument("--games", nargs="+", type=int, default=[2, 4, 8])
    p.add_argument("--minibatches", nargs="+", type=int, default=[32, 64])
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--device", default="cuda")
    p.add_argument("--bf16", action="store_true")
    args = p.parse_args()
    if min(args.games + args.minibatches + [args.repeats]) < 1:
        p.error("Expected positive dimensions")
    args.out.mkdir(parents=True, exist_ok=False)
    with (args.out / "hardware.txt").open("w", encoding="utf-8") as stream:
        subprocess.run([sys.executable, "-m", "ash_rl.diagnostics"], stdout=stream, check=True)
    results = []
    for games in args.games:
        for minibatch in args.minibatches:
            path = args.out / f"g{games}-mb{minibatch}"
            command = [
                sys.executable,
                "-m",
                "ash_rl.competitive_ppo",
                "--model",
                args.model,
                "--run-dir",
                str(path),
                "--games-per-update",
                str(games),
                "--minibatch",
                str(minibatch),
                "--device",
                args.device,
                "--decisions",
                str(10**9),
                "--max-updates",
                str(args.repeats + 1),
                "--snapshot-every",
                "0",
            ]
            if args.bf16:
                command.append("--bf16")
            subprocess.run(command, check=True)
            rows = [json.loads(line) for line in (path / "metrics.jsonl").read_text().splitlines()][
                1:
            ]
            seconds = sum(row["elapsed_s"] for row in rows)
            samples = sum(row["learner_decisions"] for row in rows)
            latency = np.quantile([r["elapsed_s"] for r in rows], [0.5, 0.95])
            result = dict(
                games_per_update=games,
                minibatch=minibatch,
                model=args.model,
                device=args.device,
                bf16=args.bf16,
                measured_updates=len(rows),
                learner_decisions=samples,
                end_to_end_steps_s=samples / seconds,
                update_cycle_p50_s=latency[0],
                update_cycle_p95_s=latency[1],
                rollout_seconds=sum(r["rollout_s"] for r in rows),
                ppo_update_seconds=sum(r["update_s"] for r in rows),
            )
            results.append(result)
            results.sort(key=lambda r: r["end_to_end_steps_s"], reverse=True)
            (args.out / "scan.json").write_text(
                json.dumps(results, indent=2) + "\n", encoding="utf-8"
            )
            print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
