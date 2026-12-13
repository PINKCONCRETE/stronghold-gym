"""Run full-match course smoke tests with the accepted BC, including a failed R13 reset."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import psutil


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--checkpoint", type=Path, default=Path("runs/v4-local2/model/v4_bc_best.pt"))
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    psutil.Process().cpu_affinity([0, 2, 4, 6, 8, 10])
    env = os.environ | dict(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", UV_THREADPOOL_SIZE="1")
    base = [
        sys.executable,
        "-m",
        "ash_rl.competitive_ppo",
        "--init-policy",
        str(args.checkpoint),
        "--model",
        "small_4m",
        "--device",
        "cuda",
        "--epochs",
        "2",
        "--minibatch",
        "32",
        "--snapshot-every",
        "0",
        "--reuse-workers",
        "--audit-tape",
        "--save-replays",
        "--loss-metrics",
        "--packed-actor-readback",
        "--deterministic-training",
    ]
    for name, seed, seats, updates, flags in (
        ("reject-r13", 97318, 1, 1, ["--handover", "13", "1", "--require-handover"]),
        ("r11", 97319, 1, 2, ["--handover", "11", "1", "--require-handover", "--reward", "R2"]),
        ("shaping", 96321, 1, 2, ["--reward", "R4", "--shaping-decisions", "32"]),
        ("selfplay", 98321, 4, 1, ["--reward", "R2"]),
    ):
        path = args.out / name
        cmd = [
            *base,
            "--seed",
            str(seed),
            "--learner-seats",
            str(seats),
            "--games-per-update",
            "1" if name == "reject-r13" else "2",
            "--max-updates",
            str(updates),
            "--run-dir",
            str(path),
            *flags,
        ]
        log = args.out / f"{name}.log"
        with log.open("w", encoding="utf8") as f:
            exit_code = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env=env).returncode
        if name == "reject-r13":
            if (
                exit_code == 0
                or (path / "latest.pt").exists()
                or "Did not reach the requested start for seed 97318"
                not in log.read_text(encoding="utf8")
            ):
                raise ValueError("Expected a clean rejection before training")
        else:
            if exit_code:
                raise RuntimeError(f"Course failed: {name}, see {log}")
            rows = [json.loads(s) for s in (path / "metrics.jsonl").read_text().splitlines()]
            if len(rows) != updates or not (path / "latest.pt").is_file():
                raise ValueError("Incomplete course")
            if name == "r11" and [[m["start_round"] for m in r["matches"]] for r in rows] != [
                [11, 11],
                [1, 1],
            ]:
                raise ValueError("R11/R1 course changed")
        print(json.dumps(dict(course=name, exit_code=exit_code, command=cmd[1:])), flush=True)


if __name__ == "__main__":
    main()
