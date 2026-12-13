"""Small R1 evaluations with the same seats, opponents, seeds and policy batch size."""

import argparse
import json
import os
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import psutil
import torch

from ash_rl.competitive_rollout import pinned_competitive_mode, play_batch
from ash_rl.run_manifest import file_hash
from ash_rl.tactical_model import load_tactical_policy


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("v4", type=Path, help="Local V4 bundle with model/ and curricula/ checkpoints")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--cpus", type=int, nargs="+")
    p.add_argument("--eval-seed", type=int, default=2_000_114_000)
    p.add_argument("--games", type=int, default=2)
    args = p.parse_args()
    if args.games < 1 or not 2_000_000_000 <= args.eval_seed < 2**32 - args.games:
        p.error("Use held-out seeds and a positive game count")
    if args.cpus:
        psutil.Process().cpu_affinity(args.cpus)
    args.out.mkdir(parents=True, exist_ok=False)
    model = args.v4 / "model/v4_bc_best.pt"
    bc_hash = file_hash(model)
    if bc_hash != "e3642ece3584bfbb96c42095665ce3ba39cbb760229f29f55d91019e222c38fc":
        raise ValueError("Expected the accepted 111,215-label BC checkpoint")
    models = {"bc": model}
    env = os.environ | dict(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", UV_THREADPOOL_SIZE="1")
    for label, flags in (
        ("direct-r1", []),
        (
            "bc-r4-to-r2",
            ["--init-policy", str(model), "--reward", "R4", "--shaping-decisions", "256"],
        ),
    ):
        path = args.out / label
        cmd = [
            sys.executable,
            "-m",
            "ash_rl.competitive_ppo",
            "--run-dir",
            str(path),
            "--seed",
            "97317",
            "--device",
            "cuda",
            "--model",
            "small_4m",
            "--epochs",
            "2",
            "--minibatch",
            "32",
            "--reward",
            "R2",
            "--learner-seats",
            "1",
            "--reuse-workers",
            "--max-updates",
            "3",
            "--games-per-update",
            "2",
            "--snapshot-every",
            "0",
            "--training-graph",
            "--audit-tape",
            *flags,
        ]
        with (args.out / f"{label}.log").open("w", encoding="utf8") as f:
            subprocess.run(cmd, stdout=f, check=True, env=env)
        models[label] = path / "latest.pt"
    for label in ("r1", "r11", "four"):
        models["bc-" + label] = args.v4 / "curricula" / label / "latest.pt"
    device = torch.device("cuda")
    mode, rules, encoding = pinned_competitive_mode()
    bc = load_tactical_policy(model, device, expected_encoding=encoding).eval()
    for label, path in models.items():
        policy = load_tactical_policy(path, device, expected_encoding=encoding).eval()
        for opponent, actor in (("native-bots", None), ("frozen-bc", bc)):
            seeds = list(range(args.eval_seed, args.eval_seed + args.games))
            start = perf_counter()
            games = play_batch(
                policy, mode, seeds, (0,), [actor] * len(seeds), deterministic=True, collect=True
            )
            wall = perf_counter() - start
            with (args.out / "matrix.jsonl").open("a", encoding="utf8") as f:
                for g in games:
                    tr = g.trajectories[0]
                    out = g.outcomes[0]
                    print(
                        json.dumps(
                            dict(
                                candidate=label,
                                checkpoint=file_hash(path),
                                opponent=opponent,
                                opponent_sha256=bc_hash if actor else None,
                                seed=g.seed,
                                rules=rules,
                                encoding=encoding,
                                seat=0,
                                batch_wall_s=wall,
                                batch_games=len(games),
                                nonforced=tr.nonforced,
                                reached_r11=max(tr.rounds) >= 11 or out.reached_boss,
                                terminal_round=g.terminal_round,
                                victory=g.victory,
                                seats=[asdict(s) for s in g.outcomes],
                            )
                        ),
                        file=f,
                    )


if __name__ == "__main__":
    main()
