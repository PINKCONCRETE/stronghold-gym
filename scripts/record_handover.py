"""Record a frozen Small BC policy from a real Bot handover through full settlement."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import torch

from ash_rl.competitive_rollout import pinned_competitive_mode, play_batch
from ash_rl.run_manifest import file_hash
from ash_rl.tactical_model import load_tactical_policy


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--seed", type=int, default=97319)
    p.add_argument("--round", type=int, default=13, choices=range(1, 15))
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    mode, rules, encoding = pinned_competitive_mode()
    policy = load_tactical_policy(
        args.checkpoint, torch.device(args.device), expected_encoding=encoding
    ).eval()
    started = perf_counter()
    (game,) = play_batch(
        policy,
        mode,
        [args.seed],
        (0,),
        [None],
        deterministic=True,
        collect=True,
        record_actions=True,
        start_round=args.round,
    )
    elapsed = perf_counter() - started
    record = dict(
        seed=game.seed,
        start_round=game.start_round,
        rules=rules,
        encoding=encoding,
        mode=mode.model_dump(mode="json"),
        policy_sha256=file_hash(args.checkpoint),
        controlled_seats=[0],
        actions=game.replay,
        decisions=game.decisions,
        seats=[asdict(s) for s in game.outcomes],
        victory=game.victory,
        terminal_round=game.terminal_round,
        boss_round_reached=game.boss_round_reached,
    )
    with args.out.open("x", encoding="utf8") as f:
        print(json.dumps(record), file=f)
    print(
        json.dumps(
            dict(
                workload="frozen_policy",
                device=args.device,
                seed=game.seed,
                seconds=elapsed,
                decisions=game.decisions,
                nonforced=game.trajectories[0].nonforced,
                tape_sha256=file_hash(args.out),
            )
        )
    )


if __name__ == "__main__":
    main()
