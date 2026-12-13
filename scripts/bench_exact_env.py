"""Time full Node matches with a READY-first policy or a frozen greedy checkpoint."""

import argparse
import json
import time
from collections import defaultdict
from contextlib import closing
from pathlib import Path
from statistics import median

import numpy as np
import torch

from ash_core import tactical_schema as tac
from ash_rl.competitive_rollout import nonforced, pinned_competitive_mode
from ash_rl.personal_outcome import score_terminal
from ash_rl.run_manifest import file_hash
from ash_rl.tactical_model import load_tactical_policy
from ash_sim.tactical_env import StrongholdTacticalEnv


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--seed", type=int, default=1_960_070_101)
    p.add_argument(
        "--checkpoint", type=Path, help="Run this greedy tactical policy from R1 against three Bots"
    )
    p.add_argument("--device", default="cpu")
    args = p.parse_args()
    if args.repeats < 1:
        p.error("Expected at least one measured run")
    mode, rules, encoding = pinned_competitive_mode()
    device = torch.device(args.device)
    policy = (
        load_tactical_policy(args.checkpoint, device, expected_encoding=encoding).eval()
        if args.checkpoint
        else None
    )
    stages = ("R1-R5", "R6-R10", "R11-R14", "Boss", "hidden_Boss")
    valid, boss_games, survival, shares = 0, 0, [], []
    latencies: dict[str, list[float]] = defaultdict(list)
    matches, actions = [], []
    with closing(StrongholdTacticalEnv(mode, exact_engine=True, wait_full_match=True)) as env:
        for i in range(args.repeats + 1):
            started = time.perf_counter()
            frame, actor, info = env.reset(args.seed + i)
            done = False
            while not done:
                fields = tac.unpack_tactical_binary_batch(frame[None], device)
                legal = fields["primary_mask"][0]
                if policy is not None:
                    with torch.inference_mode():
                        chosen = policy(fields, deterministic=True)[0][0].tolist()
                    primary, slot, direction = chosen
                else:
                    primary, slot, direction = ready_action(fields, legal)
                r = round(float(frame[:4].view("<f4")[0]) * 15)
                is_boss = bool(frame[4:8].view("<f4")[0])
                stage = (
                    ("hidden_Boss" if r == 15 else "Boss")
                    if is_boss
                    else ("R1-R5" if r <= 5 else "R6-R10" if r <= 10 else "R11-R14")
                )
                if i:
                    valid += nonforced(frame, primary)
                t0 = time.perf_counter()
                frame, actor, _, done, info = env.step(primary, slot, direction)
                elapsed = time.perf_counter() - t0
                if not info["exec_ok"]:
                    raise ValueError(f"Rejected benchmark action {primary}, seed {args.seed + i}")
                if i:
                    latencies[stage].append(elapsed)
                    actions.append(elapsed)
            outcomes = score_terminal(frame, actor, info, mode.num_seats)
            if i:
                matches.append(time.perf_counter() - started)
                boss_games += bool(frame[4:8].view("<f4")[0])
                survival.append(outcomes[0].alive)
                shares.append(outcomes[0].competitive_share)
    print(
        json.dumps(
            dict(
                backend="node_exact",
                policy=file_hash(args.checkpoint) if args.checkpoint else "ready_first",
                learner_seats=[0],
                rules=rules,
                repeats=args.repeats,
                first_measured_seed=args.seed + 1,
                steps=len(actions),
                nonforced_decisions=valid,
                matches_per_s=len(matches) / sum(matches),
                nonforced_per_s=valid / sum(matches),
                environment_steps_per_s=len(actions) / sum(actions),
                boss_reaching_games=boss_games,
                boss_reaching_games_per_s=boss_games / sum(matches),
                survival=sum(survival) / len(matches),
                unconditional_share=sum(shares) / len(matches),
                median_match_s=median(matches),
                match_wall_s=matches,
                by_decision_round={
                    k: dict(
                        decisions=len(latencies[k]),
                        step_seconds=sum(latencies[k]),
                        **{
                            f"p{p}_ms": float(np.percentile(latencies[k], p)) * 1000
                            if latencies[k]
                            else None
                            for p in (50, 95, 99)
                        },
                    )
                    for k in stages
                },
            )
        )
    )


def ready_action(fields, legal):
    primary = tac.TACTICAL_READY if legal[tac.TACTICAL_READY] else int(legal.nonzero()[0].item())
    slot = 0
    if tac.is_place_primary(primary):
        slot = int(
            fields["place_tile_mask"][0, primary - tac.TACTICAL_PLACE_BASE].nonzero()[0].item()
        )
    elif tac.is_equip_primary(primary):
        slot = int(
            fields["equip_target_mask"][0, primary - tac.TACTICAL_EQUIP_BASE].nonzero()[0].item()
        )
    return primary, slot, 0


if __name__ == "__main__":
    main()
