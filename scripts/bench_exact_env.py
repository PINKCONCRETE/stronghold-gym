"""Exact Node full-match decision timings on a reproducible READY-first legal policy."""

import argparse
import json
import time
from collections import defaultdict
from contextlib import closing
from statistics import median

import numpy as np
import torch

from ash_core import tactical_schema as tac
from ash_rl.competitive_rollout import pinned_competitive_mode
from ash_rl.personal_outcome import score_terminal
from ash_sim.tactical_env import StrongholdTacticalEnv


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--seed", type=int, default=1_960_070_101)
    args = p.parse_args()
    if args.repeats < 1:
        p.error("Expected at least one measured run")
    mode, rules, _ = pinned_competitive_mode()
    latencies: dict[str, list[float]] = defaultdict(list)
    matches, actions = [], []
    with closing(StrongholdTacticalEnv(mode, exact_engine=True, wait_full_match=True)) as env:
        for i in range(args.repeats + 1):
            started = time.perf_counter()
            frame, actor, info = env.reset(args.seed + i)
            done = False
            while not done:
                fields = tac.unpack_tactical_binary_batch(frame[None], torch.device("cpu"))
                legal = fields["primary_mask"][0]
                primary = (
                    tac.TACTICAL_READY
                    if legal[tac.TACTICAL_READY]
                    else int(legal.nonzero()[0].item())
                )
                slot = 0
                if tac.is_place_primary(primary):
                    slot = int(
                        fields["place_tile_mask"][0, primary - tac.TACTICAL_PLACE_BASE]
                        .nonzero()[0]
                        .item()
                    )
                elif tac.is_equip_primary(primary):
                    slot = int(
                        fields["equip_target_mask"][0, primary - tac.TACTICAL_EQUIP_BASE]
                        .nonzero()[0]
                        .item()
                    )
                stage = "early" if info["round"] <= 5 else "mid" if info["round"] <= 10 else "late"
                t0 = time.perf_counter()
                frame, actor, _, done, info = env.step(primary, slot, 0)
                elapsed = time.perf_counter() - t0
                if not info["exec_ok"]:
                    raise ValueError(f"Rejected benchmark action {primary}, seed {args.seed + i}")
                if i:
                    latencies[stage].append(elapsed)
                    actions.append(elapsed)
            score_terminal(frame, actor, info, mode.num_seats)
            if i:
                matches.append(time.perf_counter() - started)
    print(
        json.dumps(
            dict(
                backend="node_exact",
                policy="ready_first",
                learner_seats=[0],
                rules=rules,
                repeats=args.repeats,
                first_measured_seed=args.seed + 1,
                steps=len(actions),
                matches_per_s=len(matches) / sum(matches),
                environment_steps_per_s=len(actions) / sum(actions),
                median_match_s=median(matches),
                by_decision_round={
                    k: dict(
                        decisions=len(v),
                        p50_ms=1000 * np.median(v),
                        p95_ms=1000 * np.quantile(v, 0.95),
                    )
                    for k, v in latencies.items()
                },
            )
        )
    )


if __name__ == "__main__":
    main()
