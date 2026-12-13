"""Replay V3 full-match JSONL evidence on the frozen Node referee."""

import argparse
import json
from contextlib import closing
from dataclasses import asdict
from pathlib import Path
from typing import Any

from ash_rl.competitive_rollout import pinned_competitive_mode
from ash_rl.personal_outcome import score_terminal
from ash_rl.stronghold_bench import _legal
from ash_sim.tactical_env import StrongholdTacticalEnv


def verify(record: dict[str, Any]) -> None:
    mode, rules, encoding = pinned_competitive_mode()
    if record["rules"] != rules or record["encoding"] != encoding:
        raise ValueError("Replay rules or observation/action encoding mismatch")
    with closing(
        StrongholdTacticalEnv(
            mode,
            controlled_seats=record["controlled_seats"],
            exact_engine=True,
            wait_full_match=True,
        )
    ) as env:
        frame, active, reset = env.reset(record["seed"])
        done = False
        if reset["seed"] != record["seed"] or len(record["actions"]) != record["decisions"]:
            raise ValueError("Incomplete or mismatched action record")
        for step, (seat, p, s, d) in enumerate(record["actions"]):
            if done or seat != active or not _legal(frame, (p, s, d)):
                raise ValueError(f"First invalid seat/action at decision {step}")
            frame, active, _, done, info = env.step(p, s, d)
            if not info["exec_ok"]:
                raise ValueError(f"First rejected action at decision {step}")
        if not done:
            raise ValueError("Action prefix ended before settlement")
        rows = score_terminal(frame, seat, info, mode.num_seats)
        if [asdict(r) for r in rows] != record["seats"] or info["victory"] != record["victory"]:
            raise ValueError("Replayed terminal mismatch")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("records", type=Path)
    args = p.parse_args()
    count = 0
    with args.records.open(encoding="utf-8") as stream:
        for line in stream:
            verify(json.loads(line))
            count += 1
    if not count:
        raise ValueError("Empty replay panel")
    print(f"Verified {count} complete exact matches")


if __name__ == "__main__":
    main()
