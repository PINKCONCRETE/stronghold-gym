"""Compare fresh and reused Node workers at every recorded decision boundary."""

import argparse
import json
from contextlib import closing
from dataclasses import asdict
from pathlib import Path

import numpy as np

from ash_rl.competitive_rollout import CompetitiveWorkers, pinned_competitive_mode
from ash_rl.personal_outcome import score_terminal
from ash_rl.stronghold_bench import _legal
from ash_sim.tactical_env import StrongholdTacticalEnv


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("records", type=Path)
    args = p.parse_args()
    mode, rules, encoding = pinned_competitive_mode()
    with closing(CompetitiveWorkers(1)) as pool:
        for line in args.records.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            assert (row["rules"], row["encoding"]) == (rules, encoding)
            seats = tuple(row["controlled_seats"])
            reused = pool.environment(0, mode, seats, 1)
            with closing(
                StrongholdTacticalEnv(
                    mode, controlled_seats=seats, exact_engine=True, wait_full_match=True
                )
            ) as fresh:
                tape = [env.reset(row["seed"]) for env in (fresh, reused)]
                for i, (seat, *action) in enumerate(row["actions"]):
                    assert fresh.decision_state()["digest"] == reused.decision_state()["digest"], (
                        row["seed"],
                        i,
                    )
                    np.testing.assert_array_equal(tape[0][0], tape[1][0])
                    assert all(s[1] == seat and _legal(s[0], tuple(action)) for s in tape)
                    tape = [env.step(*action) for env in (fresh, reused)]
                    for frame, _, _, done, info in tape:
                        assert info["exec_ok"] and done == (i + 1 == len(row["actions"]))
                        if done:
                            outcome = score_terminal(frame, seat, info, mode.num_seats)
                            assert [asdict(r) for r in outcome] == row["seats"]
                            assert info["victory"] == row["victory"]
                print(
                    json.dumps(
                        {
                            "seed": row["seed"],
                            "matched_digests": len(row["actions"]),
                            "terminal_match": True,
                        }
                    ),
                    flush=True,
                )


if __name__ == "__main__":
    main()
