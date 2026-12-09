"""Exercise a persistent exact worker for a wall-clock interval on recorded actions."""

import argparse
import json
import os
import time
from contextlib import closing
from dataclasses import asdict
from pathlib import Path

import psutil

from ash_rl.competitive_rollout import CompetitiveWorkers, pinned_competitive_mode
from ash_rl.personal_outcome import score_terminal


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("records", type=Path)
    p.add_argument("--seconds", type=int, default=900)
    args = p.parse_args()
    panel = [json.loads(x) for x in args.records.read_text(encoding="utf-8").splitlines()]
    mode, rules, encoding = pinned_competitive_mode()
    if not panel or args.seconds <= 0:
        p.error("Supply complete replay records and a positive duration")
    start = time.monotonic()
    count = 0
    with closing(CompetitiveWorkers(1)) as pool:
        while time.monotonic() - start < args.seconds:
            r = panel[count % len(panel)]
            assert (r["rules"], r["encoding"]) == (rules, encoding)
            env = pool.environment(0, mode, tuple(r["controlled_seats"]), 1)
            _, active, _ = env.reset(r["seed"])
            for i, (seat, *action) in enumerate(r["actions"]):
                assert active == seat
                frame, active, _, done, info = env.step(*action)
                assert info["exec_ok"] and done == (i + 1 == len(r["actions"]))
            assert [asdict(s) for s in score_terminal(frame, seat, info, mode.num_seats)] == r[
                "seats"
            ]
            assert info["victory"] == r["victory"]
            children = [
                p for p in psutil.Process(os.getpid()).children() if Path(p.exe()).name == "node"
            ]
            if len(children) != 1:
                raise RuntimeError("Expected exactly one persistent Node worker")
            node = children[0]
            count += 1
            print(
                json.dumps(
                    dict(
                        games=count,
                        seed=r["seed"],
                        elapsed_s=time.monotonic() - start,
                        actions=len(r["actions"]),
                        pid=node.pid,
                        rss=node.memory_info().rss,
                        fds=node.num_fds(),
                    )
                ),
                flush=True,
            )
    assert not [p for p in psutil.Process().children() if Path(p.exe()).name == "node"]


if __name__ == "__main__":
    main()
