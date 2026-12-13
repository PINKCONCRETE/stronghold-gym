"""Exercise a persistent exact worker for a wall-clock interval on recorded actions."""

import argparse
import json
import os
import shutil
import subprocess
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
    p.add_argument("--match-library", type=Path)
    p.add_argument("--cpus", type=int, nargs="+")
    p.add_argument("--monitor-gpu", action="store_true")
    p.add_argument(
        "--controlled-seat",
        type=int,
        choices=range(4),
        help="Select only this single-seat configuration to keep a single Node PID",
    )
    args = p.parse_args()
    if args.cpus:
        psutil.Process().cpu_affinity(args.cpus)
    smi = shutil.which("nvidia-smi") if args.monitor_gpu else None
    panel = [json.loads(x) for x in args.records.read_text(encoding="utf-8").splitlines()]
    if args.controlled_seat is not None:
        panel = [r for r in panel if r["controlled_seats"] == [args.controlled_seat]]
    mode, rules, encoding = pinned_competitive_mode()
    if not panel or args.seconds <= 0:
        p.error("Supply complete replay records and a positive duration")
    start = time.monotonic()
    count = 0
    previous = None
    with closing(CompetitiveWorkers(1, args.match_library)) as pool:
        while time.monotonic() - start < args.seconds:
            r = panel[count % len(panel)]
            assert (r["rules"], r["encoding"]) == (rules, encoding)
            start_round = r.get("start_round", 1)
            env = pool.environment(
                0, mode, tuple(r["controlled_seats"]), r.get("requested_start_round", start_round)
            )
            _, active, reset = env.reset(r["seed"])
            assert reset["start_round"] == start_round
            for i, (seat, *action) in enumerate(r["actions"]):
                assert active == seat
                frame, active, _, done, info = env.step(*action)
                assert info["exec_ok"] and done == (i + 1 == len(r["actions"]))
            assert [asdict(s) for s in score_terminal(frame, seat, info, mode.num_seats)] == r[
                "seats"
            ]
            assert info["victory"] == r["victory"]
            children = [
                p for p in psutil.Process(os.getpid()).children() if Path(p.exe()).stem == "node"
            ]
            if len(children) != 1:
                raise RuntimeError("Expected exactly one persistent Node worker")
            node = children[0]
            settings = tuple(r["controlled_seats"])
            if previous is not None and previous[0] == settings and previous[1] != node.pid:
                raise RuntimeError("Node PID changed without a worker configuration change")
            previous = settings, node.pid
            count += 1
            print(
                json.dumps(
                    dict(
                        games=count,
                        seed=r["seed"],
                        elapsed_s=time.monotonic() - start,
                        actions=len(r["actions"]),
                        pid=node.pid,
                        workers=len(children),
                        node_threads=node.num_threads(),
                        device_used_mib=int(
                            subprocess.check_output(
                                [
                                    smi,
                                    "-i",
                                    "0",
                                    "--query-gpu=memory.used",
                                    "--format=csv,noheader,nounits",
                                ],
                                text=True,
                            ).strip()
                        )
                        if smi
                        else None,
                        rss=node.memory_info().rss,
                        **(
                            {"handles": node.num_handles()}
                            if os.name == "nt"
                            else {"fds": node.num_fds()}
                        ),
                    )
                ),
                flush=True,
            )
    assert not [p for p in psutil.Process().children() if Path(p.exe()).stem == "node"]


if __name__ == "__main__":
    main()
