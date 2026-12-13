"""Scale complete, exact R13 replays with the same four games in every measured batch."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, closing
from pathlib import Path
from time import perf_counter

import numpy as np
import psutil
from bench_v5_replay import replay

from ash_rl.competitive_rollout import pinned_competitive_mode
from ash_sim.tactical_env import StrongholdTacticalEnv


def batch(envs, pool, record, repeats):
    def run(env):
        return [replay(env, record) for _ in range(repeats)]

    start = perf_counter()
    groups = list(pool.map(run, envs))
    return perf_counter() - start, [r for group in groups for r in group]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tape", type=Path)
    p.add_argument("library", type=Path)
    p.add_argument("--cpus", nargs="+", type=int, required=True)
    p.add_argument("--sizes", nargs="+", type=int, default=[1, 2, 4])
    p.add_argument("--games", type=int, default=4)
    p.add_argument("--repeats", type=int, default=2)
    args = p.parse_args()
    if min(*args.sizes, args.repeats, args.games) < 1 or any(args.games % n for n in args.sizes):
        p.error("Require positive sizes that divide the game count")
    psutil.Process().cpu_affinity(args.cpus)
    mode, rules, encoding = pinned_competitive_mode()
    tape = json.loads(args.tape.read_bytes())
    assert (rules, encoding) == (tape["rules"], tape["encoding"])
    receipt = None
    for size in args.sizes:
        available = psutil.virtual_memory().available
        with ExitStack() as ctx:
            pool = ctx.enter_context(ThreadPoolExecutor(size))
            envs = [
                ctx.enter_context(
                    closing(
                        StrongholdTacticalEnv(
                            mode,
                            controlled_seats=tape["controlled_seats"],
                            start_round=tape["start_round"],
                            wait_full_match=True,
                            exact_engine=True,
                            match_library=args.library,
                        )
                    )
                )
                for _ in range(size)
            ]
            for trial in range(args.repeats + 1):
                wall, results = batch(envs, pool, tape, 1 if not trial else args.games // size)
                hashes = {r["wire_reward_sha256"] for r in results}
                assert len(hashes) == 1
                if receipt is None:
                    receipt = hashes.pop()
                else:
                    assert hashes == {receipt}
                rss = [psutil.Process(e._backend._proc.pid).memory_info().rss for e in envs]
                effective = sum(r["nonforced"] for r in results)
                print(
                    json.dumps(
                        dict(
                            workers=size,
                            trial=trial,
                            warmup=not trial,
                            seed=tape["seed"],
                            games=len(results),
                            wall_s=wall,
                            games_s=len(results) / wall,
                            nonforced_s=effective / wall,
                            game_ms=np.percentile(
                                [r["seconds"] * 1000 for r in results], [50, 95, 99]
                            ).tolist(),
                            node_rss_bytes=rss,
                            available_at_start=available,
                            affinity=args.cpus,
                            receipt=receipt,
                        )
                    ),
                    flush=True,
                )


if __name__ == "__main__":
    main()
