"""Measure the verified four-fixture Rust kernel on Linux, one process per cell."""

import argparse
import json
import resource
import time
from pathlib import Path

import numpy as np
from ash_battle_batch import BattleBatch

FIXTURES = [(1, 67), (2, 43), (3, 362), (1, 603)]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--batch", type=int, required=True)
    p.add_argument("--threads", type=int, required=True)
    p.add_argument("--repeats", type=int, default=5)
    args = p.parse_args()
    if args.batch < 4 or args.batch % 4 or min(args.threads, args.repeats) < 1:
        p.error("Use a positive thread/repeat count and a batch divisible by four")
    cases = FIXTURES * (args.batch // 4)
    start = time.perf_counter()
    batch = BattleBatch(Path("third_party/stronghold-protocol").resolve(), cases, args.threads)
    snap = batch.save_state()
    setup_s = time.perf_counter() - start
    for i in range(args.repeats + 1):
        a = time.perf_counter()
        batch.load_state(snap)
        b = time.perf_counter()
        batch.batch_rollout()
        c = time.perf_counter()
        data = np.frombuffer(batch.results(), dtype="<u4").reshape(-1, 4)
        d = time.perf_counter()
        ticks = int(data[:, 0].sum())
        assert ticks == 8534 * (args.batch // 4) and data[:, 3].all()
        batch.load_state(snap)
        batch.batch_step(727)
        e = time.perf_counter()
        branch = batch.fork_state()
        f = time.perf_counter()
        del branch
        print(
            json.dumps(
                dict(
                    batch=args.batch,
                    threads=args.threads,
                    repeat=i,
                    warmup=i == 0,
                    ticks=ticks,
                    setup_s=setup_s,
                    restore_s=b - a,
                    compute_s=c - b,
                    read_s=d - c,
                    fork_s=f - e,
                    rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                )
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
