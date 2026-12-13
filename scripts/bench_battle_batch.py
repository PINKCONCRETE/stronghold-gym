"""Time complete fixed Rust battles, in-memory snapshots and one bulk Python read."""

import argparse
import json
import os
import platform
import time
from pathlib import Path

import numpy as np
from ash_battle_batch import BattleBatch

FIXTURES = [(1, 67), (2, 43), (3, 362), (1, 603)]
ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--copies", type=int, default=256)
    parser.add_argument("--repeats", type=int, default=7)
    args = parser.parse_args()
    if min(args.copies, args.repeats, args.threads) < 1:
        parser.error("Expected positive benchmark dimensions")
    scenarios = FIXTURES * args.copies
    batch = BattleBatch(ROOT / "third_party/stronghold-protocol", scenarios, args.threads)
    start = batch.save_state()
    times = []
    for i in range(args.repeats + 1):
        batch.load_state(start)
        t0 = time.perf_counter_ns()
        batch.batch_rollout()
        t1 = time.perf_counter_ns()
        result = np.frombuffer(batch.results(), dtype="<u4").reshape(-1, 4)
        t2 = time.perf_counter_ns()
        assert result[:, 0].sum() == 8534 * args.copies and result[:, 3].all()
        if i:
            times.append([(t1 - t0) / 1e9, (t2 - t1) / 1e9])
    # Copy active fields with enemies, RNG, timers and route cursors in flight.
    batch.load_state(start)
    batch.batch_step(727)
    forks = []
    for _ in range(args.repeats):
        before = time.perf_counter_ns()
        branch = batch.fork_state()
        forks.append((time.perf_counter_ns() - before) / 1e6)
        del branch
    p50, p95 = np.quantile(times, [0.5, 0.95], axis=0)
    print(
        json.dumps(
            dict(
                backend="rust_verified_battles",
                build="use release wheel",
                platform=platform.platform(),
                cpu=platform.processor(),
                cpu_count=os.cpu_count(),
                fixtures=FIXTURES,
                **vars(args),
                battles_per_s=len(scenarios) / p50[0],
                batch_p50_ms=p50[0] * 1000,
                batch_p95_ms=p95[0] * 1000,
                transfer_p50_ms=p50[1] * 1000,
                transfer_p95_ms=p95[1] * 1000,
                fork_p50_ms=np.median(forks),
            )
        )
    )


if __name__ == "__main__":
    main()
