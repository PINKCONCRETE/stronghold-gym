"""Interleaved single-thread Node and Rust release timing on the four oracle-tested battles."""

import argparse
import json
import os
import subprocess
from pathlib import Path

import psutil


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--copies", type=int, default=96)
    p.add_argument("--cpus", type=int, nargs="+", help="CPU affinity inherited by both engines")
    args = p.parse_args()
    if min(args.repeats, args.copies) < 1:
        p.error("positive budgets required")
    process = psutil.Process()
    if args.cpus:
        process.cpu_affinity(args.cpus)
    root = Path(__file__).resolve().parents[1]
    binary = root / "target/release" / ("ash-sim.exe" if os.name == "nt" else "ash-sim")
    env = os.environ | dict(UV_THREADPOOL_SIZE="1", RAYON_NUM_THREADS="1")
    for rep in range(args.repeats):
        for rnd, seed, ticks in [(1, 67, 1374), (2, 43, 2076), (3, 362, 3300), (1, 603, 1784)]:
            for backend in ("node", "rust") if rep % 2 == 0 else ("rust", "node"):
                cmd = (
                    [
                        "node",
                        "--v8-pool-size=1",
                        root / "crates/ash-sim/oracle.mjs",
                        "bench",
                        rnd,
                        args.copies,
                        seed,
                    ]
                    if backend == "node"
                    else [binary, "bench", rnd, args.copies, 1, seed]
                )
                row = json.loads(subprocess.check_output(list(map(str, cmd)), cwd=root, env=env))
                if (row["threads"], row["ticks"], row["battles"]) != (
                    1,
                    ticks * args.copies,
                    args.copies,
                ):
                    raise ValueError("Different battle work")
                print(
                    json.dumps(
                        dict(
                            backend=backend,
                            seed=seed,
                            repeat=rep,
                            affinity=process.cpu_affinity(),
                            **row,
                        )
                    ),
                    flush=True,
                )


if __name__ == "__main__":
    main()
