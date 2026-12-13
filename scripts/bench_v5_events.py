"""Interleave event-window and fixed-tick releases on all four certified battles."""

import argparse
import json
import subprocess
from pathlib import Path

import psutil


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("binary", type=Path)
    p.add_argument("--cpu", type=int, required=True)
    p.add_argument("--battles", type=int, default=1024)
    p.add_argument("--pairs", type=int, default=5)
    args = p.parse_args()
    psutil.Process().cpu_affinity([args.cpu])
    for round_no, seed in ((1, 67), (2, 43), (3, 362), (1, 603)):
        ticks = None
        for pair in range(args.pairs):
            order = ("bench", "bench-events")
            for kind in order if pair % 2 == 0 else reversed(order):
                row = json.loads(subprocess.check_output([
                    str(args.binary.resolve()), kind, str(round_no), str(args.battles),
                    "1", str(seed)
                ]))
                if ticks is not None and row["ticks"] != ticks:
                    raise ValueError("Changed tick count")
                ticks = row["ticks"]
                print(json.dumps(dict(pair=pair, kind=kind, seed=seed, cpu=args.cpu, **row)),
                      flush=True)


if __name__ == "__main__":
    main()
