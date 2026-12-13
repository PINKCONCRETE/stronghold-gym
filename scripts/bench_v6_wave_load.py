"""Time Case construction plus one complete battle, in a new native process per sample."""

import argparse
import hashlib
import json
import subprocess
import time
from pathlib import Path

import psutil


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--pairs", type=int, default=5)
    parser.add_argument("--cpu", type=int, default=2)
    args = parser.parse_args()
    psutil.Process().cpu_affinity([args.cpu])
    binaries = {name: getattr(args, name).resolve() for name in ("baseline", "candidate")}
    digests = {
        name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in binaries.items()
    }
    for rd, seed in ((1, 67), (2, 43), (3, 362), (1, 603)):
        ticks = None
        for pair in range(args.pairs + 1):
            names = list(binaries)
            for name in names if pair % 2 == 0 else reversed(names):
                start = time.perf_counter()
                raw = subprocess.check_output(
                    [str(binaries[name]), "bench", str(rd), "1", "1", str(seed)]
                )
                wall = time.perf_counter() - start
                row = json.loads(raw)
                if ticks is not None and ticks != row["ticks"]:
                    raise ValueError("different terminal tick")
                ticks = row["ticks"]
                print(
                    json.dumps(
                        dict(
                            arm=name,
                            binary=digests[name],
                            pair=pair,
                            warmup=pair == 0,
                            cpu=args.cpu,
                            seed=seed,
                            process_s=wall,
                            **row,
                        )
                    ),
                    flush=True,
                )


if __name__ == "__main__":
    main()
