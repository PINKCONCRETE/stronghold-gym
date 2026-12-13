"""Rotate release build variants on one logical CPU and compare every reference trace."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import psutil


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--cpu", type=int, default=16)
    p.add_argument("--pairs", type=int, default=5)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    psutil.Process().cpu_affinity([args.cpu])
    builds = {}
    for label, flags in (
        ("release", {}),
        ("native", {"RUSTFLAGS": "-C target-cpu=native"}),
        ("thin-lto", {"CARGO_PROFILE_RELEASE_LTO": "thin"}),
        ("one-unit", {"CARGO_PROFILE_RELEASE_CODEGEN_UNITS": "1"}),
    ):
        target = args.out / label
        env = {
            k: v
            for k, v in os.environ.items()
            if k
            not in ("RUSTFLAGS", "CARGO_PROFILE_RELEASE_CODEGEN_UNITS", "CARGO_PROFILE_RELEASE_LTO")
        }
        subprocess.run(
            [
                "cargo",
                "build",
                "--offline",
                "--locked",
                "--release",
                "-p",
                "ash-sim",
                "--target-dir",
                str(target),
            ],
            check=True,
            env=env | flags,
            stdout=sys.stderr,
        )
        binary = (target / "release" / ("ash-sim.exe" if os.name == "nt" else "ash-sim")).resolve()
        builds[label] = binary
    for rd, seed in ((1, 67), (2, 43), (3, 362), (1, 603)):
        hashes = {
            k: hashlib.sha256(
                subprocess.check_output([str(v), "trace", str(rd), str(seed)])
            ).hexdigest()
            for k, v in builds.items()
        }
        if len(set(hashes.values())) != 1:
            raise ValueError(f"Build changed the trace on {rd}/{seed}: {hashes}")
        order = list(builds)
        for run in range(args.pairs + 1):
            start = run % len(order)
            for arm in order[start:] + order[:start]:
                row = json.loads(
                    subprocess.check_output(
                        [str(builds[arm]), "bench", str(rd), "2048", "1", str(seed)]
                    )
                )
                print(
                    json.dumps(
                        dict(
                            arm=arm,
                            pair=run,
                            warmup=run == 0,
                            seed=seed,
                            affinity=[args.cpu],
                            trace_sha256=hashes[arm],
                            **row,
                        )
                    ),
                    flush=True,
                )


if __name__ == "__main__":
    main()
