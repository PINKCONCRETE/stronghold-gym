"""Measure PyO3 input, Rust field import, battle, receipt and Python decode separately."""

import argparse
import gzip
import json
import time
from pathlib import Path

import psutil
from bench_fields import extension
from check_raw_field import raw_options
from profile_panel import ARCHIVE, CASES


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "library", type=Path, help="release ash-batch built with --features profile-field"
    )
    ap.add_argument("output", type=Path)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument(
        "--raw",
        action="store_true",
        help="construct verified R1 fields from original match options",
    )
    args = ap.parse_args()
    psutil.Process().cpu_affinity([0, 2, 4, 6])
    pool = extension(args.library).NativeFieldPool(1)
    clock = time.perf_counter_ns
    with args.output.open("w", encoding="utf8") as out:
        if args.raw:
            print(
                json.dumps(
                    {"catalogColdNs": pool.timed_catalog(), "catalogWarmNs": pool.timed_catalog()}
                ),
                file=out,
            )
        for case in ["raw-r1-ready", "raw-r1-yak", *CASES] if args.raw else CASES:
            directory = (
                Path("research/v7/raw/v73") if case.startswith("raw-r1-") else ARCHIVE
            ) / case
            if args.raw and not (directory / "initial.json.gz").exists():
                options = raw_options(
                    directory, json.loads((directory / "manifest.json").read_bytes())
                )
                compressed = gzip.compress(options, mtime=0)
            else:
                compressed = (
                    directory / ("initial.json.gz" if args.raw else "input.json.gz")
                ).read_bytes()
            expected = json.loads(gzip.decompress((directory / "result.json.gz").read_bytes()))
            for repeat in range(-1, args.repeats):
                start = clock()
                batch = [gzip.decompress(compressed)]
                entered = clock()
                raw, clocks = pool.timed_field(batch, True) if args.raw else pool.timed_field(batch)
                returned = clock()
                actual = json.loads(raw)
                decoded = clock()
                if actual != expected:
                    raise ValueError(f"{case} terminal result differs")
                if repeat >= 0:
                    measures = dict(
                        zip(["extract", "load", "ticks", "settle", "pyBytes"], clocks, strict=True)
                    )
                    print(
                        json.dumps(
                            {
                                "case": case,
                                "repeat": repeat,
                                "inputBytes": len(batch[0]),
                                "resultBytes": len(raw),
                                "ns": {
                                    **measures,
                                    "gunzip": entered - start,
                                    "poolCall": returned - entered,
                                    "decode": decoded - returned,
                                    "residual": returned - entered - sum(clocks),
                                },
                            }
                        ),
                        file=out,
                        flush=True,
                    )


if __name__ == "__main__":
    main()
