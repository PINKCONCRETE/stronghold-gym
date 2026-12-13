"""Interleave warmed Node and native pools, checking the entire result of every battle."""

import argparse
import gzip
import hashlib
import json
import os
import statistics
import subprocess
import time
from contextlib import ExitStack
from importlib import import_module
from pathlib import Path

from bench_fields import extension
from check_raw_field import raw_options
from profile_panel import ARCHIVE, CASES, PGO_FIELDS, PGO_SEED, opening_cases


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rust", action="append", type=Path, required=True)
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument(
        "--copies",
        type=int,
        nargs="+",
        default=[1],
        help="Copies of each panel per pool call. Multiple batch sizes are interleaved.",
    )
    ap.add_argument("--opening-copies", type=int, help="Override --copies for shorter R1 fields")
    ap.add_argument("--threads", type=int, nargs="+", default=[1, 4])
    ap.add_argument(
        "--workloads", nargs="+", choices=["panel", "dense", "opening"], default=["panel", "dense"]
    )
    ap.add_argument("--cpus", nargs="+", type=int, default=[0, 2, 4, 6])
    ap.add_argument(
        "--raw", action="store_true", help="build every field from frozen match options"
    )
    ap.add_argument("--without-node", action="store_true")
    ap.add_argument(
        "--require-distinct",
        action="store_true",
        help="Reject identical Rust libraries before timing source variants",
    )
    ap.add_argument("--holdout", action="store_true", help="Exclude all PGO collection cases")
    ap.add_argument("--hybrid-library", type=Path, help="also measure the V6 Node/Rust backend")
    args = ap.parse_args()
    if args.hybrid_library and args.without_node:
        ap.error("the V6 hybrid backend uses Node")
    if "opening" in args.workloads and not (args.raw and args.without_node):
        ap.error("opening requires --raw --without-node and uses verified Node receipts")
    if args.holdout and (not args.without_node or "dense" in args.workloads):
        ap.error("--holdout requires --without-node and --workloads panel and/or opening")
    if len(set(args.copies)) != len(args.copies):
        ap.error("--copies requires distinct sizes")
    if min(args.repeats, *args.copies, *args.threads) < 1 or (
        args.opening_copies is not None and args.opening_copies < 1
    ):
        ap.error("repeats, threads and copies must be positive")
    process = import_module("psutil").Process()
    process.cpu_affinity(args.cpus)
    expected, inputs = [], []
    opening = opening_cases() if "opening" in args.workloads else {}
    late = CASES if any(w != "opening" for w in args.workloads) else []
    if args.holdout:
        opening = {k: v for k, v in opening.items() if not k.startswith(f"{PGO_SEED}-")}
        late = [case for case in late if case not in PGO_FIELDS]
    for case in late:
        expected.append(
            json.loads(gzip.decompress((ARCHIVE / case / "result.json.gz").read_bytes()))
        )
        directory = ARCHIVE / case
        inputs.append(
            raw_options(directory, json.loads((directory / "manifest.json").read_bytes()))
            if args.raw
            else gzip.decompress((directory / "input.json.gz").read_bytes())
        )
    libraries = {p.parent.name: p for p in args.rust}
    if {"node", "v6-hybrid"} & libraries.keys():
        ap.error("node and v6-hybrid are reserved backend names")
    if len(libraries) != len(args.rust):
        ap.error("put each build in a separately named directory")
    fingerprints = {k: hashlib.sha256(p.read_bytes()).hexdigest() for k, p in libraries.items()}
    if args.require_distinct and len(set(fingerprints.values())) != len(libraries):
        ap.error("two Rust libraries have identical SHA-256 fingerprints")
    copies_header = args.copies[0] if len(args.copies) == 1 else args.copies
    clock = time.perf_counter
    args.output.parent.mkdir(exist_ok=True, parents=True)
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith("ASH_V5_") and k not in {"ASH_MATCH_LIBRARY", "NODE_OPTIONS"}
    }
    with args.output.open("w", encoding="utf-8") as log:

        def emit(row: dict[str, object]) -> None:
            print(json.dumps(row), file=log, flush=True)

        emit(
            {
                "cpus": process.cpu_affinity(),
                "cases": [*late, *opening],
                "pgoHoldout": args.holdout,
                "rustEntry": "resolve_raw" if args.raw else "resolve",
                "repeats": args.repeats,
                "copies": copies_header,
                "openingCopies": args.opening_copies or copies_header,
                "warmupBatches": 1,
                "rustSha256": fingerprints,
                "nodeVersion": None
                if args.without_node
                else subprocess.check_output(["node", "--version"], text=True).strip(),
                "hybridLibrarySha256": hashlib.sha256(args.hybrid_library.read_bytes()).hexdigest()
                if args.hybrid_library
                else None,
            }
        )
        for threads in args.threads:
            with ExitStack() as contexts:
                pools = {k: extension(p).NativeFieldPool(threads) for k, p in libraries.items()}
                resolve = {
                    k: pool.resolve_raw if args.raw else pool.resolve for k, pool in pools.items()
                }
                names = list(pools)
                node_envs = {} if args.without_node else {"node": env}
                if args.hybrid_library:
                    node_envs["v6-hybrid"] = {
                        **env,
                        "ASH_MATCH_LIBRARY": str(args.hybrid_library.resolve()),
                        "ASH_V5_PARALLEL_FIELDS": "1",
                        "ASH_V5_FIELD_GROUP": "balanced",
                    }
                workers = {}
                for name, runtime_env in node_envs.items():
                    names.append(name)
                    worker = contexts.enter_context(
                        subprocess.Popen(
                            ["node", "scripts/v7/bench_panel_oracle.mjs", str(threads)],
                            stdin=subprocess.PIPE,
                            stdout=subprocess.PIPE,
                            text=True,
                            encoding="utf-8",
                            env=runtime_env,
                        )
                    )
                    assert worker.stdin is not None and worker.stdout is not None
                    contexts.callback(worker.stdin.close)
                    if worker.stdout.readline().strip() != "ready":
                        raise RuntimeError(f"{name} worker failed to initialize")
                    workers[name] = (worker.stdin, worker.stdout)
                for workload in args.workloads:
                    if workload == "opening":
                        positions = []
                        original, outcomes = map(list, zip(*opening.values(), strict=True))
                        widths = [args.opening_copies] if args.opening_copies else args.copies
                    else:
                        positions = list(range(len(late))) if workload == "panel" else [0] * 4
                        original = [inputs[i] for i in positions]
                        outcomes = [expected[i] for i in positions]
                        widths = args.copies
                    configs = [(name, copies) for copies in widths for name in names]
                    samples: dict[tuple[str, int], list[float]] = {cfg: [] for cfg in configs}
                    for run in range(-1, args.repeats):
                        offset = max(0, run) % len(configs)
                        for backend, copies in configs[offset:] + configs[:offset]:
                            jobs = positions * copies
                            batch = original * copies
                            receipts = outcomes * copies
                            if backend in workers:
                                stdin, stdout = workers[backend]
                                stdin.write(json.dumps(jobs) + "\n")
                                stdin.flush()
                                row = json.loads(stdout.readline())
                                elapsed, actual = row["seconds"], row["receipts"]
                                if backend == "v6-hybrid" and row["nativeCalls"] <= 0:
                                    raise ValueError("V6 hybrid ran without a native call")
                            else:
                                start = clock()
                                rows = resolve[backend](batch)
                                elapsed = clock() - start
                                actual = [json.loads(row) for row in rows]
                            if actual != receipts:
                                raise ValueError(
                                    f"{backend} {threads} {workload}: terminal receipt differs"
                                )
                            if run >= 0:
                                samples[backend, copies].append(elapsed)
                                emit(
                                    {
                                        "workload": workload,
                                        "threads": threads,
                                        "backend": backend,
                                        "repeat": run,
                                        "fields": len(batch),
                                        "seconds": elapsed,
                                        **(
                                            {"nativeCalls": row["nativeCalls"]}
                                            if backend == "v6-hybrid"
                                            else {}
                                        ),
                                    }
                                )
                    for (k, copies), times in samples.items():
                        count = len(original) * copies
                        speed = count / statistics.median(times)
                        emit(
                            {
                                "workload": workload,
                                "threads": threads,
                                "backend": k,
                                "fields": count,
                                "medianFieldsPerSecond": speed,
                            }
                        )
                        label = k if len(widths) == 1 else f"{k}[{count}]"
                        print(workload, threads, label, round(speed, 3), flush=True)


if __name__ == "__main__":
    main()
