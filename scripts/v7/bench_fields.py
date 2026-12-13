"""Time prepared fields through release Rust and check each settlement against Node."""

import argparse
import gzip
import hashlib
import importlib.machinery
import importlib.util
import json
import os
import platform
import statistics
import subprocess
import time
from pathlib import Path
from types import ModuleType


def extension(path: Path) -> ModuleType:
    loader = importlib.machinery.ExtensionFileLoader("ash_battle_batch", str(path.resolve()))
    spec = importlib.util.spec_from_loader(loader.name, loader)
    if spec is None:
        raise ImportError(f"Cannot load the native extension from {path}")
    mod = importlib.util.module_from_spec(spec)
    loader.exec_module(mod)
    return mod


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("directory", type=Path)
    ap.add_argument("library", type=Path)
    ap.add_argument("--hybrid-library", type=Path)
    ap.add_argument("--reference-library", type=Path)
    ap.add_argument("--cpus", nargs="+", type=int)
    ap.add_argument("--node-threads", type=int, default=1)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--threads", type=int, nargs="+", default=[1, 4])
    args = ap.parse_args()
    if args.cpus:
        import psutil

        psutil.Process().cpu_affinity(args.cpus)
    if min(args.repeats, args.batch, *args.threads) < 1:
        ap.error("counts must be positive")
    manifest = json.loads((args.directory / "manifest.json").read_bytes())
    print(
        json.dumps(
            {
                "field": manifest,
                "hardware": platform.processor(),
                "logicalCpus": os.cpu_count(),
                "affinity": args.cpus,
                "node": subprocess.check_output(["node", "--version"], text=True).strip(),
                "warmupBatches": 1,
                "repeats": args.repeats,
                "batch": args.batch,
                "nativeLibrarySha256": hashlib.sha256(args.library.read_bytes()).hexdigest(),
            }
        )
    )
    node_command = [
        "node",
        "scripts/v7/bench_field_oracle.mjs",
        args.directory / "manifest.json",
        str(args.repeats),
        str(args.batch),
    ]
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in {"NODE_OPTIONS", "ASH_MATCH_LIBRARY"} and not k.startswith("ASH_V5_")
    }
    output = subprocess.check_output(node_command, env=env)
    samples = []
    expected = None
    for line in output.splitlines():
        row = json.loads(line)
        receipt = row.pop("receipt")
        if expected is not None and expected != receipt:
            raise ValueError("Oracle results vary between runs")
        expected = receipt
        samples.append(row["seconds"])

    def emit(backend, workers, samples):
        median = statistics.median(samples)
        print(
            json.dumps(
                {
                    "backend": backend,
                    "threads": workers,
                    "batch": args.batch,
                    "seconds": samples,
                    "medianSeconds": median,
                    "fieldsPerSecond": args.batch / median,
                    "terminal": manifest["terminal"],
                }
            ),
            flush=True,
        )

    emit("frozen-node", 1, samples)
    if args.node_threads > 1:
        parallel = [
            json.loads(line)
            for line in subprocess.check_output(
                [*node_command, str(args.node_threads)], env=env
            ).splitlines()
        ]
        if any(row["receipt"] != expected for row in parallel):
            raise ValueError("Parallel Node field differs from the frozen result")
        emit("frozen-node", args.node_threads, [row["seconds"] for row in parallel])
    if args.hybrid_library:
        env.update(
            ASH_MATCH_LIBRARY=str(args.hybrid_library.resolve(strict=True)),
            ASH_V5_PARALLEL_FIELDS="1",
            ASH_V5_FIELD_GROUP="balanced",
        )
        hybrid = [
            json.loads(line) for line in subprocess.check_output(node_command, env=env).splitlines()
        ]
        if any(row["backend"] != "v6-hybrid" or row["receipt"] != expected for row in hybrid):
            raise ValueError("Hybrid field differs from the frozen result")
        print(
            json.dumps(
                {
                    "v6Counters": hybrid[-1]["nativeCounts"],
                    "hybridLibrarySha256": hashlib.sha256(
                        args.hybrid_library.read_bytes()
                    ).hexdigest(),
                }
            )
        )
        emit("v6-hybrid", 1, [row["seconds"] for row in hybrid])
    raw = gzip.decompress((args.directory / "input.json.gz").read_bytes())
    batch = [raw] * args.batch
    libraries = [("rust-release", args.library)]
    if args.reference_library:
        libraries.insert(0, ("rust-reference", args.reference_library))
        print(
            json.dumps(
                {
                    "referenceLibrarySha256": hashlib.sha256(
                        args.reference_library.read_bytes()
                    ).hexdigest()
                }
            )
        )
    for backend, library in libraries:
        module = extension(library)
        for workers in args.threads:
            pool = module.NativeFieldPool(workers)
            samples = []
            for run in range(-1, args.repeats):
                start = time.perf_counter()
                rows = pool.resolve(batch)
                elapsed = time.perf_counter() - start
                if len(rows) != args.batch or any(json.loads(row) != expected for row in rows):
                    raise ValueError("Rust field receipt differs from the frozen result")
                if run >= 0:
                    samples.append(elapsed)
            emit(backend, workers, samples)


if __name__ == "__main__":
    main()
