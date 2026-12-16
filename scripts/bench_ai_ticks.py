"""Compare serial upstream, headless, accelerated JS and optional Rust on identical fields."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import statistics
import subprocess
import sys
import time
from contextlib import ExitStack
from importlib import import_module
from pathlib import Path
from typing import Any


def fixtures() -> dict[str, list[tuple[str, bytes, dict[str, Any]]]]:
    # Reuse the same immutable inputs and terminal receipts as the native CI.
    sys.path.insert(0, str(Path(__file__).resolve().parent / "v7"))
    try:
        profile = import_module("profile_panel")
        raw_options = import_module("check_raw_field").raw_options
    finally:
        sys.path.pop(0)
    early = [(name, raw, receipt) for name, (raw, receipt) in profile.opening_cases().items()]
    late = []
    for name in profile.CASES:
        folder = profile.ARCHIVE / name
        manifest = json.loads((folder / "manifest.json").read_bytes())
        initial = raw_options(folder, manifest)
        result = json.loads(gzip.decompress((folder / "result.json.gz").read_bytes()))
        late.append((name, initial, result))
    return {"R1": early, "R13": late}


def request(worker: subprocess.Popen[str], job: dict[str, Any]) -> Any:
    assert worker.stdin is not None and worker.stdout is not None
    worker.stdin.write(json.dumps(job, separators=(",", ":")) + "\n")
    worker.stdin.flush()
    line = worker.stdout.readline()
    if not line:
        raise RuntimeError("Node field worker exited before returning its receipts")
    return json.loads(line)


def start_worker(stack: ExitStack, profile: str) -> tuple[subprocess.Popen[str], dict[str, Any]]:
    env = {k: v for k, v in os.environ.items() if not k.startswith(("ASH_", "NODE_OPTIONS"))}
    child = stack.enter_context(
        subprocess.Popen(
            ["node", "scripts/bench_ai_ticks.mjs", profile],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            encoding="utf-8",
            env=env,
        )
    )
    assert child.stdin and child.stdout
    stack.callback(child.stdin.close)
    meta = json.loads(child.stdout.readline())
    if meta["profile"] != profile:
        raise RuntimeError("Profile mismatch")
    return child, meta


def benchmark(args: argparse.Namespace, stack: ExitStack) -> dict[str, Any]:
    if args.cpu is not None:
        psutil = import_module("psutil")
        parent = psutil.Process()
        previous = parent.cpu_affinity()
        if args.cpu not in previous:
            raise ValueError(f"CPU {args.cpu} unavailable, choose from {previous}")
        parent.cpu_affinity([args.cpu])
        stack.callback(parent.cpu_affinity, previous)

    panels = fixtures()
    cases = [case for group in panels.values() for case in group]
    inputs = [json.loads(raw) for _, raw, _ in cases]
    expected = [result for _, _, result in cases]
    digest: list[str] = []
    workers: dict[str, subprocess.Popen[str]] = {}
    report: dict[str, Any] = {
        "cpu": args.cpu,
        "warmups": args.warmups,
        "repeats": args.repeats,
        "profiles": {},
        "panels": {},
    }
    for name in ("upstream", "headless", "gym"):
        child, meta = start_worker(stack, name)
        if args.cpu is not None and psutil.Process(child.pid).cpu_affinity() != [args.cpu]:
            raise RuntimeError("Node did not inherit the selected CPU")
        workers[name] = child
        report["profiles"][name] = meta
        audit = request(child, {"cases": inputs})
        if [val["receipt"] for val in audit] != expected:
            raise ValueError(f"{name} changed the terminal result, tick count or RNG")
        hashes = [val["digest"] for val in audit]
        if digest and hashes != digest:
            changed = [c[0] for c, a, b in zip(cases, hashes, digest, strict=True) if a != b]
            raise ValueError(f"{name} changed battle state during play in {changed}")
        digest = hashes
    report["combat_trace_sha256"] = {case[0]: sha for case, sha in zip(cases, digest, strict=True)}
    names = list(workers)
    pool = None
    if args.rust:
        module = import_module("ash_battle_batch")
        pool = module.NativeFieldPool(1)
        native = sys.modules.get("ash_battle_batch.ash_battle_batch", module)
        report["profiles"]["rust"] = {
            "threads": 1,
            "sha256": hashlib.sha256(Path(native.__file__).read_bytes()).hexdigest(),
        }
        names.append("rust")

    offset = 0
    for label, cases_in_panel in panels.items():
        indices = list(range(offset, offset + len(cases_in_panel)))
        offset += len(cases_in_panel)
        raw_inputs = [raw for _, raw, _ in cases_in_panel]
        targets = [r for _, _, r in cases_in_panel]
        ticks = sum(r["ticks"] for r in targets)
        elapsed: dict[str, list[float]] = {n: [] for n in names}
        advances: dict[str, list[float]] = {n: [] for n in workers}
        for trial in range(-args.warmups, args.repeats):
            rotation = trial % len(names)
            for name in names[rotation:] + names[:rotation]:
                if name == "rust":
                    assert pool is not None
                    t0 = time.perf_counter()
                    rows = pool.resolve_raw(raw_inputs)
                    duration = time.perf_counter() - t0
                    actual = [json.loads(row) for row in rows]
                else:
                    data = request(workers[name], {"jobs": indices})
                    duration = data["seconds"]
                    actual = data["receipts"]
                    if trial >= 0:
                        advances[name].append(data["advance_s"])
                if actual != targets:
                    raise ValueError(f"{label} {name} trial {trial}: terminal receipt mismatch")
                if trial >= 0:
                    elapsed[name].append(duration)
        full = {n: ticks / statistics.median(values) for n, values in elapsed.items()}
        hot = {n: ticks / statistics.median(values) for n, values in advances.items()}
        panel = {
            "fields": [c[0] for c in cases_in_panel],
            "ticks": ticks,
            "field_seconds": elapsed,
            "field_ticks_per_s": full,
            "field_speedup": {n: value / full["upstream"] for n, value in full.items()},
            "advance_seconds": advances,
            "advance_ticks_per_s": hot,
            "advance_speedup": {n: value / hot["upstream"] for n, value in hot.items()},
        }
        report["panels"][label] = panel
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu", type=int, help="One logical CPU, requires psutil")
    parser.add_argument("--rust", action="store_true", help="Also test NativeFieldPool.resolve_raw")
    parser.add_argument("--warmups", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=12)
    args = parser.parse_args()
    if min(args.warmups, args.repeats) < 1:
        parser.error("warmup and repeat counts must be positive")
    with ExitStack() as stack:
        report = benchmark(args, stack)
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
