"""Compare sync and bounded async branch completion on the four verified battle fixtures."""

import argparse
import hashlib
import importlib
import importlib.util
import json
import statistics
import time
from pathlib import Path

import ash_battle_batch as native
import numpy as np
import psutil


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--extension", type=Path, help="Use an isolated V5 PyO3 extension")
    p.add_argument(
        "--recycle", action="store_true", help="Also test packed receipts and event windows"
    )
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--jobs", type=int, default=16)
    p.add_argument("--capacity", type=int, default=4)
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--cpus", type=int, nargs="+", help="Fix process affinity on this host")
    p.add_argument(
        "--legacy", action="store_true", help="Use only APIs in the baseline release wheel"
    )
    args = p.parse_args()
    if min(args.threads, args.batch, args.jobs, args.capacity, args.repeats) < 1:
        p.error("positive sizes required")
    proc = psutil.Process()
    if args.cpus:
        proc.cpu_affinity(args.cpus)
    extension = Path(importlib.import_module("ash_battle_batch.ash_battle_batch").__file__)
    module = native
    if args.extension:
        extension = args.extension.resolve()
        spec = importlib.util.spec_from_file_location("ash_battle_batch", extension)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    with extension.open("rb") as stream:
        binary_digest = hashlib.file_digest(stream, "sha256").hexdigest()
    fixtures = [(1, 67), (2, 43), (3, 362), (1, 603)]
    root = Path(__file__).resolve().parents[1] / "third_party/stronghold-protocol"
    batch = module.BattleBatch(root, [fixtures[i % 4] for i in range(args.batch)], args.threads)
    start = batch.save_state()
    batch.batch_rollout()
    reference = batch.results()
    pool = batch.async_pool(args.capacity)
    seconds = {"sync": [], "async_restore": []}
    if not args.legacy:
        seconds["async_direct"] = []
    if args.recycle:
        seconds.update(packed=[], packed_events=[])
    latency = {name: [] for name in seconds}
    stages = {name: [] for name in seconds}
    for rep in range(args.repeats + 1):
        names = list(seconds)
        offset = rep % len(names)
        for backend in names[offset:] + names[:offset]:
            before = time.perf_counter()
            submit = receive = extract = 0.0
            if backend == "sync":
                for _ in range(args.jobs):
                    begin = time.perf_counter()
                    batch.load_state(start)
                    batch.batch_rollout()
                    if batch.results() != reference:
                        raise ValueError("incorrect synchronous branch")
                    if rep:
                        latency[backend].append(time.perf_counter() - begin)
            else:
                tickets = {}
                issued = 0
                for _ in range(args.jobs):
                    while issued < args.jobs and len(tickets) < args.capacity:
                        tick = time.perf_counter()
                        ticket = (
                            pool.send(start, recycle=True, events=backend == "packed_events")
                            if backend.startswith("packed")
                            else pool.send(start)
                        )
                        tickets[ticket] = tick
                        submit += time.perf_counter() - tick
                        issued += 1
                    tick = time.perf_counter()
                    ticket, done = pool.recv_rows() if backend.startswith("packed") else pool.recv()
                    receive += time.perf_counter() - tick
                    tick = time.perf_counter()
                    if backend == "async_restore":
                        batch.load_state(done)
                        actual = batch.results()
                    elif backend.startswith("packed"):
                        actual = done
                    else:
                        actual = done.results()
                    if actual != reference:
                        raise ValueError("incorrect asynchronous branch")
                    extract += time.perf_counter() - tick
                    began = tickets.pop(ticket)
                    if rep:
                        latency[backend].append(time.perf_counter() - began)
            elapsed = time.perf_counter() - before
            if rep:
                seconds[backend].append(elapsed)
                stages[backend].append(dict(submit_s=submit, recv_s=receive, extract_s=extract))
    print(
        json.dumps(
            dict(
                **vars(args),
                fixtures=fixtures,
                module_sha256=binary_digest,
                affinity=proc.cpu_affinity(),
                rss_bytes=proc.memory_info().rss,
                seconds=seconds,
                async_wall_intervals=stages,
                ticket_latency_ms={
                    k: dict(
                        zip(
                            ("p50", "p95", "p99"),
                            np.percentile(v, [50, 95, 99]) * 1000,
                            strict=True,
                        )
                    )
                    for k, v in latency.items()
                },
                median_battles_per_s={
                    k: args.batch * args.jobs / statistics.median(v) for k, v in seconds.items()
                },
            ),
            default=str,
        )
    )


if __name__ == "__main__":
    main()
