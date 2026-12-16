"""Time the same games with a fixed CPU budget. Requires psutil on Linux or Windows."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter
from typing import Any

import psutil

from ash_sim.ai_check import _play
from ash_sim.ai_env import StrongholdEnv


def parse_plan(value: str) -> tuple[str, int, int]:
    name, workers, threads = value.split(":")
    if name not in ("reference", "fast") or int(workers) < 1 or int(threads) not in (0, 2, 4):
        raise ValueError(value)
    if name == "reference" and int(threads):
        raise ValueError("The reference must use zero field threads")
    return name, int(workers), int(threads)


def process_seconds(processes: list[psutil.Process]) -> float:
    times = [p.cpu_times() for p in processes]
    return sum(t.user + t.system for t in times)


def run(plan: str, seeds: range, args: argparse.Namespace) -> dict[str, Any]:
    runtime, n, threads = parse_plan(plan)
    if n > len(seeds) or n * max(1, threads) > len(args.cpus):
        raise ValueError("Use at most one match per seed, within the specified CPU budget")
    parent = psutil.Process()
    # Each match owns one long-lived Node process. Python policy work, local
    # IPC, observation checksums, match resets and the last tail are timed.
    with ExitStack() as stack:
        start = perf_counter()
        envs = [
            stack.enter_context(
                StrongholdEnv(
                    args.scenario,
                    controlled_seats=args.seats,
                    runtime=runtime,
                    field_threads=threads,
                    protocol_root=args.protocol_root,
                )
            )
            for _ in range(n)
        ]
        pool = stack.enter_context(ThreadPoolExecutor(max_workers=n))

        def play(job: tuple[StrongholdEnv, range]) -> list[dict[str, Any]]:
            env, batch = job
            return [_play(env, seed, audit=False)[0] for seed in batch]

        warm = (seeds[0] - 1) % (2**32)
        list(pool.map(play, [(env, range(warm, warm + 1)) for env in envs]))
        processes = [parent] + [psutil.Process(env._game._backend._proc.pid) for env in envs]
        if any(set(p.cpu_affinity()) != set(args.cpus) for p in processes):
            raise RuntimeError("CPU affinity did not propagate")
        node_pids = [p.pid for p in processes[1:]]
        startup = perf_counter() - start
        cpu0 = process_seconds(processes)
        t0 = perf_counter()
        batches = list(pool.map(play, [(env, seeds[i::n]) for i, env in enumerate(envs)]))
        wall = perf_counter() - t0
        cpu = process_seconds(processes) - cpu0
        if node_pids != [env._game._backend._proc.pid for env in envs]:
            raise RuntimeError("Node process restarted")
        games = sorted((g for batch in batches for g in batch), key=lambda g: g["seed"])
        if [g["seed"] for g in games] != list(seeds):
            raise RuntimeError("Missing or duplicate games")
        nonforced = sum(g["nonforced"] for g in games)
        return {
            "plan": plan,
            "runtime": envs[0].runtime_info,
            "startup_and_warmup_s": startup,
            "wall_s": wall,
            "cpu_s": cpu,
            "games_per_s": len(games) / wall,
            "nonforced_per_s": nonforced / wall,
            "nonforced": nonforced,
            "decisions": sum(g["decisions"] for g in games),
            "sha256": hashlib.sha256(json.dumps(games, sort_keys=True).encode()).hexdigest(),
            "games": games,
        }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpus", type=int, nargs="+", required=True, help="Logical CPU indices")
    parser.add_argument("--scenario", choices=("solo", "alliance"), default="alliance")
    parser.add_argument("--seats", type=int, nargs="+", default=[0, 1, 2, 3])
    parser.add_argument("--start", type=int, default=40001)
    parser.add_argument("--games", type=int, default=100)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--protocol-root", type=Path)
    parser.add_argument("--plans", nargs="+", default=["reference:1:0", "fast:1:0"])
    args = parser.parse_args()
    process = psutil.Process()
    previous = process.cpu_affinity()
    if not set(args.cpus) <= set(previous) or len(set(args.cpus)) != len(args.cpus):
        parser.error("Choose distinct logical CPUs available to this process")
    if args.games < 1 or args.repeats < 1 or not 0 <= args.start <= 2**32 - args.games:
        parser.error("Specify positive games and repeats, using uint32 seeds")
    seeds = range(args.start, args.start + args.games)
    results = []
    try:
        process.cpu_affinity(args.cpus)
        for i in range(args.repeats):
            for plan in args.plans if i % 2 == 0 else reversed(args.plans):
                result = run(plan, seeds, args)
                if results and result["games"] != results[0]["games"]:
                    raise RuntimeError(f"Different trajectories for {plan}")
                print(plan, result["wall_s"], result["cpu_s"], result["sha256"], file=sys.stderr)
                if results:
                    del result["games"]
                results.append(result)
    finally:
        process.cpu_affinity(previous)
    print(json.dumps({"cpus": args.cpus, "runs": results}, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
