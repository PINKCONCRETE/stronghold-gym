"""Replay fixed native opening tapes. Time reset, draft and preparation without inference."""

import argparse
import hashlib
import json
import statistics
from contextlib import ExitStack, closing
from importlib import import_module
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import torch
from audit_native_openings import SEATS, check_seeds, read
from bench_fields import extension
from numpy.typing import NDArray

from ash_rl.competitive_rollout import pinned_competitive_mode
from ash_sim.tactical_env import AsyncTacticalVecEnv, TacticalMatchSpec

DRAFT = len(SEATS)


def trial(vector: AsyncTacticalVecEnv, tape: NDArray[np.int64]) -> tuple[dict[str, float], str]:
    indices = range(vector.num_envs)
    start = perf_counter()
    steps = [[row[2] for row in vector.reset_all()]]
    draft = perf_counter()
    for actions in tape[:DRAFT]:
        steps.append(vector.step_observations(indices, actions))
    prep = perf_counter()
    for actions in tape[DRAFT:]:
        steps.append(vector.step_observations(indices, actions))
    end = perf_counter()
    digest = hashlib.sha256()
    for group in steps:
        for frame in group:
            digest.update(frame.tobytes())
    return {
        "reset": draft - start,
        "draft": prep - draft,
        "prep": end - prep,
        "decisions": end - draft,
        "inclusive": end - start,
    }, digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rust", type=Path, action="append", required=True)
    parser.add_argument("--openings", type=Path, required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--threads", type=int, nargs="+", default=[1, 4])
    parser.add_argument("--cpus", type=int, nargs="+")
    parser.add_argument("--envs", type=int, default=64)
    parser.add_argument("--horizon", type=int, default=23)
    parser.add_argument("--repeats", type=int, default=8)
    args = parser.parse_args()
    if min(args.repeats, args.envs, *args.threads) < 1 or args.horizon <= DRAFT:
        parser.error("Use positive counts and include both draft and preparation")
    host = import_module("psutil").Process()
    if args.cpus:
        host.cpu_affinity(args.cpus)
    torch.set_num_threads(1)
    mode, rules, encoding = pinned_competitive_mode()
    spec = TacticalMatchSpec("native", mode, SEATS, 0.0, 0, 0.0)
    panel = read(args.openings)
    if (rules, encoding) != (panel["rules"], panel["encoding"]):
        parser.error("Opening rules or encoding differ from this checkout")
    cases = panel["cases"][: args.envs]
    if len(cases) != args.envs or any(
        args.horizon > row["verifiedSteps"] - int(row["reachedR2"]) for row in cases
    ):
        parser.error("Expected a verified preparation prefix ending before combat")
    seeds = [row["seed"] for row in cases]
    check_seeds(seeds)
    tape = np.ascontiguousarray(
        np.array([row["tape"][: args.horizon] for row in cases], dtype=np.int64).transpose(1, 0, 2)
    )

    class RepeatPanel(AsyncTacticalVecEnv):
        def _next_seed(self) -> int:
            return int(seeds[super()._next_seed() % self.num_envs])

    libs = {p.parent.name: p for p in args.rust}
    digests = {k: hashlib.sha256(p.read_bytes()).hexdigest() for k, p in libs.items()}
    if len(set(digests.values())) != len(args.rust):
        parser.error("Use unique parent names and distinct binaries")
    modules = {k: extension(p) for k, p in libs.items()}
    for name, module in modules.items():
        if not all(
            hasattr(module.NativeFieldPool, op)
            for op in ("reset_openings", "step_drafts", "step_preparations")
        ):
            parser.error(f"{name} lacks batched opening support")
    reference = None
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("x", encoding="utf-8") as log:

        def emit(**row: Any) -> None:
            print(json.dumps(row), file=log, flush=True)

        emit(
            rules=rules,
            panel=hashlib.sha256(args.openings.read_bytes()).hexdigest(),
            seeds=seeds,
            steps=args.horizon,
            repeats=args.repeats,
            cpus=host.cpu_affinity(),
            extensions=digests,
        )
        names = list(libs)
        for threads in args.threads:
            samples: dict[str, list[dict[str, float]]] = {k: [] for k in names}
            with ExitStack() as stack:
                vectors = {
                    k: stack.enter_context(
                        closing(
                            RepeatPanel(
                                args.envs,
                                lambda *_: spec,
                                base_seed=0,
                                native_opening=True,
                                native_prep_pool=module.NativeFieldPool(threads),
                            )
                        )
                    )
                    for k, module in modules.items()
                }
                for repeat in range(-1, args.repeats):
                    pivot = repeat % len(names)
                    for name in names[pivot:] + names[:pivot]:
                        times, digest = trial(vectors[name], tape)
                        if reference is None:
                            reference = digest
                        if reference != digest:
                            raise ValueError(f"Different observation bytes for {name}, {threads=}")
                        if repeat >= 0:
                            emit(
                                arm=name,
                                threads=threads,
                                repeat=repeat,
                                frame_sha256=digest,
                                **times,
                            )
                            samples[name].append(times)
            for name, rows in samples.items():
                med = {k: statistics.median(r[k] for r in rows) for k in rows[0]}
                rate = args.envs * args.horizon / med["decisions"]
                emit(arm=name, threads=threads, median=med, decisions_s=rate)
                print(
                    name,
                    threads,
                    round(rate),
                    {k: round(v * 1000, 3) for k, v in med.items()},
                    flush=True,
                )


if __name__ == "__main__":
    main()
