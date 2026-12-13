"""Time complete, exact Node games with actual-size FP32 CUDA graphs."""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
from contextlib import closing, nullcontext
from dataclasses import asdict
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import torch
from audit_native_openings import WEIGHTS, check_seeds

from ash_rl.competitive_rollout import (
    CompetitiveWorkers,
    Game,
    PackedGraphInference,
    pinned_competitive_mode,
    play_batch,
)
from ash_rl.run_manifest import headless_hash, parallel_fields_hash
from ash_rl.tactical_model import load_tactical_policy


def receipt(games: list[Game]) -> dict[str, Any]:
    # Hash outside the timer. Include the inputs and the learner targets,
    # since an identical action alone is insufficient for PPO.
    digest = hashlib.sha256()
    scores = hashlib.sha256()
    nonforced = 0
    for game in games:
        digest.update(
            json.dumps(
                [
                    game.seed,
                    game.start_round,
                    game.terminal_round,
                    game.victory,
                    game.boss_round_reached,
                    game.replay,
                    [asdict(outcome) for outcome in game.outcomes],
                ],
                sort_keys=True,
            ).encode()
        )
        for seat, tr in sorted(game.trajectories.items()):
            nonforced += tr.nonforced
            digest.update(
                json.dumps(
                    [seat, tr.rounds, tr.nonforced, tr.legacy_survival, tr.legacy_comp]
                ).encode()
            )
            for frame in tr.frames:
                digest.update(frame.tobytes())
            digest.update(np.asarray(tr.actions, dtype="<i8").tobytes())
            scores.update(
                np.asarray([tr.logp, tr.survival_values, tr.share_values], dtype="<f4").tobytes()
            )
    return {
        "decisions": sum(g.decisions for g in games),
        "nonforced": nonforced,
        "terminal_rounds": [g.terminal_round for g in games],
        "games_sha256": digest.hexdigest(),
        "scores_sha256": scores.hexdigest(),
        "rng_sha256": hashlib.sha256(torch.cuda.get_rng_state().numpy().tobytes()).hexdigest(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--batch", default=4, type=int)
    parser.add_argument(
        "--cpus", type=int, nargs="+", help="Pin the actor and inherited Node workers"
    )
    parser.add_argument("--parallel-batches", type=int, default=1)
    parser.add_argument("--games", default=8, type=int)
    parser.add_argument("--seats", choices=(1, 4), default=4, type=int)
    parser.add_argument("--start", default=73, type=int)
    parser.add_argument("--repeats", default=3, type=int)
    parser.add_argument(
        "--compare-headless",
        action="store_true",
        help="Compare the fastest selected graph path with and without client rendering",
    )
    parser.add_argument(
        "--stochastic",
        action="store_true",
        help="Sample a frozen policy without stepping the optimizer",
    )
    parser.add_argument(
        "--compare-rolling",
        action="store_true",
        help="Compare fixed waves and refilling groups of exact headless games",
    )
    parser.add_argument(
        "--compare-fields",
        nargs="?",
        const=2,
        default=0,
        type=int,
        choices=(2, 4),
        help="Compare headless serial with two threads per game, or two with four if set to 4",
    )
    parser.add_argument(
        "--compare-async-readback",
        type=int,
        choices=(1, 2, 4),
        default=0,
        nargs="?",
        const=2,
        metavar="THREADS",
        help="Compare grouped CUDA readback at fixed threads per game",
    )
    args = parser.parse_args()
    if args.compare_async_readback and args.parallel_batches < 2:
        parser.error("--compare-async-readback needs multiple --parallel-batches")
    if (
        sum(
            (
                bool(args.compare_fields),
                args.compare_headless,
                args.compare_rolling,
                bool(args.compare_async_readback),
            )
        )
        > 1
    ):
        parser.error("Compare one optimization at a time")
    if args.compare_rolling and (
        args.compare_headless
        or args.parallel_batches < 2
        or args.games <= args.batch * args.parallel_batches
    ):
        parser.error("Rolling needs multiple parallel batches and at least one additional game")
    if args.parallel_batches < 1 or (args.parallel_batches > 1 and args.stochastic):
        parser.error("Use parallel batches for deterministic evaluation only")
    affinity = None
    if args.cpus:
        from importlib import import_module

        process = import_module("psutil").Process()
        process.cpu_affinity(args.cpus)
        affinity = process.cpu_affinity()
        if set(affinity) != set(args.cpus):
            parser.error("Some of the requested logical CPUs are unavailable")
    if not torch.cuda.is_available() or not 1 <= args.batch <= args.games or args.repeats < 1:
        parser.error("Expected CUDA, positive repeats and at least one full batch")
    seeds = list(range(args.start, args.start + args.games))
    check_seeds(seeds)
    mode, rules, encoding = pinned_competitive_mode()
    checksum = hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
    if checksum != WEIGHTS:
        parser.error("Expected the frozen Small BC weights")
    torch.set_num_threads(1)
    actor = load_tactical_policy(
        args.checkpoint,
        torch.device("cuda"),
        expected_encoding=encoding,
        allow_missing_encoding=True,
    ).eval()
    arms = ["fresh", "reuse", "graphs"]
    if args.parallel_batches > 1:
        arms.append("overlap")
    if args.compare_headless:
        arms = [arms[-1], "headless"]
    if args.compare_rolling:
        arms = ["headless", "rolling"]
    if args.compare_fields:
        arms = ["parallel", "wide"] if args.compare_fields == 4 else ["headless", "parallel"]
    if args.compare_async_readback:
        arms = ["collector", "workers"]
    samples: dict[str, list[float]] = {k: [] for k in arms}
    expected = None
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("w", encoding="utf-8") as log:

        def emit(**row: Any) -> None:
            print(json.dumps(row), file=log, flush=True)

        emit(
            checkpoint=checksum,
            rules=rules,
            encoding=encoding,
            gpu=torch.cuda.get_device_name(),
            cpus=affinity,
            torch=torch.__version__,
            backend="node",
            precision="fp32",
            stochastic=args.stochastic,
            seeds=seeds,
            batch=args.batch,
            parallel_batches=args.parallel_batches,
            seats=args.seats,
            repeats=args.repeats,
            optimizer_steps=0,
            headless_sha256=headless_hash()
            if args.compare_headless
            or args.compare_rolling
            or args.compare_fields
            or args.compare_async_readback
            else None,
            parallel_sha256=parallel_fields_hash()
            if args.compare_fields or args.compare_async_readback > 1
            else None,
        )
        for repeat in range(args.repeats):
            pivot = repeat % len(arms)
            for arm in arms[pivot:] + arms[:pivot]:
                torch.manual_seed(842)
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                started = perf_counter()
                threads = {"parallel": 2, "wide": 4}.get(arm, 0)
                if args.compare_async_readback > 1:
                    threads = args.compare_async_readback
                headless = arm in ("headless", "rolling", "collector", "workers") or threads > 0
                graphs = arm in ("graphs", "overlap") or headless
                sampler = PackedGraphInference(actor, False) if args.stochastic and graphs else None
                games = []
                times = []
                overlap = arm == "overlap" or (headless and args.parallel_batches > 1)
                slots = (
                    min(args.games, args.batch * args.parallel_batches) if overlap else args.batch
                )
                with (
                    closing(
                        CompetitiveWorkers(slots, omit_renderer=headless, parallel_fields=threads)
                    )
                    if arm != "fresh"
                    else nullcontext()
                ) as workers:
                    # Match the evaluation CLI when reused workers can host multiple batches.
                    rolling = arm in ("rolling", "workers", "collector") or (
                        bool(args.compare_fields) and overlap
                    )
                    window = len(seeds) if rolling else slots
                    for start in range(0, len(seeds), window):
                        batch = seeds[start : start + window]
                        t = perf_counter()
                        games.extend(
                            play_batch(
                                actor,
                                mode,
                                batch,
                                tuple(range(args.seats)),
                                [None] * len(batch),
                                deterministic=not args.stochastic,
                                collect=True,
                                record_actions=True,
                                packed_actor_readback=True,
                                async_actor_readback=arm == "workers",
                                workers=workers,
                                sampler=sampler,
                                omit_renderer=headless,
                                parallel_fields=threads,
                                greedy_graphs=not args.stochastic and graphs,
                                eval_batch_size=args.batch if overlap else 0,
                                env_workers=slots if rolling else 0,
                            )
                        )
                        times.append(perf_counter() - t)
                torch.cuda.synchronize()
                elapsed = perf_counter() - started
                actual = receipt(games)
                emit(
                    arm=arm,
                    repeat=repeat,
                    field_threads=threads or 1,
                    total_s=elapsed,
                    batches_s=times,
                    rolling=rolling and slots < len(seeds),
                    peak_cuda_reserved_bytes=torch.cuda.max_memory_reserved(),
                    peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(),
                    **actual,
                )
                if expected is None:
                    expected = actual
                if actual != expected:
                    fields = sorted(k for k in actual if expected[k] != actual[k])
                    raise ValueError(f"Unequal rollout for {arm} in {fields}")
                samples[arm].append(elapsed)
        assert expected is not None
        for arm, values in samples.items():
            median = statistics.median(values)
            rate = expected["decisions"] / median
            effective = expected["nonforced"] / median
            emit(arm=arm, median_s=median, decisions_s=rate, nonforced_s=effective)
            print(arm, round(rate, 1), "decisions/s,", round(effective, 1), "non-forced/s")


if __name__ == "__main__":
    main()
