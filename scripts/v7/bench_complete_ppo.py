"""Compare complete, fresh PPO updates and verify their on-policy data.

Use scratch model/Adam states only. The first update can also compare compact
training. Later samples from two numerically different policies are not paired.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path
from time import perf_counter
from typing import Any

import torch
from audit_native_openings import WEIGHTS


def optimizer_digest(optimizer: dict[str, Any]) -> str:
    """Include all parameter groups, steps and moment tensors outside the timer."""
    digest = hashlib.sha256(json.dumps(optimizer["param_groups"], sort_keys=True).encode())
    for key, fields in sorted(optimizer["state"].items()):
        for name, value in sorted(fields.items()):
            if not isinstance(value, torch.Tensor) or not torch.isfinite(value).all().item():
                raise ValueError(f"Invalid AdamW state for {key}/{name}")
            digest.update(json.dumps([key, name, str(value.dtype), list(value.shape)]).encode())
            digest.update(value.contiguous().numpy().tobytes())
    return digest.hexdigest()


def model_digest(state: dict[str, torch.Tensor]) -> str:
    """Check bytes across repeats, including any change between signed zeros."""
    digest = hashlib.sha256()
    for name, value in sorted(state.items()):
        tensor = value.detach().contiguous()
        digest.update(json.dumps([name, str(tensor.dtype), list(tensor.shape)]).encode())
        digest.update(tensor.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def run(folder: Path, command: list[str]) -> tuple[dict[str, Any], dict[str, torch.Tensor]]:
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", UV_THREADPOOL_SIZE="1")
    start = perf_counter()
    subprocess.run(
        [sys.executable, "-m", "ash_rl.competitive_ppo", "--run-dir", str(folder), *command],
        env=env,
        check=True,
        stdout=subprocess.DEVNULL,
    )
    wall = perf_counter() - start
    metrics = [json.loads(s) for s in (folder / "metrics.jsonl").read_text().splitlines()]
    state = torch.load(folder / "latest.pt", map_location="cpu", weights_only=True)
    if any(row["rollout_retries"] for row in metrics):
        raise RuntimeError("A worker restart invalidated a timing sample")
    elapsed = sum(row["elapsed_s"] for row in metrics)
    return dict(
        command=command,
        updates=metrics,
        spec=state["spec"],
        model_sha256=model_digest(state["model_state_dict"]),
        optimizer_sha256=optimizer_digest(state["optimizer"]),
        process_s=wall,
        elapsed_s=elapsed,
        rollout_s=sum(row["rollout_s"] for row in metrics),
        update_s=sum(row["update_s"] for row in metrics),
        nonforced_s=sum(row["nonforced_decisions"] for row in metrics) / elapsed,
    ), state["model_state_dict"]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--pairs", type=int, default=3)
    p.add_argument("--updates", type=int, default=1)
    p.add_argument("--minibatch", type=int, default=32)
    p.add_argument("--games", type=int, default=4)
    p.add_argument("--env-workers", type=int, default=0, help="Cap active games in each arm")
    p.add_argument("--seed", type=int, default=99331)
    p.add_argument(
        "--compact", action="store_true", help="Compare one update with compact training graphs"
    )
    p.add_argument(
        "--compact-training",
        action="store_true",
        help="Use compact training and cached rollout buffers in both arms",
    )
    p.add_argument(
        "--compare-readback",
        action="store_true",
        help="Compare separate readbacks to captured transfers",
    )
    p.add_argument(
        "--compare-runtime",
        action="store_true",
        help="Pair the V5 early configuration with headless, packed and resident rollout buffers",
    )
    p.add_argument(
        "--regular-kernels",
        action="store_true",
        help="Use the normal trainer kernel settings and report parameter drift",
    )
    p.add_argument(
        "--handover-checkpoint",
        type=Path,
        help="Use a temporary copy of the frozen Small BC policy for single-seat R13 play",
    )
    p.add_argument("--cpus", type=int, nargs="+", help="Pin parent and child processes")
    p.add_argument(
        "--compare-fields",
        nargs="?",
        const=2,
        default=0,
        type=int,
        choices=(2, 4),
        help="Compare headless serial with two threads per game, or two with four if set to 4",
    )
    p.add_argument(
        "--compare-lookahead",
        type=int,
        choices=(2, 4),
        default=0,
        metavar="THREADS",
        help="Pair serial and precomputed R13 starts with THREADS per game",
    )
    groups = p.add_mutually_exclusive_group()
    groups.add_argument(
        "--sample-batch-size",
        type=int,
        default=0,
        metavar="GAMES",
        help="Use identical independent sampling groups in both arms, e.g. with --compare-fields",
    )
    groups.add_argument(
        "--compare-sampling",
        type=int,
        default=0,
        metavar="GAMES",
        help="Pair serial and overlapping fixed-seed sampling groups of GAMES matches",
    )
    p.add_argument(
        "--compare-actor-cache",
        type=int,
        choices=(1, 2, 4),
        default=0,
        nargs="?",
        const=1,
        metavar="THREADS",
        help="Compare per-replay BF16 casts with a refreshed copy at fixed threads per game",
    )
    p.add_argument(
        "--compare-actor-fusion",
        type=int,
        choices=(1, 2, 4),
        default=0,
        nargs="?",
        const=1,
        metavar="THREADS",
        help="Compare a cached BF16 sampler with and without CUDA fusion",
    )
    p.add_argument(
        "--compare-async-readback",
        type=int,
        choices=(1, 2, 4),
        default=0,
        nargs="?",
        const=2,
        metavar="THREADS",
        help="Compare worker readback with collector readback. BF16 uses the fused sampler",
    )
    p.add_argument(
        "--compare-fill",
        type=int,
        choices=(1, 2, 4),
        default=0,
        nargs="?",
        const=2,
        metavar="THREADS",
        help="Compare deterministic kernels with and without empty tensor fills",
    )
    p.add_argument(
        "--compare-throughput",
        type=int,
        choices=(1, 2, 4),
        default=0,
        nargs="?",
        const=2,
        metavar="THREADS",
        help="Compare combined runtime changes under the same sampling and training layout",
    )
    p.add_argument("--bf16", action="store_true")
    args = p.parse_args()
    if min(args.updates, args.pairs, args.minibatch, args.games) < 1:
        p.error("Expected positive counts")
    if args.env_workers < 0:
        p.error("Expected a nonnegative worker count")
    if (
        sum(
            (
                args.compare_readback,
                args.compact,
                args.compare_runtime,
                bool(args.compare_fields),
                bool(args.compare_actor_cache),
                bool(args.compare_actor_fusion),
                bool(args.compare_async_readback),
                bool(args.compare_fill),
                bool(args.compare_throughput),
                bool(args.compare_lookahead),
                bool(args.compare_sampling),
            )
        )
        > 1
    ):
        p.error("Compare one optimization at a time")
    if args.compare_actor_fusion and not args.bf16:
        p.error("--compare-actor-fusion needs --bf16")
    if args.compare_actor_cache and not args.bf16:
        p.error("--compare-actor-cache needs --bf16")
    if args.compare_fill and (args.regular_kernels or not args.sample_batch_size):
        p.error("--compare-fill needs --sample-batch-size and deterministic kernels")
    if args.compare_throughput and (args.regular_kernels or not args.sample_batch_size):
        p.error("--compare-throughput needs --sample-batch-size and deterministic kernels")
    if args.compare_async_readback and not args.sample_batch_size:
        p.error("--compare-async-readback needs --sample-batch-size")
    slots = min(args.env_workers or args.games, args.games)
    group_size = args.compare_sampling or args.sample_batch_size
    if group_size and (not 1 <= group_size <= slots or (slots < args.games and slots % group_size)):
        p.error("Independent sampling requires complete worker groups")
    if args.compare_sampling and group_size == slots:
        p.error("Sampling comparison requires room for more than one worker group")
    if args.compact_training and (args.compact or args.compare_runtime):
        p.error("--compact-training conflicts with --compact and --compare-runtime")
    if args.compact and args.updates != 1:
        p.error("Pair compact policy updates only on the same first rollout")
    if not torch.cuda.is_available():
        p.error("CUDA required")
    checkpoint = args.handover_checkpoint
    if args.compare_lookahead and (checkpoint is None or args.updates < 2):
        p.error("Lookahead requires --handover-checkpoint and at least two updates")
    if checkpoint and hashlib.sha256(checkpoint.read_bytes()).hexdigest() != WEIGHTS:
        p.error("Expected the frozen Small BC checkpoint")
    if args.cpus:
        from importlib import import_module

        import_module("psutil").Process().cpu_affinity(args.cpus)
    torch.set_num_threads(1)
    root = Path("runs/v75-local")
    root.mkdir(exist_ok=True, parents=True)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    common = [
        "--device",
        "cuda",
        "--seed",
        str(args.seed),
        "--model",
        "small_4m",
        "--learner-seats",
        "1" if checkpoint else "4",
        "--games-per-update",
        str(args.games),
        "--minibatch",
        str(args.minibatch),
        "--reward",
        "R2",
        "--epochs",
        "2",
        "--max-updates",
        str(args.updates),
        "--snapshot-every",
        "0",
        "--loss-metrics",
        "--audit-tape",
        "--reuse-workers",
        "--training-graph",
        "--exact-graph-inference",
    ]
    if args.env_workers and not args.compare_sampling:
        common += ["--env-workers", str(args.env_workers)]
    if not args.regular_kernels:
        common.append("--deterministic-training")
    if checkpoint:
        common += [
            "--init-policy",
            str(checkpoint),
            "--handover",
            "13",
            str(args.updates),
            "--require-handover",
        ]
    if not (args.compare_readback or args.compare_runtime or args.compare_throughput):
        common.append("--packed-actor-readback")
    if args.bf16:
        common.append("--bf16")
    if args.compact or args.compare_sampling:
        common.append("--omit-renderer")
    if args.compact or args.compare_sampling or args.compact_training:
        common += ["--cache-rollout", "--preallocate-gather"]
    if args.compact_training:
        common.append("--compact-tokens")
    if group_size:
        common += ["--sample-batch-size", str(group_size)]
    if args.compare_sampling:
        variant, options = "overlap", ["--env-workers", str(slots)]
    elif args.compare_lookahead:
        common += ["--parallel-fields", str(args.compare_lookahead)]
        variant, options = "lookahead", ["--lookahead-handover"]
    elif args.compare_throughput:
        # Keep the number of active games, sampling groups, shuffling, token
        # layout and update shapes identical so the entire optimizer is comparable.
        variant = "throughput"
        options = [
            "--omit-renderer",
            "--packed-actor-readback",
            "--async-actor-readback",
            "--exponential-sampling",
            "--skip-uninitialized-fill",
        ]
        if args.compare_throughput > 1:
            options += ["--parallel-fields", str(args.compare_throughput)]
        if args.bf16:
            options += ["--cache-bf16-actor", "--fused-bf16-actor", "--fused-bf16-training"]
    elif args.compare_async_readback or args.compare_fill:
        common.append("--omit-renderer")
        threads = args.compare_async_readback or args.compare_fill
        if threads > 1:
            common += ["--parallel-fields", str(threads)]
        if args.bf16:
            common += ["--cache-bf16-actor", "--fused-bf16-actor"]
        if args.compare_fill:
            common.append("--async-actor-readback")
            variant, options = "skip_fill", ["--skip-uninitialized-fill"]
        else:
            variant, options = "workers", ["--async-actor-readback"]
    elif args.compare_actor_cache or args.compare_actor_fusion:
        common.append("--omit-renderer")
        threads = args.compare_actor_cache or args.compare_actor_fusion
        if threads > 1:
            common += ["--parallel-fields", str(threads)]
        if args.compare_actor_fusion:
            common.append("--cache-bf16-actor")
            variant, options = "fused", ["--fused-bf16-actor"]
        else:
            variant, options = "cached", ["--cache-bf16-actor"]
    elif args.compare_fields:
        common.append("--omit-renderer")
        variant = "parallel4" if args.compare_fields == 4 else "parallel"
        options = ["--parallel-fields", str(args.compare_fields)]
    elif args.compare_runtime:
        variant = "runtime"
        options = [
            "--omit-renderer",
            "--packed-actor-readback",
            "--cache-rollout",
            "--preallocate-gather",
        ]
    elif args.compare_readback:
        common.append("--omit-renderer")
        variant, options = "readback", ["--packed-actor-readback"]
    elif args.compact:
        variant, options = "compact", ["--compact-tokens"]
    else:
        variant, options = "headless", ["--omit-renderer"]
    arms = {"control": common, variant: [*common, *options]}
    if args.compare_fields == 4:
        arms["control"] = [*common, "--parallel-fields", "2"]
    elif args.compare_sampling:
        arms["control"] = [*common, "--env-workers", str(args.compare_sampling)]
    rates: dict[str, list[float]] = {arm: [] for arm in arms}
    keys = (
        "tape_sha256",
        *(("scores_sha256",) if not args.regular_kernels else ()),
        "matches",
        "nonforced_decisions",
        "learner_decisions",
        "optimizer_samples",
    )
    with args.output.open("x", encoding="utf8") as out:
        print(
            json.dumps(
                dict(
                    gpu=torch.cuda.get_device_name(),
                    torch=torch.__version__,
                    pairs=args.pairs,
                    cpus=args.cpus,
                )
            ),
            file=out,
        )
        reference = None
        expected_optimizer = None
        expected_model = None
        for pair in range(args.pairs):
            models = {}
            for arm in list(arms)[:: (-1 if pair % 2 else 1)]:
                with tempfile.TemporaryDirectory(dir=root) as tmp:
                    sample, model = run(Path(tmp), arms[arm])
                command = arms[arm]
                if sample["spec"].get("compact_tokens", False) != ("--compact-tokens" in command):
                    raise ValueError("Incorrect compact training setting in the checkpoint")
                if args.compact_training and any(
                    not row["cache_rollout"] or not row["preallocate_gather"]
                    for row in sample["updates"]
                ):
                    raise ValueError("Missing resident buffers in compact training")
                if "--parallel-fields" in command:
                    threads = int(command[command.index("--parallel-fields") + 1])
                    if sample["spec"].get("normal_field_threads") != threads:
                        raise ValueError("Incorrect parallel field thread count in the checkpoint")
                if sample["spec"].get("sample_batch_size", 0) != group_size:
                    raise ValueError("Incorrect sampling group size in the checkpoint")
                for field in (
                    "skip_uninitialized_fill",
                    "async_actor_readback",
                    "exponential_sampling",
                    "fused_bf16_actor",
                    "cache_bf16_actor",
                    "fused_bf16_training",
                ):
                    enabled = f"--{field.replace('_', '-')}" in command
                    if sample["spec"].get(field, False) != enabled:
                        raise ValueError(f"Incorrect {field} setting in the checkpoint")
                if args.compare_lookahead and (
                    sample["spec"].get("lookahead_handover", False) != (arm == "lookahead")
                ):
                    raise ValueError("Incorrect lookahead setting in the checkpoint")
                if not (args.regular_kernels or args.compact):
                    if expected_model is None:
                        expected_model = sample["model_sha256"]
                    if expected_model != sample["model_sha256"]:
                        raise ValueError(f"Different model after exact updates: {pair}/{arm}")
                    if expected_optimizer is None:
                        expected_optimizer = sample["optimizer_sha256"]
                    if expected_optimizer != sample["optimizer_sha256"]:
                        raise ValueError(f"Different optimizer after exact updates: {pair}/{arm}")
                if not all(torch.isfinite(t).all().item() for t in model.values()):
                    raise ValueError("Non-finite model parameters")
                if len(sample["updates"]) != args.updates:
                    raise ValueError("PPO update budget was not met")
                workload = [[row[k] for k in keys] for row in sample["updates"]]
                if reference is None:
                    reference = workload
                if workload != reference:
                    raise ValueError(
                        f"Different rollout or optimizer sample count in pair {pair} / {arm}"
                    )
                models[arm] = model
                rates[arm].append(sample["nonforced_s"])
                print(json.dumps(dict(pair=pair, arm=arm, **sample)), file=out, flush=True)
                print(pair, arm, round(sample["nonforced_s"], 2), "non-forced/s", flush=True)
            if models["control"].keys() != models[variant].keys():
                raise ValueError("Model architecture changed")
            delta = max(
                (param - models[variant][name]).abs().max().item()
                for name, param in models["control"].items()
            )
            print(json.dumps(dict(pair=pair, max_abs=delta), allow_nan=False), file=out, flush=True)
            if delta and not (args.compact or args.regular_kernels):
                raise ValueError(f"Different model after exact updates: {delta}")
        if checkpoint and hashlib.sha256(checkpoint.read_bytes()).hexdigest() != WEIGHTS:
            raise ValueError("Input checkpoint changed during the benchmark")
        for arm, values in rates.items():
            print(json.dumps(dict(arm=arm, median_nonforced_s=statistics.median(values))), file=out)


if __name__ == "__main__":
    main()
