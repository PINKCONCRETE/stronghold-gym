"""Paired PPO update benchmark on one immutable batch of complete Node trajectories."""

import argparse
import copy
import hashlib
import json
import statistics
import time
from importlib import import_module

import numpy as np
import torch

from ash_rl.competitive_ppo import PRESETS, update_policy
from ash_rl.competitive_rollout import pinned_competitive_mode, play_batch
from ash_rl.ppo_graph import TrainingGraph
from ash_rl.tactical_model import StrongholdTacticalPolicy


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", choices=PRESETS, default="small_4m")
    p.add_argument("--device", default="cuda")
    p.add_argument("--games", type=int, default=2)
    p.add_argument("--repeats", type=int, default=4)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--minibatch", type=int, default=32)
    p.add_argument("--seed", type=int, default=2042)
    p.add_argument(
        "--compare-devices",
        action="store_true",
        help="Compare CPU and CUDA streaming updates on one GPU-generated tape",
    )
    p.add_argument("--cpus", type=int, nargs="+", help="Pin actor and learner processes")
    p.add_argument("--cpu-threads", type=int, default=1)
    p.add_argument("--bf16", action="store_true")
    p.add_argument("--compare-training-graph", action="store_true")
    p.add_argument(
        "--compare-compact-graph",
        action="store_true",
        help="Compare resident, compact, CUDA graph and bucketed graph updates on the same tape",
    )
    p.add_argument(
        "--compare-compact",
        action="store_true",
        help="Pair the same streaming update with and without token compaction",
    )
    p.add_argument(
        "--preallocate-gather",
        action="store_true",
        help="Use reusable gather buffers in the resident arm of the benchmark",
    )
    args = p.parse_args()
    if min(args.games, args.repeats, args.epochs, args.minibatch, args.cpu_threads) < 1:
        p.error("positive budgets required")
    use_graph = args.compare_training_graph or args.compare_compact_graph
    if (
        sum(
            [
                args.compare_compact,
                args.compare_training_graph,
                args.compare_devices,
                args.compare_compact_graph,
            ]
        )
        > 1
    ):
        p.error("Choose one paired experiment")
    device = torch.device(args.device)
    if (args.compare_devices or use_graph) and device.type != "cuda":
        p.error("CUDA required for device or training graph comparison")
    if args.cpus:
        import_module("psutil").Process().cpu_affinity(args.cpus)
    torch.set_num_threads(args.cpu_threads)
    mode, rules, encoding = pinned_competitive_mode()
    torch.manual_seed(args.seed)
    initial = StrongholdTacticalPolicy(args.model).to(device)
    games = play_batch(
        initial.eval(),
        mode,
        list(range(args.seed, args.seed + args.games)),
        (0, 1, 2, 3),
        [None] * args.games,
        deterministic=False,
        collect=True,
        bf16=args.bf16,
    )
    digest = hashlib.sha256()
    for game in games:
        for seat, tr in sorted(game.trajectories.items()):
            digest.update(np.asarray([game.seed, seat, len(tr.frames)], dtype="<i8").tobytes())
            digest.update(np.stack(tr.frames).tobytes())
            digest.update(np.stack(tr.actions).tobytes())
            digest.update(np.array(tr.logp, dtype="<f4").tobytes())
    cfg = argparse.Namespace(
        **vars(args),
        reward="R2",
        shaping_decisions=1000000,
        gae_lambda=0.99,
        survival_weight=2.0,
        share_weight=1.0,
        entropy=0.008,
        target_kl=0.03,
        loss_metrics=True,
        device_shuffle=False,
    )
    names: tuple[str, ...] = (
        "stream",
        "graph"
        if args.compare_training_graph
        else "compact"
        if args.compare_compact
        else "resident",
    )
    rollout_device = device
    if args.compare_devices:
        names = ("cpu", "cuda")
    if args.compare_compact_graph:
        names = ("resident", "graph", "compact", "compact_graph")
    times: dict[str, list[float]] = {k: [] for k in names}
    receipts: list[dict[str, object]] = []
    reference: tuple[list[torch.Tensor], dict[str, float | int]] | None
    for pair in range(args.repeats + 1):
        reference = None
        offset = pair % len(names)
        ordered: tuple[str, ...] = names[offset:] + names[:offset]
        for name in ordered:
            device = torch.device("cpu") if name == "cpu" else rollout_device
            model = copy.deepcopy(initial).to(device)
            optimizer = torch.optim.AdamW(
                model.parameters(), lr=7.5e-5, eps=1e-5, fused=device.type == "cuda"
            )
            cfg.cache_rollout = name == "resident" or args.compare_compact_graph
            cfg.compact_tokens = name in ("compact", "compact_graph")
            graph = (
                TrainingGraph(model, args.minibatch) if name in ("graph", "compact_graph") else None
            )
            preparation = None
            if use_graph:
                torch.cuda.synchronize()
                warm_start = time.perf_counter()
                update_policy(
                    model,
                    optimizer,
                    games,
                    cfg,
                    np.random.default_rng(args.seed),
                    device,
                    args.bf16,
                    0,
                    graph,
                )
                torch.cuda.synchronize()
                preparation = time.perf_counter() - warm_start
                model.load_state_dict(initial.state_dict())
                optimizer.state.clear()
            if device.type == "cuda":
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
            started = time.perf_counter()
            metrics = update_policy(
                model,
                optimizer,
                games,
                cfg,
                np.random.default_rng(args.seed),
                device,
                args.bf16,
                0,
                graph,
            )
            if device.type == "cuda":
                torch.cuda.synchronize()
            elapsed = time.perf_counter() - started
            weights = [v.detach().cpu().clone() for v in model.parameters()]
            if reference is None:
                reference = (weights, metrics)
                difference = None
            else:
                difference = max(
                    (v - w).abs().max().item() for v, w in zip(weights, reference[0], strict=True)
                )
                if metrics["optimizer_samples"] != reference[1]["optimizer_samples"]:
                    raise ValueError("Different PPO epoch count in paired measurement")
            if pair:
                times[name].append(elapsed)
            receipts.append(
                dict(
                    pair=pair,
                    backend=name,
                    seconds=elapsed,
                    preparation_seconds=preparation,
                    max_parameter_delta_to_pair=difference,
                    peak_allocated_bytes=torch.cuda.max_memory_allocated()
                    if device.type == "cuda"
                    else None,
                    **metrics,
                )
            )
            del model, optimizer, graph
    print(
        json.dumps(
            dict(
                config=vars(args),
                rules=rules,
                encoding=encoding,
                tape_sha256=digest.hexdigest(),
                hardware=torch.cuda.get_device_name(rollout_device)
                if rollout_device.type == "cuda"
                else "cpu",
                torch=torch.__version__,
                median_seconds={k: statistics.median(v) for k, v in times.items()},
                trials=receipts,
            ),
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
