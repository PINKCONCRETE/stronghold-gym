"""Complete-match PPO for seat survival and unconditional personal boss damage share."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import time
from collections import Counter
from contextlib import ExitStack
from copy import deepcopy
from dataclasses import asdict
from importlib import import_module
from pathlib import Path
from statistics import mean
from typing import Any

import numpy as np
import torch

from ash_core.config import DifficultyMode, MatchFormat, ModeConfig, RewardConfig
from ash_core.tactical_schema import unpack_tactical_binary_batch
from ash_rl.competitive_rollout import (
    CompetitiveWorkers,
    Game,
    GraphInference,
    PackedGraphInference,
    Trajectory,
    pinned_competitive_mode,
    play_batch,
)
from ash_rl.personal_outcome import PersonalOutcome
from ash_rl.ppo import _compute_gae_1d_np
from ash_rl.ppo_graph import TrainingGraph, backward
from ash_rl.rollout_cache import RolloutCache
from ash_rl.run_manifest import file_hash, headless_hash, parallel_fields_hash
from ash_rl.tactical_eval import rule_fingerprint
from ash_rl.tactical_model import StrongholdTacticalPolicy, load_tactical_policy
from ash_rl.token_plan import TokenPlan
from ash_sim.tactical_env import TacticalWorkerDisconnectedError

PRESETS = ("tiny_1m", "small_4m", "base_8m", "medium_12m", "large_16m")
EVAL_SEED_START = 2_000_000_000


def curriculum_mode(base: ModeConfig, level: int) -> ModeConfig:
    if level >= 5:
        return base
    mode_id = (
        "mode_single_funny",
        "mode_single_5",
        "mode_single_10",
        "mode_single_15",
        "mode_single_20",
    )[level]
    return base.model_copy(
        update=dict(
            match_format=MatchFormat.SOLO_STANDARD if level else MatchFormat.SOLO_RAPID,
            difficulty=(
                DifficultyMode.FAST,
                DifficultyMode.STANDARD,
                DifficultyMode.HAZARD,
                DifficultyMode.EXTREME,
                DifficultyMode.ULTIMATE,
            )[level],
            mode_id=mode_id,
            num_seats=1,
        )
    )


def reward_streams(
    outcome: PersonalOutcome, tr: Trajectory, kind: str, solo: bool, shaping_scale: float
) -> tuple[list[float], list[float]]:
    if kind == "R0":
        return tr.legacy_survival, tr.legacy_comp
    n = len(tr.frames)
    survival, damage = [0.0] * n, [0.0] * n
    survival[-1], damage[-1] = outcome.rewards(1.0, 1.0)
    if kind == "R1" or solo:
        damage[-1] = outcome.alive * outcome.damage / 1_000_000
    if kind == "R4":
        for t in range(n - 1):
            survival[t] = shaping_scale * (tr.rounds[t + 1] - tr.rounds[t]) / 14
    return survival, damage


def update_policy(
    policy: StrongholdTacticalPolicy,
    optimizer: torch.optim.Optimizer,
    games: list[Game],
    args: argparse.Namespace,
    rng: np.random.Generator,
    device: torch.device,
    bf16: bool,
    steps: int,
    training_graph: TrainingGraph | None = None,
) -> dict[str, float | int]:
    frames, actions, old_lp, advantages, returns = [], [], [], [], []
    nonforced = 0
    for game in games:
        for seat, tr in game.trajectories.items():
            n = len(tr.frames)
            row = game.outcomes[seat]
            rs, rdmg = reward_streams(
                row,
                tr,
                args.reward,
                len(game.outcomes) == 1,
                max(0.0, 1.0 - steps / args.shaping_decisions),
            )
            ac, rc = _compute_gae_1d_np(
                rs, tr.survival_values, [0.0] * n, 0.0, 1.0, 1.0, args.gae_lambda
            )
            ad, rd = _compute_gae_1d_np(
                rdmg, tr.share_values, [0.0] * n, 0.0, 1.0, 1.0, args.gae_lambda
            )
            advantages.append(
                ac + ad
                if args.reward == "R0"
                else args.survival_weight * ac + args.share_weight * ad
            )
            returns.append(np.stack((rc, rd), axis=1))
            frames.extend(tr.frames)
            actions.extend(tr.actions)
            old_lp.extend(tr.logp)
            nonforced += tr.nonforced
    raw = np.stack(frames)
    n_rows = len(raw)
    plan = None
    if getattr(args, "compact_tokens", False):
        if policy.num_experts > 1:
            raise ValueError("Compact PPO updates require dense feedforward blocks")
        plan = TokenPlan(raw, bucketed=training_graph is not None)
    cache = None
    cached_indices = None
    if args.cache_rollout:
        cache = RolloutCache(raw, device, args.minibatch if args.preallocate_gather else 0)
        if plan is not None and device.type == "cuda":
            cached_indices = torch.from_numpy(plan.indices).to(device)
        del raw
    act = torch.as_tensor(np.stack(actions), device=device)
    old = torch.tensor(old_lp, device=device)
    target = torch.as_tensor(np.concatenate(returns), device=device)
    adv = torch.as_tensor(np.concatenate(advantages), device=device)
    adv = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-8)
    consumed = 0
    totals = torch.zeros(3, device=device) if args.loss_metrics else None
    policy.train()
    generator = None
    if args.device_shuffle:
        generator = torch.Generator(device=device).manual_seed(int(rng.integers(2**63 - 1)))
    for _ in range(args.epochs):
        epoch_kl = torch.zeros((), device=device)
        if generator is not None:
            order = torch.randperm(n_rows, device=device, generator=generator)
        else:
            order = torch.from_numpy(rng.permutation(n_rows))
        # Transfer one permutation per epoch. The CPU copy still determines
        # compact graph widths without a device-to-host synchronization.
        device_order = order.to(device)
        for start in range(0, n_rows, args.minibatch):
            end = start + args.minibatch
            idx = order[start:end]
            gpu_idx = device_order[start:end]
            if cache is None:
                obs = unpack_tactical_binary_batch(raw[idx.numpy()], device)
            else:
                obs = cache.gather(gpu_idx)
            if plan is not None:
                if cached_indices is None:
                    obs["encoder_indices"] = plan.batch(idx, device)
                else:
                    width = int(plan.count[idx.numpy()].max())
                    obs["encoder_indices"] = cached_indices.index_select(0, gpu_idx)[:, :width]
            values = (act[gpu_idx], old[gpu_idx], adv[gpu_idx], target[gpu_idx])
            optimizer.zero_grad(set_to_none=True)
            if training_graph is None:
                pg, critic, entropy, batch_kl = backward(policy, obs, *values, bf16, args.entropy)
                torch.nn.utils.clip_grad_norm_(policy.parameters(), 0.5, error_if_nonfinite=True)
            else:
                pg, critic, entropy, batch_kl = training_graph.run(
                    obs, values, bf16, args.entropy, max_norm=0.5
                )
            if totals is not None:
                totals += torch.stack((pg, critic, entropy)).detach() * len(idx)
            optimizer.step()
            epoch_kl += batch_kl
            consumed += len(idx)
        kl = float(epoch_kl / n_rows)
        if kl > args.target_kl:
            break
    diagnostics = (
        dict(
            zip(
                ("policy_loss", "critic_loss", "entropy"), (totals / consumed).tolist(), strict=True
            )
        )
        if totals is not None
        else {}
    )
    return dict(
        **diagnostics,
        learner_decisions=n_rows,
        nonforced_decisions=nonforced,
        optimizer_samples=consumed,
        approx_kl=kl,
    )


def bf16_sampling_actor(
    policy: StrongholdTacticalPolicy, *, fused: bool = False
) -> StrongholdTacticalPolicy:
    """Keep CUDA autocast's linear weights outside per-decision graph replays."""
    if fused:
        from ash_rl.fused_inference import frozen_bf16

        return frozen_bf16(policy)
    actor = deepcopy(policy).requires_grad_(False).eval()
    actor._fused_training = False
    for layer in actor.modules():
        if isinstance(layer, torch.nn.Linear):
            layer.bfloat16()
    return actor


def atomic_save(payload: dict[str, Any], path: Path) -> None:
    temp = path.with_suffix(".tmp")
    torch.save(payload, temp)
    temp.replace(path)


def main(argv: list[str] | None = None) -> None:
    with ExitStack() as resources:
        train(argv, resources)


def train(argv: list[str] | None, resources: ExitStack) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument(
        "--resume", action="store_true", help="Resume latest.pt at a complete-match boundary"
    )
    p.add_argument("--model", choices=PRESETS, default="small_4m")
    p.add_argument(
        "--decisions", type=int, default=100_000, help="Cumulative learner decision target"
    )
    p.add_argument("--games-per-update", type=int, default=8)
    p.add_argument(
        "--env-workers",
        type=int,
        default=0,
        help="Maximum live games. Zero starts every game in the update together.",
    )
    p.add_argument(
        "--reuse-workers", action="store_true", help="Reset exact workers between updates"
    )
    p.add_argument(
        "--sample-batch-size",
        type=int,
        default=0,
        help="Overlap independent groups of this many games using a fixed RNG per group",
    )
    p.add_argument(
        "--ready-first",
        action="store_true",
        help="Infer as workers return within the current complete-match batch",
    )
    p.add_argument(
        "--prefetch-handover",
        action="store_true",
        help="Use idle persistent workers for the next update's Bot-only handover prefix",
    )
    p.add_argument(
        "--loss-metrics", action="store_true", help="Log sample-weighted optimizer diagnostics"
    )
    p.add_argument(
        "--packed-actor-readback",
        action="store_true",
        help="Transfer sampled actions, log probabilities and values in one CUDA read",
    )
    p.add_argument(
        "--require-handover",
        action="store_true",
        help="Reject a failed handover before accepting a trajectory or updating PPO",
    )
    p.add_argument(
        "--deterministic-training",
        action="store_true",
        help="Require deterministic PyTorch kernels for same-device checkpoint comparisons",
    )
    p.add_argument(
        "--skip-uninitialized-fill",
        action="store_true",
        help="Keep deterministic CUDA kernels but skip diagnostic fills of empty tensors",
    )
    p.add_argument("--learner-seats", type=int, choices=(1, 2, 4), default=1)
    p.add_argument(
        "--handover",
        type=int,
        nargs=2,
        metavar=("ROUND", "UPDATES"),
        help="Start with exact Bot handovers in ultimate alliance, then return to R1",
    )
    p.add_argument(
        "--opponent",
        action="append",
        default=[],
        help="Repeat bot or a frozen tactical checkpoint to sample one opponent per match",
    )
    p.add_argument("--seed", type=int, default=2042)
    p.add_argument("--reward", choices=("R0", "R1", "R2", "R4"), default="R2")
    p.add_argument("--shaping-decisions", type=int, default=1_000_000)
    p.add_argument("--curriculum", action="store_true")
    p.add_argument(
        "--audit-tape",
        action="store_true",
        help="Hash ordered observations/actions after each measured update",
    )
    p.add_argument("--curriculum-games", type=int, default=64)
    p.add_argument("--curriculum-survival", type=float, default=0.55)
    p.add_argument("--revisit-prob", type=float, default=0.10)
    p.add_argument("--init-policy", type=Path, help="Warm-start a tactical BC/PPO policy")
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument(
        "--cache-rollout",
        action="store_true",
        help="Decode the rollout once and gather resident observation fields",
    )
    p.add_argument(
        "--preallocate-gather",
        action="store_true",
        help="Reuse three minibatch buffers throughout each cached PPO update",
    )
    p.add_argument(
        "--device-shuffle",
        action="store_true",
        help="Use a dedicated device RNG for minibatches (requires --cache-rollout)",
    )
    p.add_argument("--minibatch", type=int, default=64)
    p.add_argument(
        "--compact-tokens",
        action="store_true",
        help="Skip unused transformer queries/keys in dense PPO updates",
    )
    p.add_argument("--lr", type=float, default=7.5e-5)
    p.add_argument("--gae-lambda", type=float, default=0.99)
    p.add_argument("--entropy", type=float, default=0.008)
    p.add_argument("--target-kl", type=float, default=0.03)
    p.add_argument("--survival-weight", type=float, default=2.0)
    p.add_argument("--share-weight", type=float, default=1.0)
    p.add_argument("--device", default="auto")
    p.add_argument("--bf16", action="store_true")
    p.add_argument(
        "--async-actor-readback",
        action="store_true",
        help="Let independent worker groups wait for their own packed CUDA actions",
    )
    p.add_argument(
        "--cache-bf16-actor",
        action="store_true",
        help="Keep a sampling copy with BF16 linear weights, refreshed before each rollout",
    )
    p.add_argument(
        "--fused-bf16-actor",
        action="store_true",
        help="Fuse the cached dense BF16 sampling encoder (192-wide, NVIDIA SM 80+ and NVRTC)",
    )
    p.add_argument(
        "--exponential-sampling",
        action="store_true",
        help="Draw each CUDA categorical action using one exponential variate per class",
    )
    p.add_argument(
        "--fused-bf16-training",
        action="store_true",
        help="Fuse residual normalization and SwiGLU in dense 192-wide BF16 training graphs",
    )
    p.add_argument(
        "--training-graph",
        action="store_true",
        help="Capture fixed-size PPO forward/backward on CUDA",
    )
    p.add_argument(
        "--cuda-graphs",
        action="store_true",
        help="Capture the sampled learner forward by batch size",
    )
    p.add_argument("--snapshot-every", type=int, default=10)
    p.add_argument(
        "--history-size",
        type=int,
        default=0,
        help="Include the most recent N frozen policies in opponent sampling",
    )
    p.add_argument(
        "--max-updates", type=int, help="Stop at this cumulative update, e.g. for a benchmark"
    )
    p.add_argument(
        "--stop-file", type=Path, help="Stop at a completed update boundary when this file appears"
    )
    p.add_argument("--match-library", type=Path, help="Use the frozen Node + Rust match backend")
    p.add_argument(
        "--omit-renderer",
        action="store_true",
        help="Skip client-only battle rendering and socket views",
    )
    p.add_argument(
        "--parallel-fields",
        nargs="?",
        const=2,
        default=0,
        type=int,
        choices=(2, 4),
        help="Use two or four headless Node threads per game for independent normal fields",
    )
    p.add_argument(
        "--command-actions", action="store_true", help="Use legal command macro observations"
    )
    p.add_argument(
        "--exact-graph-inference",
        action="store_true",
        help="Capture unpadded sampling batches and unpack wire observations on device",
    )
    p.add_argument(
        "--save-replays",
        action="store_true",
        help="Save the executable seed, seat actions and full settlement for each update",
    )
    p.add_argument(
        "--lookahead-handover",
        action="store_true",
        help="Use a second worker group for the next batch's policy-independent Bot resets",
    )
    args = p.parse_args(argv)
    if args.parallel_fields:
        if args.match_library:
            p.error("--parallel-fields requires pure Node without --match-library")
        args.omit_renderer = True
    if args.deterministic_training:
        previous_config = os.environ.get("CUBLAS_WORKSPACE_CONFIG")
        if previous_config not in (":4096:8", ":16:8"):
            if torch.cuda.is_initialized():  # type: ignore[no-untyped-call]
                p.error("Set CUBLAS_WORKSPACE_CONFIG=:4096:8 before initializing CUDA")
            if previous_config is None:
                resources.callback(os.environ.pop, "CUBLAS_WORKSPACE_CONFIG", None)
            else:
                resources.callback(
                    os.environ.__setitem__, "CUBLAS_WORKSPACE_CONFIG", previous_config
                )
            os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        resources.callback(
            torch.use_deterministic_algorithms,
            torch.are_deterministic_algorithms_enabled(),
            warn_only=torch.is_deterministic_algorithms_warn_only_enabled(),
        )
        torch.use_deterministic_algorithms(True)
    worker_count = min(args.env_workers or args.games_per_update, args.games_per_update)
    if args.sample_batch_size and (
        args.ready_first
        or not 1 <= args.sample_batch_size <= worker_count
        or (worker_count < args.games_per_update and worker_count % args.sample_batch_size)
    ):
        p.error("Independent sampling needs complete worker groups and cannot use --ready-first")
    if args.require_handover and not args.handover:
        p.error("--require-handover requires a handover course")
    if args.lookahead_handover and (
        not args.reuse_workers
        or not args.handover
        or args.prefetch_handover
        or args.history_size
        or any(op != "bot" for op in args.opponent)
    ):
        p.error(
            "Lookahead needs persistent handover workers, native Bot opponents and no idle prefetch"
        )
    if args.cuda_graphs and args.exact_graph_inference:
        p.error("Choose one graph inference implementation")
    if args.async_actor_readback and not (
        args.packed_actor_readback and args.exact_graph_inference and args.sample_batch_size
    ):
        p.error(
            "--async-actor-readback needs --packed-actor-readback, "
            "--exact-graph-inference and --sample-batch-size"
        )
    if args.exponential_sampling and not args.exact_graph_inference:
        p.error("--exponential-sampling requires --exact-graph-inference")
    if args.fused_bf16_training and not (args.bf16 and args.training_graph):
        p.error("--fused-bf16-training requires --bf16 and --training-graph")
    if args.fused_bf16_actor and not args.cache_bf16_actor:
        p.error("--fused-bf16-actor requires --cache-bf16-actor")
    if args.cache_bf16_actor and not (args.bf16 and args.exact_graph_inference):
        p.error("--cache-bf16-actor requires --bf16 and --exact-graph-inference")
    if args.prefetch_handover and not (args.reuse_workers and args.handover):
        p.error("--prefetch-handover needs persistent workers and a handover course")
    if args.compact_tokens and args.device_shuffle:
        p.error("Token compaction uses the host minibatch permutation")
    if args.handover and not (2 <= args.handover[0] <= 14 and args.handover[1] >= 1):
        p.error("--handover requires a round in 2..14 and a positive update count")
    if (args.device_shuffle or args.preallocate_gather) and not args.cache_rollout:
        p.error("--device-shuffle and --preallocate-gather require --cache-rollout")
    if (
        min(args.decisions, args.games_per_update, args.epochs, args.minibatch) < 1
        or args.env_workers < 0
        or (args.max_updates is not None and args.max_updates < 1)
        or min(args.curriculum_games, args.shaping_decisions) <= 0
        or not 0 <= args.revisit_prob < 1
        or not 0 <= args.curriculum_survival <= 1
        or not 0 < args.seed < EVAL_SEED_START
        or not 0 <= args.gae_lambda <= 1
        or not 0 < args.share_weight < args.survival_weight
        or not all(
            math.isfinite(x)
            for x in (
                args.survival_weight,
                args.share_weight,
                args.entropy,
                args.lr,
                args.target_kl,
            )
        )
        or min(args.lr, args.target_kl) <= 0
        or min(args.entropy, args.snapshot_every) < 0
    ):
        p.error("Invalid budget, seed, PPO settings or survival/share weights")
    if args.history_size < 0 or (args.history_size and not args.snapshot_every):
        p.error("History sampling requires a nonnegative size and periodic snapshots")
    if args.learner_seats == 4 and (args.opponent or args.history_size):
        p.error("Every seat is already controlled by the learner")
    if int(os.environ.get("WORLD_SIZE", "1")) > 1:
        p.error("Use one process per experiment and a separate run directory on each GPU")
    device = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    )
    if args.bf16 and (device.type != "cuda" or not torch.cuda.is_bf16_supported()):
        p.error("Requested BF16 requires a BF16-capable CUDA device")
    if (args.cuda_graphs or args.exact_graph_inference) and device.type != "cuda":
        p.error("CUDA graph inference requires a CUDA device")
    if args.skip_uninitialized_fill:
        if not args.deterministic_training or device.type != "cuda":
            p.error("--skip-uninitialized-fill requires --deterministic-training and CUDA")
        # This is process-wide, just like deterministic mode above. A caller
        # invoking main() in-process must get its original setting on any exit.
        settings = import_module("torch.utils.deterministic")
        resources.callback(
            setattr, settings, "fill_uninitialized_memory", settings.fill_uninitialized_memory
        )
        settings.fill_uninitialized_memory = False  # type: ignore[attr-defined]
    args.run_dir.mkdir(parents=True, exist_ok=True)
    path = args.run_dir / "latest.pt"
    if not args.resume and any(args.run_dir.iterdir()):
        p.error("Choose an empty run directory or resume latest.pt")
    mode, rules, encoding = pinned_competitive_mode(args.command_actions)
    if args.reward == "R0":
        # Historical tactical PPO initial reward calibration, held fixed for the control.
        mode = mode.model_copy(
            update={
                "reward": RewardConfig(
                    round_clear_bonus=0.12,
                    victory_base_bonus=8.0,
                    defeat_boss_progress_weight=3.5,
                    adversarial_boss_share_weight=4.0,
                    shaping_scale=0.0,
                    kill_ratio_bonus=0.03,
                    low_hp_danger_scale=1.0,
                    prep_waste_penalty=0.002,
                )
            }
        )
    torch.manual_seed(args.seed)
    spec = {
        k: v
        for k, v in vars(args).items()
        if k
        not in {
            "run_dir",
            "resume",
            "decisions",
            "snapshot_every",
            "device",
            "opponent",
            "init_policy",
            "max_updates",
            "stop_file",
            "reuse_workers",
            "omit_renderer",
            "parallel_fields",
            "match_library",
            "command_actions",
            "ready_first",
            "sample_batch_size",
            "packed_actor_readback",
            "async_actor_readback",
            "require_handover",
            "deterministic_training",
            "skip_uninitialized_fill",
            "cuda_graphs",
            "exact_graph_inference",
            "cache_bf16_actor",
            "fused_bf16_actor",
            "fused_bf16_training",
            "exponential_sampling",
            "env_workers",
            "loss_metrics",
            "audit_tape",
            "save_replays",
            "cache_rollout",
            "preallocate_gather",
            "device_shuffle",
            "compact_tokens",
            "training_graph",
            "handover",
            "prefetch_handover",
            "lookahead_handover",
        }
    }
    pool = args.opponent or ["bot"]
    if args.deterministic_training:
        spec["deterministic_training"] = True
    if args.skip_uninitialized_fill:
        spec["skip_uninitialized_fill"] = True
    if args.require_handover:
        spec["require_handover"] = True
    if args.handover:
        spec["handover"] = args.handover
    if args.prefetch_handover:
        spec["prefetch_handover"] = True
    if args.lookahead_handover:
        spec["lookahead_handover"] = True
    if args.match_library and os.environ.get("ASH_V5_BATTLE") == "1":
        spec["battle_kernels"] = "v5"
    if args.match_library and os.environ.get("ASH_V5_PARALLEL_FIELDS") == "1":
        spec["parallel_normal_fields"] = True
        if os.environ.get("ASH_V5_FIELD_GROUP") == "balanced":
            spec["balanced_normal_fields"] = True
        if os.environ.get("ASH_V5_FIELD_GROUP") == "adaptive":
            spec["normal_field_group"] = "adaptive"
        if os.environ.get("ASH_V5_LEARNER_FIELDS") == "1":
            spec["parallel_learner_normal_fields"] = True
    if args.match_library and os.environ.get("ASH_V5_SPATIAL") in ("1", "simd"):
        spec["batched_colliders"] = os.environ["ASH_V5_SPATIAL"]
    if args.match_library and os.environ.get("ASH_V5_HEADLESS") == "1":
        spec["omit_renderer"] = True
    if args.omit_renderer:
        spec["headless_sha256"] = headless_hash()
    if args.parallel_fields:
        spec["parallel_normal_fields"] = True
        spec["normal_field_threads"] = args.parallel_fields
        spec["parallel_sha256"] = parallel_fields_hash()
    if args.match_library and os.environ.get("ASH_V5_SKILL") == "1":
        spec["native_skill_state"] = True
    if args.match_library and os.environ.get("ASH_V5_BUFF") == "1":
        spec["native_buff_timers"] = True
    if args.device_shuffle:
        spec["device_shuffle"] = device.type
    if args.compact_tokens:
        spec["compact_tokens"] = True
    if args.training_graph:
        if device.type != "cuda":
            p.error("Training graphs require CUDA")
        spec["training_graph"] = True
    if args.ready_first:
        spec["ready_first"] = True
    if args.cuda_graphs:
        spec["cuda_graphs"] = True
    if args.exact_graph_inference:
        spec["exact_graph_inference"] = True
    if args.async_actor_readback:
        spec["async_actor_readback"] = True
    if args.cache_bf16_actor:
        spec["cache_bf16_actor"] = True
    if args.fused_bf16_actor:
        spec["fused_bf16_actor"] = True
    if args.fused_bf16_training:
        spec["fused_bf16_training"] = True
    if args.exponential_sampling:
        spec["exponential_sampling"] = True
    if args.sample_batch_size:
        spec["sample_batch_size"] = args.sample_batch_size
        spec["sampling_streams"] = "torch_seed_plus_group_v1"
    if worker_count < args.games_per_update:
        spec["env_workers"] = worker_count
    spec.update(
        rules=rules,
        encoding=encoding,
        objective=f"personal_v1_{args.reward}",
        backend="node_rust_exact" if args.match_library else "node_exact",
        gamma=1.0,
        parent_sha256=file_hash(args.init_policy) if args.init_policy else None,
        opponents=[file_hash(Path(o)) if o != "bot" else o for o in pool],
        freeze_every=args.snapshot_every if args.history_size else 0,
    )
    if args.match_library:
        spec["match_library_sha256"] = file_hash(args.match_library)
    opponents = [
        None
        if o == "bot"
        else load_tactical_policy(Path(o), device, expected_encoding=encoding).eval()
        for o in pool
    ]
    policy = StrongholdTacticalPolicy(preset=args.model).to(device)
    if args.init_policy and not args.resume:
        initial = load_tactical_policy(args.init_policy, device, expected_encoding=encoding)
        policy.load_state_dict(initial.state_dict(), strict=True)
        del initial
    optimizer = torch.optim.AdamW(
        policy.parameters(), lr=args.lr, eps=1e-5, fused=device.type == "cuda"
    )
    steps = episodes = updates = samples = 0
    level = 0 if args.curriculum else 5
    survival_window: list[bool] = []
    history: list[dict[str, Any]] = []
    historical_policies: list[StrongholdTacticalPolicy] = []
    if args.resume:
        prev = torch.load(path, map_location=device, weights_only=True)
        if prev["spec"] != spec:
            raise ValueError(
                "Resume requires the same rules, encoding, opponents and training configuration"
            )
        policy.load_state_dict(prev["model_state_dict"])
        optimizer.load_state_dict(prev["optimizer"])
        steps, episodes, updates, samples = prev["counters"]
        level, survival_window = prev["curriculum"]
        history = prev["history"]
        for entry in history:
            frozen = args.run_dir / entry["name"]
            if file_hash(frozen) != entry["sha256"]:
                raise ValueError("Historical opponent checkpoint changed")
            historical_policies.append(
                load_tactical_policy(frozen, device, expected_encoding=encoding).eval()
            )
        del prev
    print(
        json.dumps(dict(spec=spec, parameters=policy.param_count(), device=str(device))), flush=True
    )
    sampling_policy = (
        bf16_sampling_actor(policy, fused=args.fused_bf16_actor)
        if args.cache_bf16_actor
        else policy
    )
    workers = (
        CompetitiveWorkers(
            worker_count,
            args.match_library,
            args.command_actions,
            omit_renderer=args.omit_renderer,
            parallel_fields=args.parallel_fields,
        )
        if args.reuse_workers
        else None
    )
    graph_inference: GraphInference | PackedGraphInference | None = None
    if args.exact_graph_inference:
        graph_inference = PackedGraphInference(
            sampling_policy, args.bf16, exponential=args.exponential_sampling
        )
    elif args.cuda_graphs:
        graph_inference = GraphInference(policy, args.bf16)
    if args.fused_bf16_training:
        from ash_rl.fused_training import enable_fused_training

        enable_fused_training(policy)
    training_graph = TrainingGraph(policy, args.minibatch) if args.training_graph else None
    if workers is not None:
        resources.callback(workers.close)
    standby = None
    if args.lookahead_handover:
        standby = CompetitiveWorkers(
            worker_count,
            args.match_library,
            args.command_actions,
            omit_renderer=args.omit_renderer,
            parallel_fields=args.parallel_fields,
        )
        resources.callback(standby.close)
    while steps < args.decisions and (args.max_updates is None or updates < args.max_updates):
        if args.stop_file is not None and args.stop_file.exists():
            break
        start = time.perf_counter()
        cycle_wall = time.time()
        seeds = list(range(args.seed + episodes, args.seed + episodes + args.games_per_update))
        if seeds[-1] >= EVAL_SEED_START:
            raise ValueError("Training reached the reserved evaluation seed range")
        rng = np.random.default_rng([args.seed, updates])
        rollout_seed = int(rng.integers(2**63 - 1))
        pool_models = opponents + historical_policies
        pool_ids = spec["opponents"] + [entry["sha256"] for entry in history]
        sampled = rng.integers(len(pool_models), size=len(seeds)).tolist()
        stage = level
        if args.curriculum and level and rng.random() < args.revisit_prob:
            stage = int(rng.integers(level))
        start_round = 1
        if args.handover and updates < args.handover[1]:
            start_round = args.handover[0]
            stage = 5
        current = curriculum_mode(mode, stage)
        next_resets = None
        if (
            (args.prefetch_handover or standby is not None)
            and updates + 1 < args.handover[1]
            and (args.max_updates is None or updates + 1 < args.max_updates)
            and seeds[-1] + worker_count < EVAL_SEED_START
        ):
            next_resets = list(range(seeds[-1] + 1, seeds[-1] + 1 + worker_count))
        swap_groups = standby is not None and next_resets is not None
        if standby is not None and next_resets is not None:
            standby.prepare(
                current,
                tuple(range(min(current.num_seats, args.learner_seats))),
                start_round,
                next_resets,
            )
            next_resets = None
        if sampling_policy is not policy:
            # Copy into the same buffers captured by every graph. No parameter
            # changes until collection (including any retry) is complete.
            sampling_policy.load_state_dict(policy.state_dict())
        for attempt in range(2):
            torch.manual_seed(rollout_seed)
            try:
                games = play_batch(
                    sampling_policy.eval(),
                    current,
                    seeds,
                    tuple(range(min(current.num_seats, args.learner_seats))),
                    [pool_models[i] if current.num_seats > 1 else None for i in sampled],
                    deterministic=False,
                    collect=True,
                    record_actions=args.save_replays,
                    start_round=start_round,
                    allow_r1_fallback=start_round > 1 and not args.require_handover,
                    packed_actor_readback=args.packed_actor_readback,
                    async_actor_readback=args.async_actor_readback,
                    bf16=args.bf16,
                    workers=workers,
                    next_reset_seeds=next_resets,
                    match_library=args.match_library,
                    command_actions=args.command_actions,
                    omit_renderer=args.omit_renderer,
                    parallel_fields=args.parallel_fields,
                    ready_first=args.ready_first,
                    sample_batch_size=args.sample_batch_size,
                    sample_seed=rollout_seed if args.sample_batch_size else None,
                    sampler=graph_inference,
                    env_workers=worker_count,
                )
                break
            except (TacticalWorkerDisconnectedError, BrokenPipeError, ConnectionResetError):
                if attempt:
                    raise
        sampled_at = time.perf_counter()
        if swap_groups:
            workers, standby = standby, workers
        metrics = update_policy(
            policy, optimizer, games, args, rng, device, args.bf16, steps, training_graph
        )
        learned_at = time.perf_counter()
        steps += int(metrics["learner_decisions"])
        samples += int(metrics["optimizer_samples"])
        episodes += len(games)
        updates += 1
        if stage == level and level < 5:
            survival_window.extend(g.outcomes[0].alive for g in games)
            survival_window = survival_window[-args.curriculum_games :]
            if (
                len(survival_window) == args.curriculum_games
                and mean(survival_window) >= args.curriculum_survival
            ):
                level += 1
                survival_window.clear()
        if args.history_size and stage == 5 and updates % args.snapshot_every == 0:
            frozen = args.run_dir / f"opponent_{steps}.pt"
            atomic_save(
                dict(
                    model_state_dict=policy.state_dict(),
                    arch_cfg=policy.arch_config(),
                    global_step=steps,
                    spec=spec,
                ),
                frozen,
            )
            history.append(
                dict(
                    name=frozen.name,
                    sha256=file_hash(frozen),
                    decisions=steps,
                    model=args.model,
                    parameters=policy.param_count(),
                    rules=rules,
                    encoding=encoding,
                )
            )
            history = history[-args.history_size :]
            historical_policies.append(
                load_tactical_policy(frozen, device, expected_encoding=encoding).eval()
            )
            historical_policies = historical_policies[-args.history_size :]
        result = dict(
            model_state_dict=policy.state_dict(),
            arch_cfg=policy.arch_config(),
            spec=spec,
            optimizer=optimizer.state_dict(),
            global_step=steps,
            counters=[steps, episodes, updates, samples],
            curriculum=[level, survival_window],
            history=history,
        )
        checkpoint_start = time.perf_counter()
        atomic_save(result, path)
        if args.snapshot_every and updates % args.snapshot_every == 0:
            atomic_save(result, args.run_dir / f"step_{steps}.pt")
        checkpoint_s = time.perf_counter() - checkpoint_start
        rows = [g.outcomes[s] for g in games for s in g.learner_seats]
        round_counts = Counter(
            r for g in games for tr in g.trajectories.values() for r in tr.rounds
        )
        reached = sum(g.boss_round_reached for g in games)
        seconds = time.perf_counter() - start
        log = dict(
            **metrics,
            cache_rollout=args.cache_rollout,
            preallocate_gather=args.preallocate_gather,
            device_shuffle=args.device_shuffle,
            decisions_by_round=dict(sorted(round_counts.items())),
            r2_reward_coverage=mean(bool(r.alive or r.competitive_share) for r in rows),
            boss_reaching_games=reached,
            boss_reaching_games_per_s=reached / seconds,
            games_per_s=len(games) / seconds,
            nonforced_decisions_per_s=metrics["nonforced_decisions"] / seconds,
            optimizer_samples_per_update_s=metrics["optimizer_samples"] / (learned_at - sampled_at),
            update=updates,
            cycle_started_unix=cycle_wall,
            rollout_retries=attempt,
            total_learner_decisions=steps,
            total_optimizer_samples=samples,
            games=episodes,
            env_decisions=sum(g.decisions for g in games),
            stage=stage,
            next_level=level,
            rollout_s=sampled_at - start,
            update_s=learned_at - sampled_at,
            checkpoint_s=checkpoint_s,
            elapsed_s=seconds,
            learner_steps_per_s=metrics["learner_decisions"] / seconds,
            survival=mean(r.alive for r in rows),
            boss_arrival=mean(r.reached_boss for r in rows),
            unconditional_share=mean(r.competitive_share for r in rows),
            positive_share_rate=mean(r.competitive_share > 0 for r in rows),
            matches=[
                dict(
                    seed=g.seed,
                    opponent=pool_ids[idx] if current.num_seats > args.learner_seats else None,
                    victory=g.victory,
                    requested_start_round=start_round,
                    start_round=g.start_round,
                    terminal_round=g.terminal_round,
                    boss_round_reached=g.boss_round_reached,
                    seats=[asdict(row) for row in g.outcomes],
                )
                for g, idx in zip(games, sampled, strict=True)
            ],
        )
        if args.audit_tape:
            digest = hashlib.sha256()
            scores = hashlib.sha256()
            for game in games:
                for seat, trajectory in sorted(game.trajectories.items()):
                    digest.update(
                        np.asarray([game.seed, seat, len(trajectory.frames)], dtype="<i8").tobytes()
                    )
                    digest.update(np.stack(trajectory.frames).tobytes())
                    digest.update(np.asarray(trajectory.actions, dtype="<i8").tobytes())
                    scores.update(
                        np.asarray(
                            [trajectory.logp, trajectory.survival_values, trajectory.share_values],
                            dtype="<f4",
                        ).tobytes()
                    )
            log["tape_sha256"] = digest.hexdigest()
            log["scores_sha256"] = scores.hexdigest()
        if args.save_replays:
            replay_rules = rule_fingerprint(current)
            replay_path = args.run_dir / f"replays-{updates}.jsonl"
            temp = replay_path.with_suffix(".tmp")
            with temp.open("w", encoding="utf8") as stream:
                for game, match, opponent_id in zip(games, log["matches"], sampled, strict=True):
                    controls = (
                        list(range(current.num_seats))
                        if pool_models[opponent_id] is not None
                        else list(game.learner_seats)
                    )
                    record = dict(
                        **match,
                        rules=replay_rules,
                        encoding=encoding,
                        controlled_seats=controls,
                        decisions=len(game.replay),
                        actions=game.replay,
                        behavior_update=updates - 1,
                    )
                    print(json.dumps(record), file=stream)
            temp.replace(replay_path)
        with (args.run_dir / "metrics.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(log, allow_nan=False) + "\n")
        print(json.dumps({k: v for k, v in log.items() if k != "matches"}), flush=True)


if __name__ == "__main__":
    main()
