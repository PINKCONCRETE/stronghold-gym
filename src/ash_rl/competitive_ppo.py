"""Complete-match PPO for seat survival and unconditional personal boss damage share."""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from contextlib import ExitStack
from dataclasses import asdict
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
    Trajectory,
    pinned_competitive_mode,
    play_batch,
)
from ash_rl.personal_outcome import PersonalOutcome
from ash_rl.ppo import _compute_gae_1d_np
from ash_rl.run_manifest import file_hash
from ash_rl.tactical_model import StrongholdTacticalPolicy, load_tactical_policy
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
    act = torch.as_tensor(np.stack(actions), device=device)
    old = torch.tensor(old_lp, device=device)
    target = torch.as_tensor(np.concatenate(returns), device=device)
    adv = torch.as_tensor(np.concatenate(advantages), device=device)
    adv = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-8)
    consumed = 0
    totals = torch.zeros(3, device=device) if args.loss_metrics else None
    policy.train()
    for _ in range(args.epochs):
        epoch_kl = torch.zeros((), device=device)
        order = rng.permutation(len(raw))
        for start in range(0, len(order), args.minibatch):
            idx = order[start : start + args.minibatch]
            gpu_idx = torch.as_tensor(idx, device=device)
            obs = unpack_tactical_binary_batch(raw[idx], device)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=bf16):
                _, lp, ent, vs, vd, _, _ = policy(obs, actions=act[gpu_idx])
            delta = lp.float() - old[gpu_idx]
            ratio = delta.exp()
            pg = -torch.minimum(ratio * adv[gpu_idx], ratio.clamp(0.8, 1.2) * adv[gpu_idx]).mean()
            values = torch.stack((vs, vd), dim=-1).float()
            critic = 0.5 * (values - target[gpu_idx]).square().sum(1).mean()
            entropy = ent.float().mean()
            loss = pg + critic - args.entropy * entropy
            if totals is not None:
                totals += torch.stack((pg, critic, entropy)).detach() * len(idx)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 0.5, error_if_nonfinite=True)
            optimizer.step()
            epoch_kl += ((ratio - 1) - delta).detach().sum()
            consumed += len(idx)
        kl = float(epoch_kl / len(raw))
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
        learner_decisions=len(raw),
        nonforced_decisions=nonforced,
        optimizer_samples=consumed,
        approx_kl=kl,
    )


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
        "--ready-first",
        action="store_true",
        help="Infer as workers return within the current complete-match batch",
    )
    p.add_argument(
        "--loss-metrics", action="store_true", help="Log sample-weighted optimizer diagnostics"
    )
    p.add_argument("--learner-seats", type=int, choices=(1, 2, 4), default=1)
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
    p.add_argument("--curriculum-games", type=int, default=64)
    p.add_argument("--curriculum-survival", type=float, default=0.55)
    p.add_argument("--revisit-prob", type=float, default=0.10)
    p.add_argument("--init-policy", type=Path, help="Warm-start a tactical BC/PPO policy")
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--minibatch", type=int, default=64)
    p.add_argument("--lr", type=float, default=7.5e-5)
    p.add_argument("--gae-lambda", type=float, default=0.99)
    p.add_argument("--entropy", type=float, default=0.008)
    p.add_argument("--target-kl", type=float, default=0.03)
    p.add_argument("--survival-weight", type=float, default=2.0)
    p.add_argument("--share-weight", type=float, default=1.0)
    p.add_argument("--device", default="auto")
    p.add_argument("--bf16", action="store_true")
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
    args = p.parse_args(argv)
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
    if args.cuda_graphs and device.type != "cuda":
        p.error("CUDA graph inference requires a CUDA device")
    args.run_dir.mkdir(parents=True, exist_ok=True)
    path = args.run_dir / "latest.pt"
    if not args.resume and any(args.run_dir.iterdir()):
        p.error("Choose an empty run directory or resume latest.pt")
    mode, rules, encoding = pinned_competitive_mode()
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
            "reuse_workers",
            "ready_first",
            "cuda_graphs",
            "env_workers",
            "loss_metrics",
        }
    }
    pool = args.opponent or ["bot"]
    if args.ready_first:
        spec["ready_first"] = True
    if args.cuda_graphs:
        spec["cuda_graphs"] = True
    worker_count = min(args.env_workers or args.games_per_update, args.games_per_update)
    if worker_count < args.games_per_update:
        spec["env_workers"] = worker_count
    spec.update(
        rules=rules,
        encoding=encoding,
        objective=f"personal_v1_{args.reward}",
        backend="node_exact",
        gamma=1.0,
        parent_sha256=file_hash(args.init_policy) if args.init_policy else None,
        opponents=[file_hash(Path(o)) if o != "bot" else o for o in pool],
        freeze_every=args.snapshot_every if args.history_size else 0,
    )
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
    workers = CompetitiveWorkers(worker_count) if args.reuse_workers else None
    graph_inference = GraphInference(policy, args.bf16) if args.cuda_graphs else None
    if workers is not None:
        resources.callback(workers.close)
    while steps < args.decisions and (args.max_updates is None or updates < args.max_updates):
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
        current = curriculum_mode(mode, stage)
        for attempt in range(2):
            torch.manual_seed(rollout_seed)
            try:
                games = play_batch(
                    policy.eval(),
                    current,
                    seeds,
                    tuple(range(min(current.num_seats, args.learner_seats))),
                    [pool_models[i] if current.num_seats > 1 else None for i in sampled],
                    deterministic=False,
                    collect=True,
                    bf16=args.bf16,
                    workers=workers,
                    ready_first=args.ready_first,
                    sampler=graph_inference,
                    env_workers=worker_count,
                )
                break
            except (TacticalWorkerDisconnectedError, BrokenPipeError, ConnectionResetError):
                if attempt:
                    raise
        sampled_at = time.perf_counter()
        metrics = update_policy(policy, optimizer, games, args, rng, device, args.bf16, steps)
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
        seconds = time.perf_counter() - start
        log = dict(
            **metrics,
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
            matches=[
                dict(
                    seed=g.seed,
                    opponent=pool_ids[idx] if current.num_seats > args.learner_seats else None,
                    victory=g.victory,
                    seats=[asdict(row) for row in g.outcomes],
                )
                for g, idx in zip(games, sampled, strict=True)
            ],
        )
        with (args.run_dir / "metrics.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(log, allow_nan=False) + "\n")
        print(json.dumps({k: v for k, v in log.items() if k != "matches"}), flush=True)


if __name__ == "__main__":
    main()
