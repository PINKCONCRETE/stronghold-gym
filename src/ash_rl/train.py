"""CLI entry points for Masked PPO training (single-GPU / DDP) and cross-play benchmarking."""

from __future__ import annotations

import argparse
from pathlib import Path

from ash_core.config import (
    DifficultyMode,
    MatchFormat,
    ModeConfig,
    RewardConfig,
    TickRateConfig,
)
from ash_rl.baselines import (
    HeuristicStrongholdPolicy,
    RandomMaskedPolicy,
    RichPolicy,
    evaluate_policy,
)
from ash_rl.visualizer import _TorchCheckpointPolicy

_CROSS_PLAY_LINEUPS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("3x legacy", ("legacy",)),
    ("3x ioleta", ("ioleta",)),
    ("3x adaptive", ("adaptive",)),
    ("mixed pool", ("mixed",)),
)


def _parse_teammates(raw: str) -> tuple[str, ...]:
    items = tuple(s.strip() for s in raw.split(",") if s.strip())
    return items or ("legacy",)


def _build_mode(args: argparse.Namespace) -> ModeConfig:
    return ModeConfig(
        game_version=args.game_version,
        difficulty=DifficultyMode(args.difficulty),
        match_format=MatchFormat(args.match_format),
        num_seats=args.num_seats,
        teammate_strategies=_parse_teammates(getattr(args, "teammates", "legacy")),
        tick_rate=TickRateConfig(
            normal_fps=args.normal_fps,
            boss_fps=args.boss_fps,
            enable_boss_frame_drop_jitter=args.boss_jitter,
        ),
        reward=RewardConfig(
            victory_base_bonus=float(getattr(args, "victory_bonus", 2.0)),
            adversarial_boss_share_weight=float(getattr(args, "boss_share_weight", 4.0)),
        ),
    )


def main_train(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="ash-train",
        description="Train Entity Transformer Masked PPO on Stronghold Protocol: Regulation.",
    )
    parser.add_argument("--game-version", default="act3autochess@V3_1")
    parser.add_argument(
        "--difficulty", default="ultimate", choices=[d.value for d in DifficultyMode]
    )
    parser.add_argument(
        "--match-format", default="alliance", choices=[m.value for m in MatchFormat]
    )
    parser.add_argument("--num-seats", type=int, default=4)
    parser.add_argument(
        "--teammates",
        default="mixed",
        help="Teammate strategy pool (legacy, ioleta, adaptive, ioleta-adaptive, mixed).",
    )
    parser.add_argument("--normal-fps", type=int, default=30)
    parser.add_argument("--boss-fps", type=int, default=20)
    parser.add_argument("--boss-jitter", action="store_true")
    parser.add_argument("--total-timesteps", type=int, default=50_000)
    parser.add_argument("--num-envs", type=int, default=4)
    parser.add_argument("--num-steps", type=int, default=64)
    parser.add_argument("--minibatch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--victory-bonus", type=float, default=2.0)
    parser.add_argument("--boss-share-weight", type=float, default=4.0)
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("runs/ppo_v3_1"))
    args = parser.parse_args(argv)

    from ash_rl.ppo import PPOConfig, train_masked_ppo

    summary = train_masked_ppo(
        ppo_cfg=PPOConfig(
            total_timesteps=args.total_timesteps,
            num_envs=args.num_envs,
            num_steps=args.num_steps,
            minibatch_size=args.minibatch_size,
            learning_rate=args.lr,
            d_model=args.d_model,
            seed=args.seed,
            device=args.device,
            resume_from=args.resume,
            checkpoint_dir=args.checkpoint_dir,
        ),
        mode_cfg=_build_mode(args),
    )
    print(f"Training complete: {summary}")


def main_bench(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="ash-bench",
        description="Benchmark baselines or PPO checkpoints (with optional diverse cross-play).",
    )
    parser.add_argument("--game-version", default="act3autochess@V3_1")
    parser.add_argument(
        "--difficulty", default="ultimate", choices=[d.value for d in DifficultyMode]
    )
    parser.add_argument(
        "--match-format", default="alliance", choices=[m.value for m in MatchFormat]
    )
    parser.add_argument("--num-seats", type=int, default=4)
    parser.add_argument("--teammates", default="legacy")
    parser.add_argument(
        "--cross-play",
        action="store_true",
        help="Evaluate across 4 distinct teammate archetypes to detect co-op overfitting.",
    )
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--deterministic", action="store_true")
    parser.add_argument("--normal-fps", type=int, default=30)
    parser.add_argument("--boss-fps", type=int, default=20)
    parser.add_argument("--boss-jitter", action="store_true")
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--seed-start", type=int, default=1)
    args = parser.parse_args(argv)

    base_mode = _build_mode(args)
    seed_list = list(range(args.seed_start, args.seed_start + args.seeds))

    policies: list[tuple[str, RichPolicy]] = [
        ("random_masked", RandomMaskedPolicy()),
        ("heuristic_v1", HeuristicStrongholdPolicy()),
    ]
    if args.checkpoint is not None:
        if not args.checkpoint.exists():
            msg = f"Checkpoint not found: {args.checkpoint}"
            raise FileNotFoundError(msg)
        policies.append(
            (
                f"ppo:{args.checkpoint.name}",
                _TorchCheckpointPolicy(args.checkpoint, deterministic=args.deterministic),
            )
        )

    lineups = (
        _CROSS_PLAY_LINEUPS
        if args.cross_play
        else ((",".join(base_mode.teammate_strategies), base_mode.teammate_strategies),)
    )
    for lineup_name, team_tuple in lineups:
        mode = base_mode.model_copy(update={"teammate_strategies": team_tuple})
        if args.cross_play:
            print(f"\n=== Cross-Play Teammate Lineup: {lineup_name} ===")
        for name, pol in policies:
            res = evaluate_policy(pol, name, seeds=seed_list, mode=mode)
            print(
                f"{res.policy_name:18s} | eps={res.episodes} | win={res.win_rate * 100:5.1f}% | "
                f"rounds={res.mean_rounds_passed:5.2f} | ret={res.mean_return:6.2f} | "
                f"boss_dmg={res.mean_boss_damage:9.0f} | share={res.mean_boss_share * 100:4.1f}% | "
                f"mvp={res.mvp_rate * 100:4.1f}% | sim_err={res.total_sim_errors}"
            )


if __name__ == "__main__":
    main_train()
