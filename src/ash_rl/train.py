"""CLI entry points for scaling Masked PPO training (4060 / 4x B20Z) and ablation benchmarks."""

from __future__ import annotations

import argparse
from pathlib import Path

from ash_core.config import (
    DEFAULT_GAME_VERSION,
    DifficultyMode,
    MatchFormat,
    ModeConfig,
    RewardConfig,
    TeammateVisibility,
    TickRateConfig,
)
from ash_core.loadouts import DIY_PRESETS, LOADOUT_PRESETS
from ash_rl.baselines import (
    HeuristicStrongholdPolicy,
    RandomMaskedPolicy,
    RichPolicy,
    evaluate_policy,
)
from ash_rl.models import MODEL_PRESETS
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
        teammate_visibility=TeammateVisibility(getattr(args, "teammate_visibility", "full")),
        loadout_preset=str(getattr(args, "loadout_preset", "default")),
        diy_preset=str(getattr(args, "diy_preset", "none")),
        auto_assist_on_ready=not bool(getattr(args, "no_auto_assist", False)),
        tick_rate=TickRateConfig(
            normal_fps=args.normal_fps,
            boss_fps=args.boss_fps,
            enable_boss_frame_drop_jitter=args.boss_jitter,
        ),
        reward=RewardConfig(
            round_clear_bonus=float(getattr(args, "round_clear_bonus", 0.16)),
            round_clear_convex=not bool(getattr(args, "linear_round_bonus", False)),
            perfect_round_bonus=float(getattr(args, "perfect_round_bonus", 0.0)),
            lp_loss_penalty=float(getattr(args, "lp_loss_penalty", 0.0)),
            elimination_penalty=float(getattr(args, "elimination_penalty", 0.0)),
            victory_base_bonus=float(getattr(args, "victory_bonus", 6.0)),
            defeat_boss_progress_weight=float(getattr(args, "defeat_boss_progress_weight", 1.5)),
            adversarial_boss_share_weight=float(getattr(args, "boss_share_weight", 4.0)),
        ),
    )


def main_train(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="ash-train",
        description="Train Pointer Entity Transformer Masked PPO (RTX 4060 -> 4x B20Z 4B).",
    )
    parser.add_argument("--game-version", default=DEFAULT_GAME_VERSION)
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
    parser.add_argument(
        "--teammate-visibility",
        default="full",
        choices=[v.value for v in TeammateVisibility],
        help="Ablation switch: 'full' (see teammates) vs 'blind' (zero teammate info).",
    )
    parser.add_argument(
        "--loadout-preset",
        default="default",
        choices=sorted(LOADOUT_PRESETS.keys()),
        help="Skill/module preset: 'default' or a versioned meta preset (weishu/PRTS meta skills).",
    )
    parser.add_argument(
        "--diy-preset",
        default="none",
        choices=sorted(DIY_PRESETS.keys()),
        help="Select a 12-operator DIY roster for CUSTOM_CHECK or 'none'.",
    )
    parser.add_argument(
        "--model-preset",
        default="tiny_1m",
        choices=[*sorted(MODEL_PRESETS.keys()), "custom"],
        help="Scaling preset: tiny_1m, base_15m, large_120m, xl_600m, moe_4b, dense_4b.",
    )
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--nhead", type=int, default=4)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--no-bf16", action="store_true")
    parser.add_argument("--grad-checkpoint", action="store_true")
    parser.add_argument(
        "--compile",
        action="store_true",
        help="Enable torch.compile(dynamic=True) for CUDA PPO updates (recommended on B20Z).",
    )
    parser.add_argument(
        "--overlap-rollout",
        action="store_true",
        help="Overlap background async Node rollouts & BF16 actor_stream with GPU PPO updates.",
    )
    parser.add_argument(
        "--curriculum",
        action="store_true",
        help="Auto-curriculum ladder: solo_rapid -> standard -> hazard -> extreme -> ultimate.",
    )
    parser.add_argument(
        "--multi-env",
        action="store_true",
        help="Train across 5-mode mixture (Phase 1 balanced -> Phase 2 50% ultimate).",
    )
    parser.add_argument("--curriculum-start", type=int, default=0, choices=[0, 1, 2, 3, 4])
    parser.add_argument("--multi-env-phase2-frac", type=float, default=0.40)
    parser.add_argument("--shaping-anneal-frac", type=float, default=0.25)
    parser.add_argument("--normal-fps", type=int, default=30)
    parser.add_argument("--boss-fps", type=int, default=20)
    parser.add_argument("--boss-jitter", action="store_true")
    parser.add_argument("--no-auto-assist", action="store_true")
    parser.add_argument("--linear-round-bonus", action="store_true")
    parser.add_argument("--total-timesteps", type=int, default=50_000)
    parser.add_argument("--num-envs", type=int, default=4)
    parser.add_argument("--num-steps", type=int, default=64)
    parser.add_argument("--update-epochs", type=int, default=3)
    parser.add_argument("--minibatch-size", type=int, default=64)
    parser.add_argument("--no-async-env", action="store_true")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--min-lr-ratio", type=float, default=0.20)
    parser.add_argument("--target-kl", type=float, default=0.02)
    parser.add_argument("--kl-anchor-coef", type=float, default=0.0)
    parser.add_argument("--critic-warmup-updates", type=int, default=0)
    parser.add_argument("--gamma", type=float, default=0.995)
    parser.add_argument("--ent-coef", type=float, default=0.015)
    parser.add_argument("--deadline-hours", type=float, default=0.0)
    parser.add_argument("--target-ultimate-win-rate", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--victory-bonus", type=float, default=6.0)
    parser.add_argument("--defeat-boss-progress-weight", type=float, default=1.5)
    parser.add_argument("--boss-share-weight", type=float, default=4.0)
    parser.add_argument("--lp-loss-penalty", type=float, default=0.0)
    parser.add_argument("--elimination-penalty", type=float, default=0.0)
    parser.add_argument("--perfect-round-bonus", type=float, default=0.0)
    parser.add_argument("--round-clear-bonus", type=float, default=0.16)
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--save-every-updates", type=int, default=25)
    parser.add_argument("--max-snapshots-on-disk", type=int, default=16)
    parser.add_argument("--tb-dir", type=Path, default=None)
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("runs/ppo_v3_1"))
    args = parser.parse_args(argv)

    from ash_rl.ppo import PPOConfig, train_masked_ppo

    summary = train_masked_ppo(
        ppo_cfg=PPOConfig(
            total_timesteps=args.total_timesteps,
            num_envs=args.num_envs,
            num_steps=args.num_steps,
            update_epochs=args.update_epochs,
            minibatch_size=args.minibatch_size,
            learning_rate=args.lr,
            min_lr_ratio=args.min_lr_ratio,
            target_kl=args.target_kl,
            kl_anchor_coef=args.kl_anchor_coef,
            critic_warmup_updates=args.critic_warmup_updates,
            gamma=args.gamma,
            ent_coef=args.ent_coef,
            deadline_hours=args.deadline_hours,
            target_ultimate_win_rate=args.target_ultimate_win_rate,
            model_preset=args.model_preset,
            d_model=args.d_model,
            nhead=args.nhead,
            num_layers=args.num_layers,
            use_bf16=not args.no_bf16,
            grad_checkpointing=args.grad_checkpoint,
            compile_model=args.compile,
            overlap_rollout=args.overlap_rollout,
            enable_curriculum=args.curriculum,
            enable_multi_env=args.multi_env,
            multi_env_phase2_frac=args.multi_env_phase2_frac,
            use_async_env=not args.no_async_env,
            curriculum_start_stage=args.curriculum_start,
            shaping_anneal_frac=args.shaping_anneal_frac,
            save_every_updates=args.save_every_updates,
            max_snapshots_on_disk=args.max_snapshots_on_disk,
            seed=args.seed,
            device=args.device,
            resume_from=args.resume,
            tb_log_dir=args.tb_dir,
            checkpoint_dir=args.checkpoint_dir,
        ),
        mode_cfg=_build_mode(args),
    )
    print(f"Training complete: {summary}")


def main_bench(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="ash-bench",
        description="Benchmark baselines or PPO checkpoints (cross-play & visibility ablations).",
    )
    parser.add_argument("--game-version", default=DEFAULT_GAME_VERSION)
    parser.add_argument(
        "--difficulty", default="ultimate", choices=[d.value for d in DifficultyMode]
    )
    parser.add_argument(
        "--match-format", default="alliance", choices=[m.value for m in MatchFormat]
    )
    parser.add_argument("--num-seats", type=int, default=4)
    parser.add_argument("--teammates", default="legacy")
    parser.add_argument(
        "--teammate-visibility",
        default="full",
        choices=["full", "blind", "both"],
    )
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

    vis_list = (
        [TeammateVisibility.FULL, TeammateVisibility.BLIND]
        if args.teammate_visibility == "both"
        else [TeammateVisibility(args.teammate_visibility)]
    )
    args.teammate_visibility = vis_list[0].value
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
    for vis in vis_list:
        for lineup_name, team_tuple in lineups:
            mode = base_mode.model_copy(
                update={"teammate_strategies": team_tuple, "teammate_visibility": vis}
            )
            if args.cross_play or len(vis_list) > 1:
                print(f"\n=== Lineup: {lineup_name} | Visibility: {vis.value} ===")
            for name, pol in policies:
                res = evaluate_policy(pol, name, seeds=seed_list, mode=mode)
                print(
                    f"{res.policy_name:18s} | eps={res.episodes} | "
                    f"win={res.win_rate * 100:5.1f}% | rounds={res.mean_rounds_passed:5.2f} | "
                    f"ret={res.mean_return:6.2f} | boss_dmg={res.mean_boss_damage:9.0f} | "
                    f"share={res.mean_boss_share * 100:4.1f}% | "
                    f"mvp={res.mvp_rate * 100:4.1f}% | sim_err={res.total_sim_errors}"
                )


if __name__ == "__main__":
    main_train()
