"""Record rich Stronghold Protocol episodes (with optional frame-by-frame combat & HTML export)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ash_core.actions import describe_rich_action
from ash_core.config import DifficultyMode, MatchFormat, ModeConfig, TickRateConfig
from ash_rl.baselines import HeuristicStrongholdPolicy, RandomMaskedPolicy, RichPolicy
from ash_rl.battle_viewer import write_battle_studio_html
from ash_sim.rich_env import StrongholdRichEnv


class _TorchCheckpointPolicy:
    """Thin inference wrapper loading a saved StrongholdEntityPolicy .pt checkpoint."""

    def __init__(self, checkpoint_path: Path, deterministic: bool = False) -> None:
        import torch

        from ash_rl.models import StrongholdEntityPolicy

        self._torch = torch
        self._deterministic = deterministic
        self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        payload = torch.load(checkpoint_path, map_location=self._device, weights_only=False)
        ppo_cfg = payload.get("ppo_cfg", {})
        self._model = StrongholdEntityPolicy(
            d_model=int(ppo_cfg.get("d_model", 128)),
            nhead=int(ppo_cfg.get("nhead", 4)),
            num_layers=int(ppo_cfg.get("num_layers", 2)),
        ).to(self._device)
        self._model.load_state_dict(payload["model_state_dict"])
        self._model.eval()

    def select_action(self, obs: dict[str, NDArray[Any]], rng: np.random.Generator) -> int:
        _ = rng
        from ash_rl.models import obs_numpy_to_torch

        batched = {k: np.expand_dims(v, axis=0) for k, v in obs.items()}
        t_obs = obs_numpy_to_torch(batched, self._device)
        with self._torch.no_grad():
            action, _, _, _ = self._model.get_action_and_value(
                t_obs, deterministic=self._deterministic
            )
        return int(action.item())


def record_episode_trace(
    policy: RichPolicy,
    policy_label: str,
    *,
    seed: int = 7,
    mode: ModeConfig | None = None,
    max_steps: int = 400,
    record_battle_frames: bool = False,
    frame_stride: int = 3,
) -> dict[str, Any]:
    """Run one complete real match and return a JSON-serializable visualization trace."""
    resolved_mode = mode or ModeConfig()
    env = StrongholdRichEnv(
        mode=resolved_mode,
        include_viz=True,
        record_battle_frames=record_battle_frames,
        frame_stride=frame_stride,
    )
    rng = np.random.default_rng(seed)
    frames: list[dict[str, Any]] = []
    battles: list[dict[str, Any]] = []
    cum_reward = 0.0

    try:
        if isinstance(policy, HeuristicStrongholdPolicy):
            policy.reset_episode()
        obs, info = env.reset(seed=seed)
        teammate_strategies = dict(info.get("teammate_strategies", {}))
        st = info["raw_state"]
        frames.append(
            {
                "step": 0,
                "action_id": None,
                "action_name": "match_start",
                "exec_ok": True,
                "reward": 0.0,
                "cum_reward": 0.0,
                "round": int(st["round_index"]),
                "phase": str(st["phase"]),
                "is_boss": bool(st["is_boss_round"]),
                "gold": int(st["gold"]),
                "shop_level": int(st["shop_level"]),
                "upgrade_cost": int(st["upgrade_cost"]),
                "hp": int(st["hp"]),
                "team_hp": int(st["team_hp_total"]),
                "deploy_cap": int(st["deploy_limit"]),
                "fps": int(info["boss_fps"] if st["is_boss_round"] else info["normal_fps"]),
                "viz": info.get("viz"),
            }
        )

        terminated = False
        step = 0
        while not terminated and step < max_steps:
            act = policy.select_action(obs, rng)
            obs, reward, terminated, _, info = env.step(act)
            cum_reward += reward
            step += 1
            if info.get("battles"):
                battles.extend(info["battles"])
            st = info["raw_state"]
            frames.append(
                {
                    "step": step,
                    "action_id": act,
                    "action_name": describe_rich_action(act),
                    "exec_ok": bool(info.get("exec_ok", True)),
                    "reward": round(float(reward), 4),
                    "cum_reward": round(float(cum_reward), 4),
                    "round": int(st["round_index"]),
                    "phase": str(st["phase"]),
                    "is_boss": bool(st["is_boss_round"]),
                    "gold": int(st["gold"]),
                    "shop_level": int(st["shop_level"]),
                    "upgrade_cost": int(st["upgrade_cost"]),
                    "hp": int(st["hp"]),
                    "team_hp": int(st["team_hp_total"]),
                    "deploy_cap": int(st["deploy_limit"]),
                    "fps": int(
                        resolved_mode.tick_rate.boss_fps
                        if st["is_boss_round"]
                        else resolved_mode.tick_rate.normal_fps
                    ),
                    "viz": info.get("viz"),
                }
            )

        summary: dict[str, Any] = {
            "policy": policy_label,
            "seed": seed,
            "game_version": resolved_mode.game_version,
            "difficulty": resolved_mode.difficulty.value,
            "match_format": resolved_mode.match_format.value,
            "normal_fps": resolved_mode.tick_rate.normal_fps,
            "boss_fps": resolved_mode.tick_rate.boss_fps,
            "teammate_strategies": teammate_strategies,
            "total_steps": step,
            "rounds_passed": int(info.get("rounds_passed", 0)),
            "victory": bool(info.get("victory")),
            "total_return": round(cum_reward, 4),
            "boss_damage": float(info.get("boss_damage", 0.0)),
            "damage_dealt": float(info.get("damage_dealt", 0.0)),
            "battles_recorded": len(battles),
        }
    finally:
        env.close()

    return {"summary": summary, "frames": frames, "battles": battles}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="ash-viz",
        description="Record a Stronghold Protocol episode trace JSON & offline Canvas HTML studio.",
    )
    parser.add_argument("--policy", choices=["random", "heuristic", "ppo"], default="heuristic")
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--deterministic", action="store_true")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--game-version", default="act3autochess@V3_1")
    parser.add_argument(
        "--difficulty", default="ultimate", choices=[d.value for d in DifficultyMode]
    )
    parser.add_argument(
        "--match-format", default="alliance", choices=[m.value for m in MatchFormat]
    )
    parser.add_argument(
        "--teammates",
        default="mixed",
        help="Comma-separated teammate strategies (legacy,ioleta,adaptive,ioleta-adaptive,mixed).",
    )
    parser.add_argument(
        "--frames",
        action="store_true",
        help="Record frame-by-frame combat snapshots & events for Canvas animation playback.",
    )
    parser.add_argument("--frame-stride", type=int, default=3)
    parser.add_argument("--output", type=Path, default=Path("runs/replay_trace.json"))
    parser.add_argument(
        "--html",
        type=Path,
        default=None,
        help="Optional output path for standalone interactive HTML5 Canvas battle player.",
    )
    args = parser.parse_args(argv)

    teammates = tuple(s.strip() for s in args.teammates.split(",") if s.strip()) or ("legacy",)
    mode = ModeConfig(
        game_version=args.game_version,
        difficulty=DifficultyMode(args.difficulty),
        match_format=MatchFormat(args.match_format),
        teammate_strategies=teammates,
        tick_rate=TickRateConfig(normal_fps=30, boss_fps=20),
    )

    policy: RichPolicy
    label = args.policy
    if args.policy == "random":
        policy = RandomMaskedPolicy()
    elif args.policy == "heuristic":
        policy = HeuristicStrongholdPolicy()
    else:
        if args.checkpoint is None or not args.checkpoint.exists():
            msg = "--checkpoint pointing to an existing .pt file is required for --policy ppo"
            raise FileNotFoundError(msg)
        policy = _TorchCheckpointPolicy(args.checkpoint, deterministic=args.deterministic)
        label = f"ppo ({args.checkpoint.name})"

    trace = record_episode_trace(
        policy,
        label,
        seed=args.seed,
        mode=mode,
        record_battle_frames=args.frames,
        frame_stride=args.frame_stride,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(trace, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved replay trace ({trace['summary']}) -> {args.output}")
    if args.html is not None:
        write_battle_studio_html(trace, args.html)
        print(f"Exported standalone HTML5 Canvas battle studio -> {args.html}")


if __name__ == "__main__":
    main()
