"""Parallel Filtered Behavioral Cloning (BC) expert trajectory collector over upstream bot.js.

Drives N headless Node.js ``rl_bridge.mjs`` workers with ``cmd="collect_bc_episode"`` to harvest
100% legal 107-action ``(obs_bin, action, G_coop, G_comp)`` transitions from strong built-in
strategies (``legacy``, ``ioleta``, ``adaptive``, ``ioleta-adaptive`` with optional layout
rehearsal) and writes zero-copy memory-mappable binary shards for GPU BC + Critic pretraining.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import queue
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ash_core.config import (
    DEFAULT_GAME_VERSION,
    DifficultyMode,
    MatchFormat,
    ModeConfig,
    RewardConfig,
    TeammateVisibility,
    TickRateConfig,
)
from ash_core.loadouts import LOADOUT_PRESETS
from ash_sim.backend import NodeIpcBackend
from ash_sim.rich_env import OBS_BIN_BYTES


@dataclass(frozen=True)
class BCCollectConfig:
    """Configuration for parallel filtered BC expert trajectory collection."""

    out_dir: Path
    target_samples: int = 250_000
    num_workers: int = 16
    visibility: TeammateVisibility = TeammateVisibility.FULL
    loadout_preset: str = "meta_v3_1_1"
    teammates: tuple[str, ...] = ("mixed",)
    bot_rehearsal: int = 2
    min_rounds_alliance: int = 11
    min_rounds_solo: int = 8
    keep_victory_only: bool = False
    multi_mode: bool = True
    gamma: float = 0.995
    seed_start: int = 10_000
    game_version: str = DEFAULT_GAME_VERSION


@dataclass(frozen=True)
class BCCollectSummary:
    """Summary returned after collecting a filtered BC binary shard."""

    out_dir: Path
    total_samples: int
    episodes_run: int
    episodes_won: int
    seats_kept: int
    mean_kept_rounds: float
    sim_errors: int
    elapsed_s: float


def _mode_for_episode(cfg: BCCollectConfig, ep_idx: int) -> tuple[ModeConfig, int]:
    """Select mode and minimum round filter (70% ult / 15% ext / 10% solo_ult / 5% rapid)."""
    reward = RewardConfig(
        round_clear_bonus=0.16,
        round_clear_convex=True,
        perfect_round_bonus=0.0,
        lp_loss_penalty=0.0,
        elimination_penalty=0.0,
        victory_base_bonus=6.0,
        defeat_boss_progress_weight=1.5,
        adversarial_boss_share_weight=4.0,
        shaping_scale=0.0,
    )
    tick_rate = TickRateConfig(normal_fps=30, boss_fps=20, enable_boss_frame_drop_jitter=False)

    if not cfg.multi_mode:
        return (
            ModeConfig(
                game_version=cfg.game_version,
                difficulty=DifficultyMode.ULTIMATE,
                match_format=MatchFormat.ALLIANCE,
                num_seats=4,
                teammate_strategies=cfg.teammates,
                teammate_visibility=cfg.visibility,
                loadout_preset=cfg.loadout_preset,
                tick_rate=tick_rate,
                reward=reward,
            ),
            cfg.min_rounds_alliance,
        )

    slot = ep_idx % 20
    if slot < 14:  # 70% Alliance Ultimate
        return (
            ModeConfig(
                game_version=cfg.game_version,
                difficulty=DifficultyMode.ULTIMATE,
                match_format=MatchFormat.ALLIANCE,
                num_seats=4,
                teammate_strategies=cfg.teammates,
                teammate_visibility=cfg.visibility,
                loadout_preset=cfg.loadout_preset,
                tick_rate=tick_rate,
                reward=reward,
            ),
            cfg.min_rounds_alliance,
        )
    if slot < 17:  # 15% Alliance Extreme
        return (
            ModeConfig(
                game_version=cfg.game_version,
                difficulty=DifficultyMode.EXTREME,
                match_format=MatchFormat.ALLIANCE,
                num_seats=4,
                teammate_strategies=cfg.teammates,
                teammate_visibility=cfg.visibility,
                loadout_preset=cfg.loadout_preset,
                tick_rate=tick_rate,
                reward=reward,
            ),
            cfg.min_rounds_alliance,
        )
    if slot < 19:  # 10% Solo Ultimate
        return (
            ModeConfig(
                game_version=cfg.game_version,
                difficulty=DifficultyMode.ULTIMATE,
                match_format=MatchFormat.SOLO_STANDARD,
                mode_id=None if cfg.game_version == "act2autochess" else "mode_single_20",
                num_seats=1,
                teammate_strategies=cfg.teammates,
                teammate_visibility=cfg.visibility,
                loadout_preset=cfg.loadout_preset,
                tick_rate=tick_rate,
                reward=reward,
            ),
            max(cfg.min_rounds_solo, 10),
        )
    # 5% Solo Rapid retention anchor
    return (
        ModeConfig(
            game_version=cfg.game_version,
            difficulty=DifficultyMode.FAST,
            match_format=MatchFormat.SOLO_RAPID,
            mode_id="mode_single_funny",
            num_seats=1,
            teammate_strategies=cfg.teammates,
            teammate_visibility=cfg.visibility,
            loadout_preset=cfg.loadout_preset,
            tick_rate=tick_rate,
            reward=reward,
        ),
        cfg.min_rounds_solo,
    )


def collect_bc_dataset(cfg: BCCollectConfig) -> BCCollectSummary:
    """Collect filtered expert transitions into memory-mappable binary files in ``cfg.out_dir``."""
    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    obs_path = cfg.out_dir / "obs_bin.u8"
    act_path = cfg.out_dir / "actions.i64"
    rc_path = cfg.out_dir / "ret_coop.f32"
    rk_path = cfg.out_dir / "ret_comp.f32"
    meta_path = cfg.out_dir / "meta.json"

    stop_ev = threading.Event()
    ep_lock = threading.Lock()
    next_ep_idx = [0]
    out_q: queue.Queue[dict[str, Any] | BaseException] = queue.Queue(
        maxsize=max(4, cfg.num_workers * 2)
    )

    def _next_job() -> int:
        with ep_lock:
            val = next_ep_idx[0]
            next_ep_idx[0] = val + 1
            return val

    def _worker_fn() -> None:
        backend = NodeIpcBackend(game_version=cfg.game_version)
        try:
            while not stop_ev.is_set():
                ep_idx = _next_job()
                mode, min_rounds = _mode_for_episode(cfg, ep_idx)
                seed = cfg.seed_start + ep_idx
                resp = backend.rpc_raw(
                    {
                        "cmd": "collect_bc_episode",
                        "seed": seed,
                        "mode": mode.model_dump(),
                        "loadout": mode.resolved_loadout(),
                        "bot_rehearsal": cfg.bot_rehearsal,
                        "min_rounds_keep": min_rounds,
                        "keep_victory_only": cfg.keep_victory_only,
                        "gamma": cfg.gamma,
                    }
                )
                if stop_ev.is_set():
                    break
                out_q.put(resp)
        except BaseException as exc:
            out_q.put(exc)
        finally:
            backend.close()

    started = time.perf_counter()
    workers = [
        threading.Thread(target=_worker_fn, name=f"ash-bc-w{i}", daemon=True)
        for i in range(max(1, cfg.num_workers))
    ]
    for w in workers:
        w.start()

    total_samples = 0
    episodes_run = 0
    episodes_won = 0
    seats_kept = 0
    kept_rounds_sum = 0.0
    sim_errors = 0
    last_log = started

    try:
        with (
            obs_path.open("wb") as f_obs,
            act_path.open("wb") as f_act,
            rc_path.open("wb") as f_rc,
            rk_path.open("wb") as f_rk,
        ):
            while total_samples < cfg.target_samples:
                item = out_q.get()
                if isinstance(item, BaseException):
                    raise item
                episodes_run += 1
                if item.get("victory"):
                    episodes_won += 1
                sim_errors += int(item.get("sim_errors", 0))
                n = int(item.get("total_steps", 0))
                if n > 0:
                    raw_bin: bytes = item["obs_bin"]
                    if len(raw_bin) != n * OBS_BIN_BYTES:
                        msg = f"Corrupt BC binary frame: {len(raw_bin)} != {n * OBS_BIN_BYTES}"
                        raise RuntimeError(msg)
                    f_obs.write(raw_bin)
                    f_act.write(np.asarray(item["actions"], dtype="<i8").tobytes())
                    f_rc.write(np.asarray(item["ret_coop"], dtype="<f4").tobytes())
                    f_rk.write(np.asarray(item["ret_comp"], dtype="<f4").tobytes())
                    total_samples += n
                    for s_meta in item.get("seats", []):
                        seats_kept += 1
                        kept_rounds_sum += float(s_meta.get("rounds", 0))

                now = time.perf_counter()
                if now - last_log >= 5.0 or total_samples >= cfg.target_samples:
                    rate = total_samples / max(1e-6, now - started)
                    win_pct = 100.0 * episodes_won / max(1, episodes_run)
                    mean_r = kept_rounds_sum / max(1, seats_kept)
                    print(
                        f"[bc-collect vis={cfg.visibility.value}] samples={total_samples:,}/"
                        f"{cfg.target_samples:,} ({rate:.0f}/s) | eps={episodes_run} "
                        f"win={win_pct:.1f}% | kept_seats={seats_kept} mean_r={mean_r:.2f} "
                        f"| sim_err={sim_errors}",
                        flush=True,
                    )
                    last_log = now
    finally:
        stop_ev.set()
        # Drain queue so blocked workers can exit cleanly
        for w in workers:
            while w.is_alive():
                with contextlib.suppress(queue.Empty):
                    out_q.get(timeout=0.1)
                w.join(timeout=0.1)

    elapsed = max(1e-6, time.perf_counter() - started)
    mean_kept_rounds = kept_rounds_sum / max(1, seats_kept)
    meta = {
        "num_samples": total_samples,
        "obs_bin_bytes": OBS_BIN_BYTES,
        "visibility": cfg.visibility.value,
        "game_version": cfg.game_version,
        "loadout_preset": cfg.loadout_preset,
        "teammates": list(cfg.teammates),
        "bot_rehearsal": cfg.bot_rehearsal,
        "min_rounds_alliance": cfg.min_rounds_alliance,
        "min_rounds_solo": cfg.min_rounds_solo,
        "keep_victory_only": cfg.keep_victory_only,
        "multi_mode": cfg.multi_mode,
        "gamma": cfg.gamma,
        "seed_start": cfg.seed_start,
        "episodes_run": episodes_run,
        "episodes_won": episodes_won,
        "seats_kept": seats_kept,
        "mean_kept_rounds": mean_kept_rounds,
        "sim_errors": sim_errors,
        "elapsed_s": elapsed,
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return BCCollectSummary(
        out_dir=cfg.out_dir,
        total_samples=total_samples,
        episodes_run=episodes_run,
        episodes_won=episodes_won,
        seats_kept=seats_kept,
        mean_kept_rounds=mean_kept_rounds,
        sim_errors=sim_errors,
        elapsed_s=elapsed,
    )


def main_bc_collect(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="ash-bc-collect",
        description="Harvest filtered 107-action expert BC trajectories from upstream bot.js.",
    )
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--target-samples", type=int, default=250_000)
    parser.add_argument("--workers", type=int, default=28)
    parser.add_argument(
        "--visibility",
        default="full",
        choices=[v.value for v in TeammateVisibility],
    )
    parser.add_argument(
        "--loadout-preset",
        default="meta_v3_1_1",
        choices=sorted(LOADOUT_PRESETS.keys()),
    )
    parser.add_argument("--teammates", default="mixed")
    parser.add_argument("--bot-rehearsal", type=int, default=2)
    parser.add_argument("--min-rounds-alliance", type=int, default=11)
    parser.add_argument("--min-rounds-solo", type=int, default=8)
    parser.add_argument("--keep-victory-only", action="store_true")
    parser.add_argument("--pure-ultimate", action="store_true")
    parser.add_argument("--gamma", type=float, default=0.995)
    parser.add_argument("--seed-start", type=int, default=10_000)
    parser.add_argument("--game-version", default=DEFAULT_GAME_VERSION)
    args = parser.parse_args(argv)

    teammates = tuple(s.strip() for s in args.teammates.split(",") if s.strip()) or ("mixed",)
    summary = collect_bc_dataset(
        BCCollectConfig(
            out_dir=args.out_dir,
            target_samples=args.target_samples,
            num_workers=args.workers,
            visibility=TeammateVisibility(args.visibility),
            loadout_preset=args.loadout_preset,
            teammates=teammates,
            bot_rehearsal=args.bot_rehearsal,
            min_rounds_alliance=args.min_rounds_alliance,
            min_rounds_solo=args.min_rounds_solo,
            keep_victory_only=args.keep_victory_only,
            multi_mode=not args.pure_ultimate,
            gamma=args.gamma,
            seed_start=args.seed_start,
            game_version=args.game_version,
        )
    )
    print(f"BC collection complete: {summary}")


if __name__ == "__main__":
    main_bc_collect()
