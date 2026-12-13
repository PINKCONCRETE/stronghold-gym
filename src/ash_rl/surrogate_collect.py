"""Parallel Battle Surrogate dataset collector (clean + paired counterfactual perturbations).

Drives N headless Node.js ``rl_bridge.mjs`` workers with ``cmd="collect_surrogate_episode"``
across all V3_1 modes/stages/bosses and writes zero-copy memory-mappable binary shards:
  - ``obs_bin.u8``  : ``(N, 9790)`` uint8 pre-battle tactical snapshots
  - ``targets.f32`` : ``(N, 8)`` float32 real Battle.js ground-truth outcomes
  - ``meta.i32``    : ``(N, 4)`` int32 ``[perturb_kind, round, is_boss, pair_id]``
  - ``meta.json``   : dataset summary & paired perturbation diagnostics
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
    TeammateVisibility,
    TickRateConfig,
)
from ash_core.loadouts import DIY_PRESETS, LOADOUT_PRESETS
from ash_core.shard_metadata import CONTENT_IDS, SURROGATE_ENCODING
from ash_core.surrogate_schema import (
    PERTURB_NAMES,
    SURROGATE_BIN_BYTES,
    SURROGATE_META_DIM,
    SURROGATE_TARGET_DIM,
)
from ash_sim.backend import NodeIpcBackend


@dataclass(frozen=True)
class SurrogateCollectConfig:
    """Configuration for parallel Battle Surrogate dataset collection."""

    out_dir: Path
    target_samples: int = 300_000
    num_workers: int = 16
    loadout_preset: str = "meta_v3_1_1"
    diy_preset: str = "none"
    teammates: tuple[str, ...] = ("mixed",)
    bot_rehearsal: int = 1
    perturb_per_round: int = 1
    max_samples_per_episode: int = 256
    multi_mode: bool = True
    seed_start: int = 50_000
    game_version: str = DEFAULT_GAME_VERSION


@dataclass(frozen=True)
class SurrogateCollectSummary:
    """Summary returned after harvesting a Battle Surrogate binary shard."""

    out_dir: Path
    total_samples: int
    clean_samples: int
    perturbed_samples: int
    boss_samples: int
    episodes_run: int
    mean_clean_lp_loss: float
    mean_pert_lp_loss: float
    clean_perfect_rate: float
    pert_perfect_rate: float
    sim_errors: int
    elapsed_s: float


def _mode_for_episode(cfg: SurrogateCollectConfig, ep_idx: int) -> ModeConfig:
    """Distribute collection across Ultimate/Extreme/Hazard/Solo to cover all maps & scales."""
    tick_rate = TickRateConfig(normal_fps=30, boss_fps=20, enable_boss_frame_drop_jitter=False)
    common: dict[str, Any] = {
        "game_version": cfg.game_version,
        "teammate_strategies": cfg.teammates,
        "teammate_visibility": TeammateVisibility.FULL,
        "loadout_preset": cfg.loadout_preset,
        "diy_preset": cfg.diy_preset,
        "tick_rate": tick_rate,
    }
    if not cfg.multi_mode:
        return ModeConfig(
            difficulty=DifficultyMode.ULTIMATE,
            match_format=MatchFormat.ALLIANCE,
            num_seats=4,
            **common,
        )

    slot = ep_idx % 20
    if slot < 10:  # 50% Alliance Ultimate
        return ModeConfig(
            difficulty=DifficultyMode.ULTIMATE,
            match_format=MatchFormat.ALLIANCE,
            num_seats=4,
            **common,
        )
    if slot < 13:  # 15% Alliance Extreme
        return ModeConfig(
            difficulty=DifficultyMode.EXTREME,
            match_format=MatchFormat.ALLIANCE,
            num_seats=4,
            **common,
        )
    if slot < 16:  # 15% Alliance Hazard
        return ModeConfig(
            difficulty=DifficultyMode.HAZARD,
            match_format=MatchFormat.ALLIANCE,
            num_seats=4,
            **common,
        )
    if slot < 18:  # 10% Solo Ultimate
        return ModeConfig(
            difficulty=DifficultyMode.ULTIMATE,
            match_format=MatchFormat.SOLO_STANDARD,
            num_seats=1,
            **common,
        )
    return ModeConfig(  # 10% Solo Rapid
        difficulty=DifficultyMode.FAST,
        match_format=MatchFormat.SOLO_RAPID,
        mode_id="mode_single_funny",
        num_seats=1,
        **common,
    )


def collect_surrogate_dataset(cfg: SurrogateCollectConfig) -> SurrogateCollectSummary:
    """Harvest clean + counterfactual perturbed Battle.js samples into binary shards."""
    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    obs_path = cfg.out_dir / "obs_bin.u8"
    tgt_path = cfg.out_dir / "targets.f32"
    meta_bin_path = cfg.out_dir / "meta.i32"
    meta_json_path = cfg.out_dir / "meta.json"

    started = time.perf_counter()
    stop_event = threading.Event()
    ep_counter_lock = threading.Lock()
    next_ep_idx = [0]
    results_q: queue.Queue[dict[str, Any] | Exception] = queue.Queue(
        maxsize=max(8, cfg.num_workers * 2)
    )

    def _claim_episode() -> int:
        with ep_counter_lock:
            idx = next_ep_idx[0]
            next_ep_idx[0] += 1
            return idx

    def _worker() -> None:
        backend = NodeIpcBackend(game_version=cfg.game_version)
        try:
            while not stop_event.is_set():
                ep_idx = _claim_episode()
                mode = _mode_for_episode(cfg, ep_idx)
                seed = cfg.seed_start + ep_idx
                resp = backend.rpc_raw(
                    {
                        "cmd": "collect_surrogate_episode",
                        "seed": seed,
                        "mode": mode.model_dump(),
                        "loadout": mode.resolved_loadout(),
                        "diy": mode.resolved_diy(),
                        "bot_rehearsal": cfg.bot_rehearsal,
                        "perturb_per_round": cfg.perturb_per_round,
                        "max_samples_per_episode": cfg.max_samples_per_episode,
                    }
                )
                results_q.put(resp)
        except Exception as exc:  # pragma: no cover - defensive worker barrier
            results_q.put(exc)
        finally:
            backend.close()

    threads = [
        threading.Thread(target=_worker, name=f"sur-collect-{i}", daemon=True)
        for i in range(max(1, cfg.num_workers))
    ]
    for th in threads:
        th.start()

    total_samples = 0
    clean_samples = 0
    perturbed_samples = 0
    boss_samples = 0
    episodes_run = 0
    sim_errors = 0
    clean_lp_sum = 0.0
    pert_lp_sum = 0.0
    clean_perf_sum = 0.0
    pert_perf_sum = 0.0
    perturb_counts: dict[str, int] = {name: 0 for name in PERTURB_NAMES.values()}
    last_log_t = started

    try:
        with (
            obs_path.open("wb") as f_obs,
            tgt_path.open("wb") as f_tgt,
            meta_bin_path.open("wb") as f_meta,
        ):
            while total_samples < cfg.target_samples:
                item = results_q.get()
                if isinstance(item, Exception):
                    stop_event.set()
                    raise item

                episodes_run += 1
                sim_errors += int(item.get("sim_errors", 0))
                n = int(item.get("total_samples", 0))
                if n > 0:
                    raw_bin = item["obs_bin"]
                    if len(raw_bin) != n * SURROGATE_BIN_BYTES:
                        msg = (
                            f"Surrogate binary length mismatch: {len(raw_bin)} != "
                            f"{n * SURROGATE_BIN_BYTES}"
                        )
                        raise RuntimeError(msg)
                    tgt_arr = np.asarray(item["targets"], dtype=np.float32).reshape(
                        n, SURROGATE_TARGET_DIM
                    )
                    meta_arr = np.asarray(item["meta"], dtype=np.int32).reshape(
                        n, SURROGATE_META_DIM
                    )
                    # Guarantee globally unique pair_id across episodes
                    meta_arr[:, 3] = np.int32(
                        (int(item.get("seed", episodes_run)) & 0xFFFF) * 1024
                        + (meta_arr[:, 3] & 0x3FF)
                    )

                    f_obs.write(raw_bin)
                    f_tgt.write(tgt_arr.tobytes())
                    f_meta.write(meta_arr.tobytes())

                    total_samples += n
                    pkind = meta_arr[:, 0]
                    is_clean = pkind == 0
                    is_pert = pkind > 0
                    is_boss = meta_arr[:, 2] == 1
                    c_cnt = int(is_clean.sum())
                    p_cnt = int(is_pert.sum())
                    clean_samples += c_cnt
                    perturbed_samples += p_cnt
                    boss_samples += int(is_boss.sum())
                    if c_cnt > 0:
                        clean_lp_sum += float(tgt_arr[is_clean, 0].sum())
                        clean_perf_sum += float(tgt_arr[is_clean, 2].sum())
                    if p_cnt > 0:
                        pert_lp_sum += float(tgt_arr[is_pert, 0].sum())
                        pert_perf_sum += float(tgt_arr[is_pert, 2].sum())
                    for k_id, k_name in PERTURB_NAMES.items():
                        perturb_counts[k_name] += int((pkind == k_id).sum())

                now = time.perf_counter()
                if now - last_log_t >= 10.0 or total_samples >= cfg.target_samples:
                    last_log_t = now
                    el = max(1e-6, now - started)
                    c_lp = clean_lp_sum / max(1, clean_samples)
                    p_lp = pert_lp_sum / max(1, perturbed_samples)
                    c_pf = 100.0 * clean_perf_sum / max(1, clean_samples)
                    p_pf = 100.0 * pert_perf_sum / max(1, perturbed_samples)
                    print(
                        f"[surrogate-collect] samples={total_samples}/{cfg.target_samples} "
                        f"({total_samples / el:.0f}/s) eps={episodes_run} "
                        f"clean={clean_samples}(lp={c_lp:.2f},perf={c_pf:.1f}%) "
                        f"pert={perturbed_samples}(lp={p_lp:.2f},perf={p_pf:.1f}%) "
                        f"boss={boss_samples} sim_err={sim_errors}",
                        flush=True,
                    )
    finally:
        stop_event.set()
        for _ in range(cfg.num_workers * 4):
            with contextlib.suppress(queue.Empty):
                results_q.get_nowait()
        for th in threads:
            th.join(timeout=30.0)

    elapsed = max(1e-6, time.perf_counter() - started)
    mean_clean_lp = clean_lp_sum / max(1, clean_samples)
    mean_pert_lp = pert_lp_sum / max(1, perturbed_samples)
    clean_perf_rate = clean_perf_sum / max(1, clean_samples)
    pert_perf_rate = pert_perf_sum / max(1, perturbed_samples)

    meta_info = {
        "content_ids": [[cfg.game_version, CONTENT_IDS[cfg.game_version]]],
        "schema_version": SURROGATE_ENCODING,
        "game_version": cfg.game_version,
        "loadout_preset": cfg.loadout_preset,
        "diy_preset": cfg.diy_preset,
        "bot_rehearsal": cfg.bot_rehearsal,
        "perturb_per_round": cfg.perturb_per_round,
        "surrogate_bin_bytes": SURROGATE_BIN_BYTES,
        "target_dim": SURROGATE_TARGET_DIM,
        "meta_dim": SURROGATE_META_DIM,
        "total_samples": total_samples,
        "clean_samples": clean_samples,
        "perturbed_samples": perturbed_samples,
        "boss_samples": boss_samples,
        "perturb_counts": perturb_counts,
        "episodes_run": episodes_run,
        "mean_clean_lp_loss": mean_clean_lp,
        "mean_pert_lp_loss": mean_pert_lp,
        "clean_perfect_rate": clean_perf_rate,
        "pert_perfect_rate": pert_perf_rate,
        "sim_errors": sim_errors,
        "elapsed_s": elapsed,
    }
    meta_json_path.write_text(json.dumps(meta_info, indent=2), encoding="utf-8")

    return SurrogateCollectSummary(
        out_dir=cfg.out_dir,
        total_samples=total_samples,
        clean_samples=clean_samples,
        perturbed_samples=perturbed_samples,
        boss_samples=boss_samples,
        episodes_run=episodes_run,
        mean_clean_lp_loss=mean_clean_lp,
        mean_pert_lp_loss=mean_pert_lp,
        clean_perfect_rate=clean_perf_rate,
        pert_perfect_rate=pert_perf_rate,
        sim_errors=sim_errors,
        elapsed_s=elapsed,
    )


def main_surrogate_collect(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="ash-surrogate-collect",
        description="Harvest clean + tactically perturbed Battle.js samples for Battle Surrogate.",
    )
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--target-samples", type=int, default=300_000)
    parser.add_argument("--num-workers", type=int, default=32)
    parser.add_argument(
        "--loadout-preset",
        default="meta_v3_1_1",
        choices=sorted(LOADOUT_PRESETS.keys()),
    )
    parser.add_argument(
        "--diy-preset",
        default="none",
        choices=sorted(DIY_PRESETS.keys()),
    )
    parser.add_argument("--bot-rehearsal", type=int, default=1)
    parser.add_argument("--perturb-per-round", type=int, default=1)
    parser.add_argument("--max-samples-per-episode", type=int, default=256)
    parser.add_argument("--ultimate-only", action="store_true")
    parser.add_argument("--seed-start", type=int, default=50_000)
    parser.add_argument("--game-version", default=DEFAULT_GAME_VERSION)
    args = parser.parse_args(argv)

    summary = collect_surrogate_dataset(
        SurrogateCollectConfig(
            out_dir=args.out_dir,
            target_samples=args.target_samples,
            num_workers=args.num_workers,
            loadout_preset=args.loadout_preset,
            diy_preset=args.diy_preset,
            bot_rehearsal=args.bot_rehearsal,
            perturb_per_round=args.perturb_per_round,
            max_samples_per_episode=args.max_samples_per_episode,
            multi_mode=not args.ultimate_only,
            seed_start=args.seed_start,
            game_version=args.game_version,
        )
    )
    print(f"Battle Surrogate collection complete: {summary}")


if __name__ == "__main__":
    main_surrogate_collect()
