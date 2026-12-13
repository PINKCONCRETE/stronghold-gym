"""v4 Atomic Factorized Behavioral Cloning Collector & Pure-GPU DDP Pretrainer.

Harvests legal factorized 3-tuple atomic actions ``(primary[128], arg_slot, arg_dir)`` —
including real tile-by-tile ``g.move(row, col, dir)`` placements and ``g.equip(item, unit)``
assignments — from ``bot.js (rehearsal=2)`` into zero-copy binary shards, and jointly
pretrains ``StrongholdTacticalPolicy`` Actor heads + Dual-Head Critic on 4x B20Z.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import queue
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as fn
from numpy.typing import NDArray
from torch.nn.parallel import DistributedDataParallel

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
from ash_core.shard_metadata import (
    COMMAND_ENCODING,
    CONTENT_IDS,
    TACTICAL_ENCODING,
    check_shard_encoding,
)
from ash_core.tactical_schema import (
    TACTICAL_BIN_BYTES,
    TACTICAL_EQUIP_BASE,
    TACTICAL_NUM_DIRS,
    TACTICAL_NUM_PLACE_UNITS,
    TACTICAL_NUM_TILES,
    TACTICAL_PLACE_BASE,
    TACTICAL_READY,
    TACTICAL_RETREAT_BASE,
    unpack_tactical_binary_batch,
)
from ash_rl.bc_provenance import match_split
from ash_rl.models import MODEL_PRESETS, portable_cfg_dict
from ash_rl.ppo import _resolve_device_and_ddp
from ash_rl.run_manifest import build_manifest, encoding_hash, register
from ash_rl.tactical_model import (
    StrongholdTacticalPolicy,
    load_tactical_policy,
    masked_label_smooth_ce,
)
from ash_sim.tactical_env import TacticalNodeBackend


@dataclass(frozen=True)
class TacticalBCCollectConfig:
    """Configuration for parallel atomic v4 BC expert trajectory collection."""

    out_dir: Path
    target_samples: int = 400_000
    min_matches: int = 1
    num_workers: int = 32
    visibility: TeammateVisibility = TeammateVisibility.VISIBLE
    loadout_preset: str = "meta_v3_1_1"
    diy_preset: str = "none"
    teammates: tuple[str, ...] = ("mixed",)
    bot_rehearsal: int = 2
    min_rounds_alliance: int = 12
    min_rounds_solo: int = 8
    keep_victory_only: bool = False
    multi_mode: bool = True
    gamma: float = 1.0
    seed_start: int = 80_000
    game_version: str = DEFAULT_GAME_VERSION


@dataclass(frozen=True)
class TacticalBCCollectSummary:
    """Summary returned after collecting a v4 atomic BC shard."""

    out_dir: Path
    total_samples: int
    place_samples: int
    equip_samples: int
    episodes_run: int
    episodes_won: int
    seats_kept: int
    mean_kept_rounds: float
    sim_errors: int
    elapsed_s: float


def _mode_for_v4_bc(cfg: TacticalBCCollectConfig, ep_idx: int) -> tuple[ModeConfig, int]:
    reward = RewardConfig(
        round_clear_bonus=0.12,
        round_clear_convex=True,
        perfect_round_bonus=0.0,
        lp_loss_penalty=0.0,
        elimination_penalty=0.0,
        victory_base_bonus=8.0,
        defeat_boss_progress_weight=3.5,
        adversarial_boss_share_weight=4.0,
        shaping_scale=0.0,
        kill_ratio_bonus=0.03,
        low_hp_danger_scale=1.0,
        prep_waste_penalty=0.002,
    )
    tick = TickRateConfig(normal_fps=30, boss_fps=20, enable_boss_frame_drop_jitter=False)
    common: dict[str, Any] = {
        "game_version": cfg.game_version,
        "teammate_strategies": cfg.teammates,
        "teammate_visibility": cfg.visibility,
        "loadout_preset": cfg.loadout_preset,
        "diy_preset": cfg.diy_preset,
        "tick_rate": tick,
        "reward": reward,
    }
    if not cfg.multi_mode:
        return (
            ModeConfig(
                difficulty=DifficultyMode.ULTIMATE,
                match_format=MatchFormat.ALLIANCE,
                num_seats=4,
                **common,
            ),
            cfg.min_rounds_alliance,
        )
    slot = ep_idx % 20
    if slot < 14:  # 70% Alliance Ultimate
        return (
            ModeConfig(
                difficulty=DifficultyMode.ULTIMATE,
                match_format=MatchFormat.ALLIANCE,
                num_seats=4,
                **common,
            ),
            cfg.min_rounds_alliance,
        )
    if slot < 17:  # 15% Alliance Extreme
        return (
            ModeConfig(
                difficulty=DifficultyMode.EXTREME,
                match_format=MatchFormat.ALLIANCE,
                num_seats=4,
                **common,
            ),
            cfg.min_rounds_alliance,
        )
    if slot < 19:  # 10% Solo Ultimate
        return (
            ModeConfig(
                difficulty=DifficultyMode.ULTIMATE,
                match_format=MatchFormat.SOLO_STANDARD,
                num_seats=1,
                **common,
            ),
            cfg.min_rounds_alliance,
        )
    return (  # 5% Solo Rapid
        ModeConfig(
            difficulty=DifficultyMode.FAST,
            match_format=MatchFormat.SOLO_RAPID,
            mode_id="mode_single_funny",
            num_seats=1,
            **common,
        ),
        cfg.min_rounds_solo,
    )


def collect_tactical_bc_dataset(cfg: TacticalBCCollectConfig) -> TacticalBCCollectSummary:
    """Harvest atomic v4 ``(obs_bin, actions_3, ret_coop, ret_comp)`` binary shards."""
    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    obs_path = cfg.out_dir / "obs_bin.u8"
    act_path = cfg.out_dir / "actions.i64"
    rc_path = cfg.out_dir / "ret_coop.f32"
    rk_path = cfg.out_dir / "ret_comp.f32"
    meta_path = cfg.out_dir / "meta.json"

    started = time.perf_counter()
    stop_event = threading.Event()
    ep_lock = threading.Lock()
    next_ep = [0]
    results_q: queue.Queue[dict[str, Any] | Exception] = queue.Queue(
        maxsize=max(8, cfg.num_workers * 2)
    )

    def _claim() -> int:
        with ep_lock:
            v = next_ep[0]
            next_ep[0] += 1
            return v

    def _worker() -> None:
        backend = TacticalNodeBackend(game_version=cfg.game_version)
        try:
            while not stop_event.is_set():
                ep_idx = _claim()
                mode, min_r = _mode_for_v4_bc(cfg, ep_idx)
                seed = cfg.seed_start + ep_idx
                resp = backend.rpc_raw(
                    {
                        "cmd": "collect_tactical_bc_episode",
                        "seed": seed,
                        "mode": mode.model_dump(),
                        "loadout": mode.resolved_loadout(),
                        "diy": mode.resolved_diy(),
                        "bot_rehearsal": cfg.bot_rehearsal,
                        "min_rounds_keep": min_r,
                        "keep_victory_only": cfg.keep_victory_only,
                        "gamma": cfg.gamma,
                    }
                )
                resp["match_id"] = f"bot:{seed}"
                results_q.put(resp)
        except Exception as exc:  # pragma: no cover
            results_q.put(exc)
        finally:
            backend.close()

    threads = [
        threading.Thread(target=_worker, name=f"v4-bc-col-{i}", daemon=True)
        for i in range(max(1, cfg.num_workers))
    ]
    for th in threads:
        th.start()

    total_samples = 0
    matches_written = 0
    place_samples = 0
    equip_samples = 0
    ready_samples = 0
    episodes_run = 0
    episodes_won = 0
    seats_kept = 0
    kept_rounds_sum = 0.0
    sim_errors = 0
    last_log_t = started

    try:
        with (
            obs_path.open("wb") as f_obs,
            act_path.open("wb") as f_act,
            rc_path.open("wb") as f_rc,
            rk_path.open("wb") as f_rk,
            (cfg.out_dir / "rows.jsonl").open("w", encoding="utf-8") as rows,
        ):
            while total_samples < cfg.target_samples or matches_written < cfg.min_matches:
                item = results_q.get()
                if isinstance(item, Exception):
                    stop_event.set()
                    raise item
                episodes_run += 1
                if item.get("victory"):
                    episodes_won += 1
                sim_errors += int(item.get("sim_errors", 0))
                seats_kept += int(item.get("seats_kept", 0))
                kept_rounds_sum += float(item.get("kept_rounds_sum", 0.0))

                n = int(item.get("total_steps", 0))
                if n > 0:
                    raw_bin = item["obs_bin"]
                    if len(raw_bin) != n * TACTICAL_BIN_BYTES:
                        msg = (
                            f"Tactical BC binary size mismatch: {len(raw_bin)} != "
                            f"{n * TACTICAL_BIN_BYTES}"
                        )
                        raise RuntimeError(msg)
                    act_arr = np.asarray(item["actions"], dtype=np.int64).reshape(n, 3)
                    rc_arr = np.asarray(item["ret_coop"], dtype=np.float32)
                    rk_arr = np.asarray(item["ret_comp"], dtype=np.float32)
                    f_obs.write(raw_bin)
                    f_act.write(act_arr.tobytes())
                    f_rc.write(rc_arr.tobytes())
                    f_rk.write(rk_arr.tobytes())
                    row = json.dumps({"match_id": item["match_id"], "source": "bot"})
                    rows.write((row + "\n") * n)
                    matches_written += 1
                    total_samples += n
                    prim = act_arr[:, 0]
                    place_samples += int(
                        ((prim >= TACTICAL_PLACE_BASE) & (prim < TACTICAL_RETREAT_BASE)).sum()
                    )
                    equip_samples += int(
                        ((prim >= TACTICAL_EQUIP_BASE) & (prim < TACTICAL_PLACE_BASE)).sum()
                    )
                    ready_samples += int((prim == TACTICAL_READY).sum())

                now = time.perf_counter()
                if now - last_log_t >= 10.0 or total_samples >= cfg.target_samples:
                    last_log_t = now
                    el = max(1e-6, now - started)
                    wr = 100.0 * episodes_won / max(1, episodes_run)
                    mr = kept_rounds_sum / max(1, seats_kept)
                    print(
                        f"[v4-bc-collect] samples={total_samples}/{cfg.target_samples} "
                        f"({total_samples / el:.0f}/s) place={place_samples} equip={equip_samples} "
                        f"eps={episodes_run} win={wr:.1f}% kept_seats={seats_kept} "
                        f"kept_r={mr:.2f} sim_err={sim_errors}",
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
    mean_kept_r = kept_rounds_sum / max(1, seats_kept)
    meta_info = {
        "content_ids": [[cfg.game_version, CONTENT_IDS[cfg.game_version]]],
        "schema_version": TACTICAL_ENCODING,
        "game_version": cfg.game_version,
        "visibility": cfg.visibility.value,
        "loadout_preset": cfg.loadout_preset,
        "diy_preset": cfg.diy_preset,
        "bot_rehearsal": cfg.bot_rehearsal,
        "gamma": cfg.gamma,
        "tactical_bin_bytes": TACTICAL_BIN_BYTES,
        "total_samples": total_samples,
        "place_samples": place_samples,
        "equip_samples": equip_samples,
        "ready_samples": ready_samples,
        "episodes_run": episodes_run,
        "episodes_won": episodes_won,
        "seats_kept": seats_kept,
        "mean_kept_rounds": mean_kept_r,
        "sim_errors": sim_errors,
        "elapsed_s": elapsed,
    }
    meta_path.write_text(json.dumps(meta_info, indent=2), encoding="utf-8")

    return TacticalBCCollectSummary(
        out_dir=cfg.out_dir,
        total_samples=total_samples,
        place_samples=place_samples,
        equip_samples=equip_samples,
        episodes_run=episodes_run,
        episodes_won=episodes_won,
        seats_kept=seats_kept,
        mean_kept_rounds=mean_kept_r,
        sim_errors=sim_errors,
        elapsed_s=elapsed,
    )


@dataclass(frozen=True)
class TacticalBCTrainConfig:
    """Hyperparameters for pure-GPU 4x B20Z DDP v4 Atomic BC + Dual-Critic pretraining."""

    data_dirs: tuple[Path, ...]
    checkpoint_dir: Path
    model_preset: str = "large_120m"
    epochs: int = 15
    batch_size: int = 512
    learning_rate: float = 3e-4
    min_lr_ratio: float = 0.05
    weight_decay: float = 0.01
    label_smoothing: float = 0.02
    equip_loss_weight: float = 3.0
    vf_coef: float = 0.5
    val_frac: float = 0.08
    use_bf16: bool = True
    compile_model: bool = False
    resume_from: Path | None = None
    seed: int = 42
    device: str = "auto"
    allow_legacy_encoding: bool = False
    allow_full_observations: bool = False
    command_actions: bool = False


@dataclass(frozen=True)
class TacticalBCTrainSummary:
    """Summary returned after v4 Atomic BC pretraining."""

    total_samples: int
    epochs: int
    best_epoch: int
    val_loss: float
    val_prim_top1: float
    val_tile_top1: float
    val_dir_top1: float
    val_equip_top1: float
    val_vf_mse: float
    checkpoint_path: Path | None
    elapsed_s: float
    validation_by_source: dict[str, dict[str, float | None]]


def _load_tactical_bc_shards(
    data_dirs: tuple[Path, ...],
    *,
    allow_legacy: bool = False,
    command_actions: bool = False,
) -> tuple[NDArray[np.uint8], NDArray[np.int64], NDArray[np.float32], NDArray[np.float32]]:
    obs_l: list[NDArray[np.uint8]] = []
    act_l: list[NDArray[np.int64]] = []
    rc_l: list[NDArray[np.float32]] = []
    rk_l: list[NDArray[np.float32]] = []
    for d in data_dirs:
        check_shard_encoding(
            d,
            COMMAND_ENCODING if command_actions else TACTICAL_ENCODING,
            allow_legacy=allow_legacy and not command_actions,
        )
        if command_actions and json.loads((d / "meta.json").read_bytes()).get(
            "encoding"
        ) != encoding_hash(True):
            raise ValueError(f"{d}: command observation fingerprint mismatch")
        op = d / "obs_bin.u8"
        n = op.stat().st_size // TACTICAL_BIN_BYTES
        if n <= 0:
            continue
        obs_l.append(
            np.asarray(np.memmap(op, dtype=np.uint8, mode="r", shape=(n, TACTICAL_BIN_BYTES)))
        )
        act_l.append(
            np.asarray(np.memmap(d / "actions.i64", dtype=np.int64, mode="r", shape=(n, 3)))
        )
        rc_l.append(
            np.asarray(np.memmap(d / "ret_coop.f32", dtype=np.float32, mode="r", shape=(n,)))
        )
        rk_l.append(
            np.asarray(np.memmap(d / "ret_comp.f32", dtype=np.float32, mode="r", shape=(n,)))
        )
    if not obs_l:
        msg = f"No v4 tactical BC shards found in {data_dirs}"
        raise RuntimeError(msg)
    if len(obs_l) == 1:
        return obs_l[0], act_l[0], rc_l[0], rk_l[0]
    return (
        np.concatenate(obs_l, axis=0),
        np.concatenate(act_l, axis=0),
        np.concatenate(rc_l, axis=0),
        np.concatenate(rk_l, axis=0),
    )


class TacticalBCDataset:
    """Random access to the raw observation, factorized action and returns in a v4 shard."""

    def __init__(
        self, data_dir: Path, *, allow_legacy: bool = False, command_actions: bool = False
    ) -> None:
        self.obs, self.actions, self.ret_coop, self.ret_comp = _load_tactical_bc_shards(
            (data_dir,), allow_legacy=allow_legacy, command_actions=command_actions
        )

    def __len__(self) -> int:
        return len(self.obs)

    def __getitem__(self, index: int) -> tuple[NDArray[np.uint8], NDArray[np.int64], float, float]:
        return (
            self.obs[index],
            self.actions[index],
            float(self.ret_coop[index]),
            float(self.ret_comp[index]),
        )


def _compute_tactical_bc_loss(
    model: StrongholdTacticalPolicy,
    obs: dict[str, torch.Tensor],
    actions_3: torch.Tensor,
    ret_coop: torch.Tensor,
    ret_comp: torch.Tensor,
    *,
    label_smoothing: float,
    vf_coef: float,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    prim_logits, v_coop, v_comp, aux, ctx, tile_enc, unit_enc = model._primary_and_values(obs)
    a_p = actions_3[:, 0]
    a_slot = actions_3[:, 1]
    a_dir = actions_3[:, 2]

    tile_logits, equip_logits, h_u, is_place, is_equip = model._secondary_logits(
        obs, ctx, tile_enc, unit_enc, a_p
    )
    dir_logits = model._dir_logits(ctx, tile_enc, h_u, a_slot)

    b_idx = torch.arange(a_p.shape[0], device=a_p.device)
    u_idx = (a_p - TACTICAL_PLACE_BASE).clamp(0, TACTICAL_NUM_PLACE_UNITS - 1)
    e_idx = (a_p - TACTICAL_EQUIP_BASE).clamp(0, 4)

    ce_prim = masked_label_smooth_ce(prim_logits, a_p, obs["primary_mask"] > 0, label_smoothing)
    ce_tile = masked_label_smooth_ce(
        tile_logits,
        a_slot.clamp(0, TACTICAL_NUM_TILES - 1),
        obs["place_tile_mask"][b_idx, u_idx] > 0,
        label_smoothing,
    )
    ce_dir = masked_label_smooth_ce(
        dir_logits,
        a_dir.clamp(0, TACTICAL_NUM_DIRS - 1),
        torch.ones_like(dir_logits, dtype=torch.bool),
        label_smoothing,
    )
    ce_equip = masked_label_smooth_ce(
        equip_logits,
        a_slot.clamp(0, TACTICAL_NUM_PLACE_UNITS - 1),
        obs["equip_target_mask"][b_idx, e_idx] > 0,
        label_smoothing,
    )

    f_place = is_place.float()
    f_equip = is_equip.float()
    actor_loss = (ce_prim + f_place * (ce_tile + ce_dir) + f_equip * ce_equip).mean()

    vf_loss = fn.smooth_l1_loss(v_coop, ret_coop, beta=1.0) + fn.smooth_l1_loss(
        v_comp, ret_comp, beta=1.0
    )
    vf_mse = fn.mse_loss(v_coop, ret_coop) + fn.mse_loss(v_comp, ret_comp)
    total = actor_loss + vf_coef * vf_loss + 0.01 * aux

    prim_hit = (prim_logits.argmax(dim=-1) == a_p).float()
    tile_hit = (tile_logits.argmax(dim=-1) == a_slot).float() * f_place
    dir_hit = (dir_logits.argmax(dim=-1) == a_dir).float() * f_place
    equip_hit = (equip_logits.argmax(dim=-1) == a_slot).float() * f_equip

    return total, {
        "loss": total.detach(),
        "vf_mse": vf_mse.detach(),
        "prim_hits": prim_hit.sum().detach(),
        "tile_hits": tile_hit.sum().detach(),
        "dir_hits": dir_hit.sum().detach(),
        "place_cnt": f_place.sum().detach(),
        "equip_hits": equip_hit.sum().detach(),
        "equip_cnt": f_equip.sum().detach(),
    }


def _save_tactical_checkpoint(
    path: Path,
    policy: StrongholdTacticalPolicy,
    cfg: Any,
    manifest: dict[str, Any],
    extra: dict[str, Any],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": policy.state_dict(),
            "arch_cfg": policy.arch_config(),
            "cfg": portable_cfg_dict(cfg),
            "run_manifest": register(
                manifest,
                {
                    "kind": "whole_match_validation",
                    "matches": extra["validation_matches"],
                    "passed": math.isfinite(extra["val_loss"]),
                    "by_source": extra["validation_by_source"],
                },
            ),
            **extra,
        },
        path,
    )


def train_tactical_bc(cfg: TacticalBCTrainConfig) -> TacticalBCTrainSummary:
    """Train ``StrongholdTacticalPolicy`` via 3-stage Factorized BC + Dual-Critic on 1..N GPUs."""
    if cfg.epochs < 1:
        raise ValueError("epochs must be positive")
    device, rank, world_size, use_ddp = _resolve_device_and_ddp(cfg.device)
    torch.manual_seed(cfg.seed + rank * 1009)
    np.random.seed(cfg.seed + rank * 1009)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
    bf16_active = bool(cfg.use_bf16 and device.type == "cuda" and torch.cuda.is_bf16_supported())

    if not cfg.allow_full_observations:
        for directory in cfg.data_dirs:
            path = directory / "meta.json"
            if path.is_file() and json.loads(path.read_bytes()).get("visibility") == "full":
                raise ValueError(f"{path}: full observations require --allow-full-observations")
    obs_raw, act_all, rc_all, rk_all = _load_tactical_bc_shards(
        cfg.data_dirs, allow_legacy=cfg.allow_legacy_encoding, command_actions=cfg.command_actions
    )
    n_total = len(obs_raw)
    tr_idx, by_source, held_matches = match_split(cfg.data_dirs, cfg.val_frac, cfg.seed)
    n_val = sum(map(len, by_source.values()))
    best_sources: dict[str, dict[str, float | None]] = {}
    manifest = (
        build_manifest(
            cfg.resume_from,
            cfg.data_dirs,
            mode=ModeConfig(teammate_visibility=TeammateVisibility.VISIBLE),
            inputs={"split_seed": cfg.seed, "validation_matches": held_matches},
            command_actions=cfg.command_actions,
        )
        if rank == 0
        else {}
    )

    if cfg.resume_from is not None and cfg.resume_from.exists():
        base_model = load_tactical_policy(
            cfg.resume_from,
            device,
            expected_encoding=encoding_hash(cfg.command_actions),
            allow_missing_encoding=not cfg.command_actions,
        )
    else:
        base_model = StrongholdTacticalPolicy(preset=cfg.model_preset).to(device)

    train_mod: nn.Module = base_model
    if cfg.compile_model and device.type == "cuda" and hasattr(torch, "compile"):
        train_mod = torch.compile(base_model, dynamic=True)  # type: ignore[assignment]
    ddp_model: nn.Module = (
        DistributedDataParallel(
            train_mod,
            device_ids=[device.index] if device.type == "cuda" else None,
            find_unused_parameters=base_model.num_experts > 1,
        )
        if use_ddp
        else train_mod
    )
    optimizer = torch.optim.AdamW(
        ddp_model.parameters(),
        lr=cfg.learning_rate,
        weight_decay=cfg.weight_decay,
        fused=device.type == "cuda",
    )

    started = time.perf_counter()
    best_val_loss = float("inf")
    best_epoch = 0
    best_metrics = (float("inf"), 0.0, 0.0, 0.0, 0.0, 0.0)
    ckpt_path: Path | None = None

    if rank == 0:
        print(
            f"[v4-bc] preset={cfg.model_preset} params={base_model.param_count():,} "
            f"world={world_size} bf16={bf16_active} compile={cfg.compile_model} "
            f"total={n_total:,} train={len(tr_idx):,} val={n_val:,}",
            flush=True,
        )

    ctx_fn = (
        (lambda: torch.autocast(device_type="cuda", dtype=torch.bfloat16))
        if bf16_active
        else contextlib.nullcontext
    )

    try:
        for epoch in range(1, cfg.epochs + 1):
            t_ep = time.perf_counter()
            rng = np.random.default_rng(cfg.seed + epoch * 7919)
            perm = rng.permutation(tr_idx)
            usable = (len(perm) // (cfg.batch_size * world_size)) * (cfg.batch_size * world_size)
            rank_idx = perm[rank::world_size] if usable == 0 else perm[:usable][rank::world_size]

            prog = (epoch - 1) / max(1, cfg.epochs - 1)
            cos = 0.5 * (1.0 + math.cos(math.pi * prog))
            lr_now = cfg.learning_rate * (cfg.min_lr_ratio + (1.0 - cfg.min_lr_ratio) * cos)
            optimizer.param_groups[0]["lr"] = lr_now

            ddp_model.train()
            tr_loss_sum = 0.0
            tr_steps = 0
            for start in range(0, len(rank_idx), cfg.batch_size):
                b_ids = rank_idx[start : start + cfg.batch_size]
                if len(b_ids) == 0:
                    continue
                obs_t = unpack_tactical_binary_batch(obs_raw[b_ids], device)
                nb = device.type == "cuda"
                act_t = torch.from_numpy(act_all[b_ids]).to(device, non_blocking=nb)
                rc_t = torch.from_numpy(rc_all[b_ids]).to(device, non_blocking=nb)
                rk_t = torch.from_numpy(rk_all[b_ids]).to(device, non_blocking=nb)
                with ctx_fn():
                    _, joint_lp, _, v_c, v_k, aux, _ = ddp_model(
                        obs_t,
                        act_t,
                        label_smoothing=cfg.label_smoothing,
                    )
                    vf_loss = fn.smooth_l1_loss(v_c, rc_t, beta=1.0) + fn.smooth_l1_loss(
                        v_k, rk_t, beta=1.0
                    )
                    is_eq = (act_t[:, 0] >= TACTICAL_EQUIP_BASE) & (
                        act_t[:, 0] < TACTICAL_PLACE_BASE
                    )
                    act_w = torch.where(is_eq, float(cfg.equip_loss_weight), 1.0)
                    actor_loss = (-joint_lp * act_w).mean()
                    loss = actor_loss + cfg.vf_coef * vf_loss + 0.01 * aux
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(ddp_model.parameters(), 1.0)
                optimizer.step()
                tr_loss_sum += float(loss.item())
                tr_steps += 1

            if rank == 0:
                base_model.eval()
                v_loss_s = 0.0
                v_vf_s = 0.0
                p_hits = 0.0
                t_hits = 0.0
                d_hits = 0.0
                pl_cnt = 0.0
                e_hits = 0.0
                eq_cnt = 0.0
                metrics: dict[str, dict[str, float | None]] = {}
                batch = max(cfg.batch_size, 512)
                for source, ids in by_source.items():
                    sums = dict.fromkeys(
                        (
                            "loss",
                            "vf_mse",
                            "prim_hits",
                            "tile_hits",
                            "dir_hits",
                            "place_cnt",
                            "equip_hits",
                            "equip_cnt",
                        ),
                        0.0,
                    )
                    for start in range(0, len(ids), batch):
                        b_ids = ids[start : start + batch]
                        obs_t = unpack_tactical_binary_batch(obs_raw[b_ids], device)
                        act_t = torch.from_numpy(act_all[b_ids]).to(device)
                        rc_t = torch.from_numpy(rc_all[b_ids]).to(device)
                        rk_t = torch.from_numpy(rk_all[b_ids]).to(device)
                        with torch.no_grad(), ctx_fn():
                            _, st = _compute_tactical_bc_loss(
                                base_model,
                                obs_t,
                                act_t,
                                rc_t,
                                rk_t,
                                label_smoothing=0.0,
                                vf_coef=cfg.vf_coef,
                            )
                        for key, value in st.items():
                            weight = len(b_ids) if key in ("loss", "vf_mse") else 1
                            sums[key] += float(value.item()) * weight
                    metrics[source] = {
                        "rows": len(ids),
                        "loss": sums["loss"] / len(ids) if len(ids) else None,
                        "vf_mse": sums["vf_mse"] / len(ids) if len(ids) else None,
                        "prim_top1": sums["prim_hits"] / len(ids) if len(ids) else None,
                        "tile_top1": sums["tile_hits"] / sums["place_cnt"]
                        if sums["place_cnt"]
                        else None,
                        "dir_top1": sums["dir_hits"] / sums["place_cnt"]
                        if sums["place_cnt"]
                        else None,
                        "equip_top1": sums["equip_hits"] / sums["equip_cnt"]
                        if sums["equip_cnt"]
                        else None,
                    }
                    v_loss_s += sums["loss"]
                    v_vf_s += sums["vf_mse"]
                    p_hits += sums["prim_hits"]
                    t_hits += sums["tile_hits"]
                    d_hits += sums["dir_hits"]
                    pl_cnt += sums["place_cnt"]
                    e_hits += sums["equip_hits"]
                    eq_cnt += sums["equip_cnt"]

                print(json.dumps({"epoch": epoch, "validation_by_source": metrics}), flush=True)
                nv = n_val
                val_loss = v_loss_s / nv
                val_vf = v_vf_s / nv
                prim_acc = p_hits / nv
                tile_acc = t_hits / max(1.0, pl_cnt)
                dir_acc = d_hits / max(1.0, pl_cnt)
                eq_acc = e_hits / max(1.0, eq_cnt)
                ep_s = time.perf_counter() - t_ep
                print(
                    f"[v4-bc ep {epoch:02d}/{cfg.epochs}] lr={lr_now:.2e} "
                    f"tr={tr_loss_sum / max(1, tr_steps):.4f} val={val_loss:.4f} | "
                    f"prim={prim_acc * 100:.1f}% tile={tile_acc * 100:.1f}% "
                    f"dir={dir_acc * 100:.1f}% eq={eq_acc * 100:.1f}% "
                    f"vf_mse={val_vf:.3f} ({ep_s:.1f}s)",
                    flush=True,
                )
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    best_epoch = epoch
                    best_sources = metrics
                    best_metrics = (val_loss, prim_acc, tile_acc, dir_acc, eq_acc, val_vf)
                    ckpt_path = cfg.checkpoint_dir / "v4_bc_best.pt"
                    _save_tactical_checkpoint(
                        ckpt_path,
                        base_model,
                        cfg,
                        manifest,
                        {
                            "epoch": epoch,
                            "val_loss": val_loss,
                            "prim_top1": prim_acc,
                            "validation_by_source": metrics,
                            "validation_matches": held_matches,
                        },
                    )
            if use_ddp and dist.is_initialized():
                dist.barrier()

        if rank == 0:
            _save_tactical_checkpoint(
                cfg.checkpoint_dir / "v4_bc_latest.pt",
                base_model,
                cfg,
                manifest,
                {
                    "epoch": cfg.epochs,
                    "val_loss": val_loss,
                    "validation_by_source": metrics,
                    "validation_matches": held_matches,
                },
            )
    finally:
        if use_ddp and dist.is_initialized():
            dist.destroy_process_group()

    return TacticalBCTrainSummary(
        total_samples=n_total,
        epochs=cfg.epochs,
        best_epoch=best_epoch,
        val_loss=best_metrics[0],
        val_prim_top1=best_metrics[1],
        val_tile_top1=best_metrics[2],
        val_dir_top1=best_metrics[3],
        val_equip_top1=best_metrics[4],
        val_vf_mse=best_metrics[5],
        checkpoint_path=ckpt_path,
        validation_by_source=best_sources,
        elapsed_s=max(1e-6, time.perf_counter() - started),
    )


def main_v4_bc_collect(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="ash-v4-bc-collect",
        description="Harvest atomic v4 (unit, tile, dir) & (item, unit) BC shards from bot.js.",
    )
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--target-samples", type=int, default=400_000)
    parser.add_argument("--min-matches", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=32)
    parser.add_argument(
        "--teammate-visibility",
        default="visible",
        choices=[v.value for v in TeammateVisibility],
    )
    parser.add_argument(
        "--loadout-preset", default="meta_v3_1_1", choices=sorted(LOADOUT_PRESETS.keys())
    )
    parser.add_argument("--diy-preset", default="none", choices=sorted(DIY_PRESETS.keys()))
    parser.add_argument("--bot-rehearsal", type=int, default=2)
    parser.add_argument("--min-rounds-alliance", type=int, default=12)
    parser.add_argument("--min-rounds-solo", type=int, default=8)
    parser.add_argument("--keep-victory-only", action="store_true")
    parser.add_argument("--ultimate-only", action="store_true")
    parser.add_argument("--gamma", type=float, default=1.0)
    parser.add_argument("--seed-start", type=int, default=80_000)
    parser.add_argument("--game-version", default=DEFAULT_GAME_VERSION)
    args = parser.parse_args(argv)

    summary = collect_tactical_bc_dataset(
        TacticalBCCollectConfig(
            out_dir=args.out_dir,
            target_samples=args.target_samples,
            min_matches=args.min_matches,
            num_workers=args.num_workers,
            visibility=TeammateVisibility(args.teammate_visibility),
            loadout_preset=args.loadout_preset,
            diy_preset=args.diy_preset,
            bot_rehearsal=args.bot_rehearsal,
            min_rounds_alliance=args.min_rounds_alliance,
            min_rounds_solo=args.min_rounds_solo,
            keep_victory_only=args.keep_victory_only,
            multi_mode=not args.ultimate_only,
            gamma=args.gamma,
            seed_start=args.seed_start,
            game_version=args.game_version,
        )
    )
    print(f"v4 Atomic BC collection complete: {summary}")


def main_v4_bc(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="ash-v4-bc",
        description="Pure-GPU DDP Factorized Atomic BC + Dual-Critic pretrainer (v4).",
    )
    parser.add_argument("--allow-legacy-encoding", action="store_true")
    parser.add_argument(
        "--command-actions", action="store_true", help="Train on command-profile shards"
    )
    parser.add_argument("--allow-full-observations", action="store_true")
    parser.add_argument("--data-dir", type=Path, nargs="+", required=True)
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument(
        "--model-preset",
        default="large_120m",
        choices=sorted(MODEL_PRESETS.keys()),
    )
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--label-smoothing", type=float, default=0.02)
    parser.add_argument("--equip-loss-weight", type=float, default=3.0)
    parser.add_argument("--vf-coef", type=float, default=0.5)
    parser.add_argument("--val-frac", type=float, default=0.08)
    parser.add_argument("--no-bf16", action="store_true")
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args(argv)

    summary = train_tactical_bc(
        TacticalBCTrainConfig(
            data_dirs=tuple(args.data_dir),
            allow_legacy_encoding=args.allow_legacy_encoding,
            command_actions=args.command_actions,
            allow_full_observations=args.allow_full_observations,
            checkpoint_dir=args.checkpoint_dir,
            model_preset=args.model_preset,
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.lr,
            label_smoothing=args.label_smoothing,
            equip_loss_weight=args.equip_loss_weight,
            vf_coef=args.vf_coef,
            val_frac=args.val_frac,
            use_bf16=not args.no_bf16,
            compile_model=args.compile,
            resume_from=args.resume,
            seed=args.seed,
            device=args.device,
        )
    )
    print(f"v4 Atomic BC training complete: {summary}")


if __name__ == "__main__":
    main_v4_bc()
