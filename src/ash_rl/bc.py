"""Pure-GPU Distributed Behavioral Cloning + Dual-Head Critic Joint Pretrainer.

Saturates 4x NVIDIA B20Z (BF16 + torch.compile + fused AdamW + DDP) directly from zero-copy
memory-mapped 13,160-byte binary shards harvested by ``ash_rl.bc_collect`` (and optional
upsampled human demonstration shards). Saves standard checkpoints directly resumable by
``ash_rl.train --resume bc_best.pt`` with calibrated Actor logits and Dual-Head Critic values.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as fn
from numpy.typing import NDArray
from torch.distributions import Categorical
from torch.nn.parallel import DistributedDataParallel

from ash_core.actions import (
    BOND_FEAT_DIM,
    CHOICE_FEAT_DIM,
    GLOBAL_DIM,
    NUM_BOND_SLOTS,
    NUM_CHOICE_SLOTS,
    NUM_GLOBAL_IDS,
    NUM_RICH_ACTIONS,
    NUM_SHOP_SLOTS,
    NUM_TEAMMATE_SLOTS,
    NUM_UNIT_SLOTS,
    SHOP_FEAT_DIM,
    TEAMMATE_FEAT_DIM,
    UNIT_FEAT_DIM,
)
from ash_core.config import ModeConfig, TeammateVisibility
from ash_rl.models import MODEL_PRESETS, StrongholdEntityPolicy, load_policy_from_checkpoint
from ash_rl.ppo import _resolve_device_and_ddp
from ash_sim.rich_env import OBS_BIN_BYTES

_F32_COUNT = (
    GLOBAL_DIM
    + NUM_BOND_SLOTS * BOND_FEAT_DIM
    + NUM_SHOP_SLOTS * SHOP_FEAT_DIM
    + NUM_UNIT_SLOTS * UNIT_FEAT_DIM
    + NUM_CHOICE_SLOTS * CHOICE_FEAT_DIM
    + NUM_TEAMMATE_SLOTS * TEAMMATE_FEAT_DIM
)
_I32_COUNT = (
    NUM_GLOBAL_IDS
    + NUM_BOND_SLOTS
    + NUM_SHOP_SLOTS
    + NUM_UNIT_SLOTS
    + NUM_CHOICE_SLOTS
    + NUM_TEAMMATE_SLOTS
)
_I8_COUNT = (
    NUM_BOND_SLOTS
    + NUM_SHOP_SLOTS
    + NUM_UNIT_SLOTS
    + NUM_CHOICE_SLOTS
    + NUM_TEAMMATE_SLOTS
    + NUM_RICH_ACTIONS
)
_I32_BYTE_OFF = _F32_COUNT * 4
_I8_BYTE_OFF = _I32_BYTE_OFF + _I32_COUNT * 4


def unpack_obs_binary_batch(
    raw_batch: NDArray[np.uint8],
    device: torch.device,
) -> dict[str, torch.Tensor]:
    """Vectorized zero-loop unpack of ``(B, 13160)`` uint8 binary obs directly to ``device``."""
    bsz = int(raw_batch.shape[0])
    f32 = np.ascontiguousarray(raw_batch[:, :_I32_BYTE_OFF]).view("<f4").reshape(bsz, _F32_COUNT)
    ids = (
        np.ascontiguousarray(raw_batch[:, _I32_BYTE_OFF:_I8_BYTE_OFF])
        .view("<i4")
        .reshape(bsz, _I32_COUNT)
        .astype(np.int64)
    )
    masks = (
        np.ascontiguousarray(raw_batch[:, _I8_BYTE_OFF:OBS_BIN_BYTES])
        .view(np.int8)
        .reshape(bsz, _I8_COUNT)
    )

    o_bond_f = GLOBAL_DIM
    o_shop_f = o_bond_f + NUM_BOND_SLOTS * BOND_FEAT_DIM
    o_unit_f = o_shop_f + NUM_SHOP_SLOTS * SHOP_FEAT_DIM
    o_choice_f = o_unit_f + NUM_UNIT_SLOTS * UNIT_FEAT_DIM
    o_mate_f = o_choice_f + NUM_CHOICE_SLOTS * CHOICE_FEAT_DIM

    o_bond_i = NUM_GLOBAL_IDS
    o_shop_i = o_bond_i + NUM_BOND_SLOTS
    o_unit_i = o_shop_i + NUM_SHOP_SLOTS
    o_choice_i = o_unit_i + NUM_UNIT_SLOTS
    o_mate_i = o_choice_i + NUM_CHOICE_SLOTS

    o_shop_m = NUM_BOND_SLOTS
    o_unit_m = o_shop_m + NUM_SHOP_SLOTS
    o_choice_m = o_unit_m + NUM_UNIT_SLOTS
    o_mate_m = o_choice_m + NUM_CHOICE_SLOTS
    o_act_m = o_mate_m + NUM_TEAMMATE_SLOTS

    use_cuda = device.type == "cuda"
    if use_cuda:
        t_f32 = torch.from_numpy(f32).pin_memory().to(device, non_blocking=True)
        t_ids = torch.from_numpy(ids).pin_memory().to(device, non_blocking=True)
        t_msk = torch.from_numpy(masks).pin_memory().to(device, non_blocking=True)
    else:
        t_f32 = torch.from_numpy(f32).to(device)
        t_ids = torch.from_numpy(ids).to(device)
        t_msk = torch.from_numpy(masks).to(device)

    return {
        "global_vec": t_f32[:, 0:o_bond_f],
        "global_ids": t_ids[:, 0:o_bond_i],
        "bond_tokens": t_f32[:, o_bond_f:o_shop_f].reshape(bsz, NUM_BOND_SLOTS, BOND_FEAT_DIM),
        "bond_ids": t_ids[:, o_bond_i:o_shop_i],
        "bond_mask": t_msk[:, 0:o_shop_m],
        "shop_tokens": t_f32[:, o_shop_f:o_unit_f].reshape(bsz, NUM_SHOP_SLOTS, SHOP_FEAT_DIM),
        "shop_ids": t_ids[:, o_shop_i:o_unit_i],
        "shop_mask": t_msk[:, o_shop_m:o_unit_m],
        "unit_tokens": t_f32[:, o_unit_f:o_choice_f].reshape(bsz, NUM_UNIT_SLOTS, UNIT_FEAT_DIM),
        "unit_ids": t_ids[:, o_unit_i:o_choice_i],
        "unit_mask": t_msk[:, o_unit_m:o_choice_m],
        "choice_tokens": t_f32[:, o_choice_f:o_mate_f].reshape(
            bsz, NUM_CHOICE_SLOTS, CHOICE_FEAT_DIM
        ),
        "choice_ids": t_ids[:, o_choice_i:o_mate_i],
        "choice_mask": t_msk[:, o_choice_m:o_mate_m],
        "teammate_tokens": t_f32[:, o_mate_f:_F32_COUNT].reshape(
            bsz, NUM_TEAMMATE_SLOTS, TEAMMATE_FEAT_DIM
        ),
        "teammate_ids": t_ids[:, o_mate_i:_I32_COUNT],
        "teammate_mask": t_msk[:, o_mate_m:o_act_m],
        "action_mask": t_msk[:, o_act_m:_I8_COUNT],
    }


@dataclass(frozen=True)
class BCShard:
    """Memory-mapped binary demonstration shard."""

    obs_bin: NDArray[np.uint8]
    actions: NDArray[np.int64]
    ret_coop: NDArray[np.float32]
    ret_comp: NDArray[np.float32]
    num_samples: int
    meta: dict[str, Any]


def load_bc_shard(shard_dir: Path) -> BCShard:
    """Open a binary BC shard as read-only memory maps."""
    meta = json.loads((shard_dir / "meta.json").read_text(encoding="utf-8"))
    n = int(meta["num_samples"])
    if n <= 0:
        msg = f"BC shard has no samples: {shard_dir}"
        raise ValueError(msg)
    obs_bin = np.memmap(
        shard_dir / "obs_bin.u8", dtype=np.uint8, mode="r", shape=(n, OBS_BIN_BYTES)
    )
    actions = np.memmap(shard_dir / "actions.i64", dtype="<i8", mode="r", shape=(n,))
    ret_coop = np.memmap(shard_dir / "ret_coop.f32", dtype="<f4", mode="r", shape=(n,))
    ret_comp = np.memmap(shard_dir / "ret_comp.f32", dtype="<f4", mode="r", shape=(n,))
    return BCShard(
        obs_bin=obs_bin,
        actions=actions,
        ret_coop=ret_coop,
        ret_comp=ret_comp,
        num_samples=n,
        meta=meta,
    )


@dataclass(frozen=True)
class BCTrainConfig:
    """Hyperparameters for pure-GPU BC + dual-head Critic joint pretraining."""

    data_dirs: tuple[Path, ...]
    human_data_dirs: tuple[Path, ...] = ()
    human_repeat: int = 8
    out_dir: Path = Path("runs/bc_v3_1")
    model_preset: str = "large_120m"
    d_model: int = 128
    nhead: int = 4
    num_layers: int = 2
    epochs: int = 12
    batch_size: int = 1024
    learning_rate: float = 3e-4
    min_lr_ratio: float = 0.05
    warmup_frac: float = 0.08
    weight_decay: float = 0.02
    label_smoothing: float = 0.02
    vf_coef: float = 0.25
    moe_aux_coef: float = 0.01
    max_grad_norm: float = 1.0
    val_frac: float = 0.05
    use_bf16: bool = True
    grad_checkpointing: bool = False
    compile_model: bool = False
    resume_from: Path | None = None
    seed: int = 42
    device: str = "auto"
    tb_log_dir: Path | None = None


@dataclass(frozen=True)
class BCTrainSummary:
    """Summary returned after BC + Critic pretraining."""

    total_train_samples: int
    total_val_samples: int
    epochs: int
    best_val_ce: float
    best_val_top1: float
    best_val_top3: float
    best_val_vf_mse: float
    elapsed_s: float
    best_checkpoint: Path | None
    latest_checkpoint: Path | None


def _save_bc_checkpoint(
    path: Path,
    policy: StrongholdEntityPolicy,
    cfg: BCTrainConfig,
    mode: ModeConfig,
    step: int,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": policy.state_dict(),
            "arch_cfg": policy.arch_config(),
            "bc_cfg": {
                k: (str(v) if isinstance(v, Path) else v)
                for k, v in cfg.__dict__.items()
                if k not in ("data_dirs", "human_data_dirs")
            },
            "mode_cfg": mode.model_dump(),
            "global_step": step,
            "stage_idx": 0,
        },
        path,
    )


def _gather_multi_shard(
    shards: Sequence[BCShard],
    pairs: NDArray[np.int64],
) -> tuple[NDArray[np.uint8], NDArray[np.int64], NDArray[np.float32], NDArray[np.float32]]:
    """Gather ``(shard_idx, row_idx)`` pairs into contiguous batch arrays."""
    bsz = int(pairs.shape[0])
    obs_out = np.empty((bsz, OBS_BIN_BYTES), dtype=np.uint8)
    act_out = np.empty(bsz, dtype=np.int64)
    rc_out = np.empty(bsz, dtype=np.float32)
    rk_out = np.empty(bsz, dtype=np.float32)

    if len(shards) == 1:
        rows = pairs[:, 1]
        sh = shards[0]
        obs_out[:] = sh.obs_bin[rows]
        act_out[:] = sh.actions[rows]
        rc_out[:] = sh.ret_coop[rows]
        rk_out[:] = sh.ret_comp[rows]
        return obs_out, act_out, rc_out, rk_out

    for s_idx, sh in enumerate(shards):
        mask = pairs[:, 0] == s_idx
        if not np.any(mask):
            continue
        rows = pairs[mask, 1]
        obs_out[mask] = sh.obs_bin[rows]
        act_out[mask] = sh.actions[rows]
        rc_out[mask] = sh.ret_coop[rows]
        rk_out[mask] = sh.ret_comp[rows]
    return obs_out, act_out, rc_out, rk_out


def train_bc(
    cfg: BCTrainConfig,
    mode_cfg: ModeConfig | None = None,
) -> BCTrainSummary:
    """Train Actor (masked CE) + Dual-Head Critic (MC return MSE) on filtered BC shards."""
    device, rank, world_size, use_ddp = _resolve_device_and_ddp(cfg.device)
    seed = cfg.seed + rank * 1_000
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")

    bf16_active = bool(cfg.use_bf16 and device.type == "cuda" and torch.cuda.is_bf16_supported())

    base_shards = [load_bc_shard(d) for d in cfg.data_dirs]
    human_shards = [load_bc_shard(d) for d in cfg.human_data_dirs]
    all_shards = [*base_shards, *human_shards]

    vis_str = str(base_shards[0].meta.get("visibility", "full"))
    loadout_str = str(base_shards[0].meta.get("loadout_preset", "meta_v3_1"))
    resolved_mode = mode_cfg or ModeConfig(
        game_version=str(base_shards[0].meta.get("game_version", "act3autochess@V3_1")),
        teammate_visibility=TeammateVisibility(vis_str),
        loadout_preset=loadout_str,
    )

    train_pair_chunks: list[NDArray[np.int64]] = []
    val_pair_chunks: list[NDArray[np.int64]] = []
    for s_idx, sh in enumerate(all_shards):
        n = sh.num_samples
        n_val = max(1, int(n * cfg.val_frac)) if n >= 20 else 0
        n_train = n - n_val
        is_human = s_idx >= len(base_shards)
        repeat = max(1, cfg.human_repeat) if is_human else 1

        if n_train > 0:
            tr = np.empty((n_train, 2), dtype=np.int64)
            tr[:, 0] = s_idx
            tr[:, 1] = np.arange(n_train, dtype=np.int64)
            for _ in range(repeat):
                train_pair_chunks.append(tr)
        if n_val > 0:
            va = np.empty((n_val, 2), dtype=np.int64)
            va[:, 0] = s_idx
            va[:, 1] = np.arange(n_train, n, dtype=np.int64)
            val_pair_chunks.append(va)

    train_pairs = np.concatenate(train_pair_chunks, axis=0)
    val_pairs = (
        np.concatenate(val_pair_chunks, axis=0)
        if val_pair_chunks
        else np.empty((0, 2), dtype=np.int64)
    )

    if cfg.resume_from is not None and cfg.resume_from.exists():
        base_model = load_policy_from_checkpoint(cfg.resume_from, device)
        base_model.grad_checkpointing = cfg.grad_checkpointing
    elif cfg.model_preset and cfg.model_preset != "custom":
        base_model = StrongholdEntityPolicy(
            preset=cfg.model_preset,
            grad_checkpointing=cfg.grad_checkpointing,
        ).to(device)
    else:
        base_model = StrongholdEntityPolicy(
            d_model=cfg.d_model,
            nhead=cfg.nhead,
            num_layers=cfg.num_layers,
            grad_checkpointing=cfg.grad_checkpointing,
        ).to(device)

    train_module: nn.Module = base_model
    if cfg.compile_model and device.type == "cuda" and hasattr(torch, "compile"):
        train_module = torch.compile(base_model, dynamic=True)  # type: ignore[assignment]

    model: nn.Module = (
        DistributedDataParallel(
            train_module,
            device_ids=[device.index] if device.type == "cuda" else None,
            find_unused_parameters=base_model.num_experts > 1,
        )
        if use_ddp
        else train_module
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.learning_rate,
        eps=1e-5,
        weight_decay=cfg.weight_decay,
        fused=device.type == "cuda",
    )

    writer: Any = None
    if rank == 0 and cfg.tb_log_dir is not None:
        with contextlib.suppress(ImportError):
            from torch.utils.tensorboard import SummaryWriter

            cfg.tb_log_dir.mkdir(parents=True, exist_ok=True)
            writer = SummaryWriter(log_dir=str(cfg.tb_log_dir))

    def _autocast() -> Any:
        if bf16_active:
            return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        return contextlib.nullcontext()

    n_train_total = int(train_pairs.shape[0])
    n_val_total = int(val_pairs.shape[0])
    # Equal per-rank step count across DDP ranks
    per_rank_train = n_train_total // world_size
    steps_per_epoch = max(1, math.ceil(per_rank_train / cfg.batch_size))
    total_opt_steps = max(1, cfg.epochs * steps_per_epoch)
    warmup_steps = max(1, int(total_opt_steps * cfg.warmup_frac))

    best_val_ce = float("inf")
    best_val_top1 = 0.0
    best_val_top3 = 0.0
    best_val_vf = 0.0
    best_ckpt: Path | None = None
    latest_ckpt: Path | None = None
    opt_step = 0
    started = time.perf_counter()

    try:
        for epoch in range(1, cfg.epochs + 1):
            # Deterministic epoch permutation shared across ranks, then sharded by rank
            ep_rng = np.random.default_rng(cfg.seed + epoch * 9_973)
            perm = ep_rng.permutation(n_train_total)
            rank_perm = perm[rank : per_rank_train * world_size : world_size]

            model.train()
            tr_ce_sum = torch.zeros((), device=device, dtype=torch.float32)
            tr_vf_sum = torch.zeros((), device=device, dtype=torch.float32)
            tr_top1_sum = torch.zeros((), device=device, dtype=torch.float32)
            tr_cnt = 0

            for start in range(0, len(rank_perm), cfg.batch_size):
                opt_step += 1
                if opt_step <= warmup_steps:
                    lr_now = cfg.learning_rate * (opt_step / warmup_steps)
                else:
                    frac = (opt_step - warmup_steps) / max(1, total_opt_steps - warmup_steps)
                    cos_w = 0.5 * (1.0 + math.cos(math.pi * min(1.0, frac)))
                    lr_now = cfg.learning_rate * (
                        cfg.min_lr_ratio + (1.0 - cfg.min_lr_ratio) * cos_w
                    )
                optimizer.param_groups[0]["lr"] = lr_now

                mb_idx = rank_perm[start : start + cfg.batch_size]
                obs_u8, act_np, rc_np, rk_np = _gather_multi_shard(all_shards, train_pairs[mb_idx])
                obs_t = unpack_obs_binary_batch(obs_u8, device)
                act_t = torch.from_numpy(act_np).to(device, non_blocking=device.type == "cuda")
                rc_t = torch.from_numpy(rc_np).to(device, non_blocking=device.type == "cuda")
                rk_t = torch.from_numpy(rk_np).to(device, non_blocking=device.type == "cuda")

                with _autocast():
                    masked_logits, v_coop, v_comp, moe_aux = model(obs_t, detailed=True)
                    log_probs = fn.log_softmax(masked_logits.float(), dim=-1)
                    nll = -log_probs.gather(-1, act_t.unsqueeze(-1)).squeeze(-1)
                    if cfg.label_smoothing > 0.0:
                        legal = obs_t["action_mask"] > 0
                        legal_cnt = legal.float().sum(dim=-1).clamp(min=1.0)
                        smooth_loss = -log_probs.masked_fill(~legal, 0.0).sum(dim=-1) / legal_cnt
                        ce_loss = (
                            (1.0 - cfg.label_smoothing) * nll + cfg.label_smoothing * smooth_loss
                        ).mean()
                    else:
                        ce_loss = nll.mean()
                    vf_loss = 0.5 * (
                        fn.mse_loss(v_coop.float(), rc_t) + fn.mse_loss(v_comp.float(), rk_t)
                    )
                    loss = ce_loss + cfg.vf_coef * vf_loss + cfg.moe_aux_coef * moe_aux

                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
                optimizer.step()

                with torch.no_grad():
                    bsz = int(act_t.shape[0])
                    tr_ce_sum += ce_loss.detach() * bsz
                    tr_vf_sum += vf_loss.detach() * bsz
                    tr_top1_sum += (masked_logits.argmax(dim=-1) == act_t).float().sum()
                    tr_cnt += bsz

            # Validation pass (run on rank 0 or sharded across ranks)
            base_model.eval()
            va_ce_sum = torch.zeros((), device=device, dtype=torch.float32)
            va_vf_sum = torch.zeros((), device=device, dtype=torch.float32)
            va_top1_sum = torch.zeros((), device=device, dtype=torch.float32)
            va_top3_sum = torch.zeros((), device=device, dtype=torch.float32)
            va_ent_sum = torch.zeros((), device=device, dtype=torch.float32)
            va_cnt = 0

            with torch.inference_mode():
                val_slice = val_pairs[rank::world_size] if n_val_total > 0 else val_pairs
                for start in range(0, len(val_slice), cfg.batch_size):
                    obs_u8, act_np, rc_np, rk_np = _gather_multi_shard(
                        all_shards, val_slice[start : start + cfg.batch_size]
                    )
                    obs_t = unpack_obs_binary_batch(obs_u8, device)
                    act_t = torch.from_numpy(act_np).to(device, non_blocking=device.type == "cuda")
                    rc_t = torch.from_numpy(rc_np).to(device, non_blocking=device.type == "cuda")
                    rk_t = torch.from_numpy(rk_np).to(device, non_blocking=device.type == "cuda")
                    with _autocast():
                        masked_logits, v_coop, v_comp, _ = base_model.forward_detailed(obs_t)
                    ce = fn.cross_entropy(masked_logits.float(), act_t, reduction="sum")
                    vf = 0.5 * (
                        fn.mse_loss(v_coop.float(), rc_t, reduction="sum")
                        + fn.mse_loss(v_comp.float(), rk_t, reduction="sum")
                    )
                    top1 = (masked_logits.argmax(dim=-1) == act_t).float().sum()
                    top3_idx = masked_logits.topk(k=min(3, NUM_RICH_ACTIONS), dim=-1).indices
                    top3 = (top3_idx == act_t.unsqueeze(-1)).any(dim=-1).float().sum()
                    dist_val = Categorical(logits=masked_logits.float(), validate_args=False)
                    ent = dist_val.entropy().sum()  # type: ignore[no-untyped-call]
                    va_ce_sum += ce
                    va_vf_sum += vf
                    va_top1_sum += top1
                    va_top3_sum += top3
                    va_ent_sum += ent
                    va_cnt += int(act_t.shape[0])

            stats_t = torch.stack(
                [
                    tr_ce_sum,
                    tr_vf_sum,
                    tr_top1_sum,
                    torch.tensor(float(tr_cnt), device=device),
                    va_ce_sum,
                    va_vf_sum,
                    va_top1_sum,
                    va_top3_sum,
                    va_ent_sum,
                    torch.tensor(float(va_cnt), device=device),
                ]
            )
            if use_ddp and dist.is_initialized():
                dist.all_reduce(stats_t, op=dist.ReduceOp.SUM)
            s_host = stats_t.cpu().tolist()
            tr_n = max(1.0, float(s_host[3]))
            va_n = max(1.0, float(s_host[9]))
            tr_ce = float(s_host[0]) / tr_n
            tr_vf = float(s_host[1]) / tr_n
            tr_acc = 100.0 * float(s_host[2]) / tr_n
            va_ce = float(s_host[4]) / va_n if s_host[9] > 0 else tr_ce
            va_vf = float(s_host[5]) / va_n if s_host[9] > 0 else tr_vf
            va_top1 = 100.0 * float(s_host[6]) / va_n if s_host[9] > 0 else tr_acc
            va_top3 = 100.0 * float(s_host[7]) / va_n if s_host[9] > 0 else tr_acc
            va_ent = float(s_host[8]) / va_n if s_host[9] > 0 else 0.0

            if rank == 0:
                dt = time.perf_counter() - started
                print(
                    f"[bc epoch {epoch}/{cfg.epochs}] lr={lr_now:.2e} t={dt:.1f}s | "
                    f"tr_ce={tr_ce:.4f} tr_acc={tr_acc:.1f}% tr_vf={tr_vf:.4f} | "
                    f"val_ce={va_ce:.4f} val_top1={va_top1:.1f}% val_top3={va_top3:.1f}% "
                    f"val_vf={va_vf:.4f} val_ent={va_ent:.3f}",
                    flush=True,
                )
                if writer is not None:
                    writer.add_scalar("bc/train_ce", tr_ce, epoch)
                    writer.add_scalar("bc/train_acc_pct", tr_acc, epoch)
                    writer.add_scalar("bc/train_vf_mse", tr_vf, epoch)
                    writer.add_scalar("bc/val_ce", va_ce, epoch)
                    writer.add_scalar("bc/val_top1_pct", va_top1, epoch)
                    writer.add_scalar("bc/val_top3_pct", va_top3, epoch)
                    writer.add_scalar("bc/val_vf_mse", va_vf, epoch)
                    writer.add_scalar("bc/val_entropy", va_ent, epoch)
                    writer.add_scalar("bc/lr", lr_now, epoch)

                if va_ce < best_val_ce:
                    best_val_ce = va_ce
                    best_val_top1 = va_top1
                    best_val_top3 = va_top3
                    best_val_vf = va_vf
                    best_ckpt = cfg.out_dir / "bc_best.pt"
                    _save_bc_checkpoint(best_ckpt, base_model, cfg, resolved_mode, opt_step)

        if rank == 0:
            latest_ckpt = cfg.out_dir / "bc_latest.pt"
            _save_bc_checkpoint(latest_ckpt, base_model, cfg, resolved_mode, opt_step)
    finally:
        if writer is not None:
            writer.close()
        if use_ddp and dist.is_initialized():
            dist.destroy_process_group()

    _ = rng
    return BCTrainSummary(
        total_train_samples=n_train_total,
        total_val_samples=n_val_total,
        epochs=cfg.epochs,
        best_val_ce=best_val_ce if math.isfinite(best_val_ce) else 0.0,
        best_val_top1=best_val_top1,
        best_val_top3=best_val_top3,
        best_val_vf_mse=best_val_vf,
        elapsed_s=max(1e-6, time.perf_counter() - started),
        best_checkpoint=best_ckpt,
        latest_checkpoint=latest_ckpt,
    )


def main_bc(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="ash-bc",
        description="Pure-GPU DDP Behavioral Cloning + Dual-Head Critic pretraining.",
    )
    parser.add_argument("--data-dir", type=Path, action="append", required=True)
    parser.add_argument("--human-data-dir", type=Path, action="append", default=[])
    parser.add_argument("--human-repeat", type=int, default=8)
    parser.add_argument("--out-dir", type=Path, default=Path("runs/bc_v3_1"))
    parser.add_argument(
        "--model-preset",
        default="large_120m",
        choices=[*sorted(MODEL_PRESETS.keys()), "custom"],
    )
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--nhead", type=int, default=4)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=0.02)
    parser.add_argument("--label-smoothing", type=float, default=0.02)
    parser.add_argument("--vf-coef", type=float, default=0.25)
    parser.add_argument("--val-frac", type=float, default=0.05)
    parser.add_argument("--no-bf16", action="store_true")
    parser.add_argument("--grad-checkpoint", action="store_true")
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--tb-dir", type=Path, default=None)
    args = parser.parse_args(argv)

    summary = train_bc(
        BCTrainConfig(
            data_dirs=tuple(args.data_dir),
            human_data_dirs=tuple(args.human_data_dir),
            human_repeat=args.human_repeat,
            out_dir=args.out_dir,
            model_preset=args.model_preset,
            d_model=args.d_model,
            nhead=args.nhead,
            num_layers=args.num_layers,
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.lr,
            weight_decay=args.weight_decay,
            label_smoothing=args.label_smoothing,
            vf_coef=args.vf_coef,
            val_frac=args.val_frac,
            use_bf16=not args.no_bf16,
            grad_checkpointing=args.grad_checkpoint,
            compile_model=args.compile,
            resume_from=args.resume,
            seed=args.seed,
            device=args.device,
            tb_log_dir=args.tb_dir,
        )
    )
    print(f"BC training complete: {summary}")


if __name__ == "__main__":
    main_bc()
