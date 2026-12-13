"""Neural Battle Surrogate (Stronghold Protocol "Bob's Buddy" & Dyna RL World Model).

Predicts full battle outcomes from a pre-battle tactical snapshot — 36-tile battlefield grid
(special tiles, active devices, enemy routes, Boss zones, ally coverage), 12 deployed units
with exact ``(row, col, dir)`` and up to 4 item IDs, 26 bonds with layers, and 16 enemy wave
groups — in ~0.2-0.4 ms per 512-battle GPU batch.

Outputs:
  - Full 31-bin categorical LP-loss distribution (``0..29, 30+``) -> exact ``P(perfect)``,
    ``E[lp_loss]``, ``P90(lp_loss)``, and predictive entropy (uncertainty).
  - Direct clean-hold probability, ``log1p(leaked_count)``, ``kill_ratio``.
  - Heteroscedastic Boss damage mean & log-variance (``log1p(boss_damage)``).
  - Battle duration, bond layer gains, and combat bounty coins.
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

from ash_core.actions import ENTITY_VOCAB_SIZE
from ash_core.shard_metadata import SURROGATE_ENCODING, check_shard_encoding
from ash_core.surrogate_schema import (
    PERTURB_NAMES,
    SURROGATE_BIN_BYTES,
    SURROGATE_BOND_FEAT_DIM,
    SURROGATE_GLOBAL_DIM,
    SURROGATE_LP_BINS,
    SURROGATE_META_DIM,
    SURROGATE_NUM_BONDS,
    SURROGATE_NUM_GLOBAL_IDS,
    SURROGATE_NUM_TILES,
    SURROGATE_NUM_UNITS,
    SURROGATE_TARGET_DIM,
    SURROGATE_TILE_FEAT_DIM,
    SURROGATE_UNIT_FEAT_DIM,
    SURROGATE_WAVE_FEAT_DIM,
    unpack_surrogate_binary_batch,
)
from ash_rl.models import (
    FlashEntityBlock,
    RMSNorm,
    load_checkpoint_payload,
    portable_cfg_dict,
)
from ash_rl.ppo import _resolve_device_and_ddp


@dataclass(frozen=True)
class SurrogatePreset:
    """Architecture sizing preset for ``BattleSurrogateNet``."""

    name: str
    d_model: int
    nhead: int
    num_layers: int
    dim_feedforward: int
    id_emb_dim: int = 32


SURROGATE_PRESETS: dict[str, SurrogatePreset] = {
    "tiny_1m": SurrogatePreset("tiny_1m", d_model=128, nhead=4, num_layers=3, dim_feedforward=256),
    "fast_8m": SurrogatePreset(
        "fast_8m", d_model=256, nhead=8, num_layers=6, dim_feedforward=688, id_emb_dim=48
    ),
    "accurate_35m": SurrogatePreset(
        "accurate_35m", d_model=512, nhead=8, num_layers=10, dim_feedforward=1376, id_emb_dim=64
    ),
}


class BattleSurrogateNet(nn.Module):
    """Pre-LN RMSNorm + SwiGLU + FlashAttention Entity Transformer for Battle Prediction."""

    _lp_bins: torch.Tensor

    def __init__(
        self,
        preset: str | None = "fast_8m",
        *,
        d_model: int = 256,
        nhead: int = 8,
        num_layers: int = 6,
        dim_feedforward: int | None = None,
        id_emb_dim: int = 48,
    ) -> None:
        super().__init__()
        if preset is not None and preset in SURROGATE_PRESETS:
            spec = SURROGATE_PRESETS[preset]
            d_model = spec.d_model
            nhead = spec.nhead
            num_layers = spec.num_layers
            dim_feedforward = spec.dim_feedforward
            id_emb_dim = spec.id_emb_dim
            self.preset_name = spec.name
        else:
            self.preset_name = preset or "custom"
            if dim_feedforward is None:
                dim_feedforward = int(round((8 * d_model / 3) / 64) * 64)

        self.d_model = d_model
        self.nhead = nhead
        self.num_layers = num_layers
        self.dim_feedforward = dim_feedforward
        self.id_emb_dim = id_emb_dim

        self.entity_emb = nn.Embedding(ENTITY_VOCAB_SIZE, id_emb_dim, padding_idx=0)
        self.type_emb = nn.Embedding(5, d_model)  # 0=global, 1=tile, 2=unit, 3=bond, 4=wave
        self.tile_pos_emb = nn.Parameter(torch.randn(1, SURROGATE_NUM_TILES, d_model) * 0.02)

        self.global_proj = nn.Sequential(
            nn.Linear(SURROGATE_GLOBAL_DIM + SURROGATE_NUM_GLOBAL_IDS * id_emb_dim, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )
        self.tile_proj = nn.Linear(SURROGATE_TILE_FEAT_DIM + id_emb_dim, d_model)
        # Board unit concatenates continuous features + unit ID emb + summed 4-item ID emb
        self.unit_proj = nn.Linear(SURROGATE_UNIT_FEAT_DIM + 2 * id_emb_dim, d_model)
        self.bond_proj = nn.Linear(SURROGATE_BOND_FEAT_DIM + id_emb_dim, d_model)
        self.wave_proj = nn.Linear(SURROGATE_WAVE_FEAT_DIM + id_emb_dim, d_model)

        self.blocks = nn.ModuleList(
            [
                FlashEntityBlock(
                    d_model=d_model,
                    nhead=nhead,
                    ffn_dim=dim_feedforward,
                    num_experts=0,
                )
                for _ in range(num_layers)
            ]
        )
        self.final_norm = RMSNorm(d_model)

        self.readout_trunk = nn.Sequential(
            nn.Linear(d_model * 4, d_model * 2),
            nn.SiLU(),
            RMSNorm(d_model * 2),
            nn.Linear(d_model * 2, d_model),
            nn.SiLU(),
        )

        # Multi-head battle outcome predictors
        self.lp_dist_head = nn.Linear(d_model, SURROGATE_LP_BINS)
        self.scalar_head = nn.Linear(d_model, 8)
        # scalar_head indices:
        #   0: perfect_logit
        #   1: leaked_log (softplus)
        #   2: kill_ratio_logit (sigmoid)
        #   3: boss_log_dmg (softplus)
        #   4: boss_log_var (clamped [-4, 4])
        #   5: duration_norm (softplus)
        #   6: layer_gain_norm (softplus)
        #   7: coins_norm (softplus)

        self.register_buffer(
            "_lp_bins",
            torch.arange(SURROGATE_LP_BINS, dtype=torch.float32),
            persistent=False,
        )

    def arch_config(self) -> dict[str, Any]:
        return {
            "preset": self.preset_name,
            "d_model": self.d_model,
            "nhead": self.nhead,
            "num_layers": self.num_layers,
            "dim_feedforward": self.dim_feedforward,
            "id_emb_dim": self.id_emb_dim,
        }

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    @staticmethod
    def _masked_mean(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        w = mask.to(dtype=x.dtype).unsqueeze(-1)
        return (x * w).sum(dim=1) / w.sum(dim=1).clamp_min(1.0)

    def forward(self, obs: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        bsz = obs["global_vec"].shape[0]
        device = obs["global_vec"].device

        g_id_emb = self.entity_emb(obs["global_ids"]).reshape(bsz, -1)
        g_tok = self.global_proj(torch.cat([obs["global_vec"], g_id_emb], dim=-1)).unsqueeze(1)
        g_tok = g_tok + self.type_emb(torch.zeros((1, 1), dtype=torch.long, device=device))

        t_id_emb = self.entity_emb(obs["tile_ids"])
        t_tok = self.tile_proj(torch.cat([obs["tile_tokens"], t_id_emb], dim=-1))
        t_tok = t_tok + self.tile_pos_emb + self.type_emb(
            torch.ones((1, 1), dtype=torch.long, device=device)
        )

        u_id_emb = self.entity_emb(obs["board_ids"])
        # Sum embeddings of up to 4 equipped items (padding_idx=0 contributes 0)
        u_item_emb = self.entity_emb(obs["board_item_ids"]).sum(dim=2)
        u_tok = self.unit_proj(torch.cat([obs["board_tokens"], u_id_emb, u_item_emb], dim=-1))
        u_tok = u_tok + self.type_emb(torch.full((1, 1), 2, dtype=torch.long, device=device))

        b_id_emb = self.entity_emb(obs["bond_ids"])
        b_tok = self.bond_proj(torch.cat([obs["bond_tokens"], b_id_emb], dim=-1))
        b_tok = b_tok + self.type_emb(torch.full((1, 1), 3, dtype=torch.long, device=device))

        w_id_emb = self.entity_emb(obs["wave_ids"])
        w_tok = self.wave_proj(torch.cat([obs["wave_tokens"], w_id_emb], dim=-1))
        w_tok = w_tok + self.type_emb(torch.full((1, 1), 4, dtype=torch.long, device=device))

        seq = torch.cat([g_tok, t_tok, u_tok, b_tok, w_tok], dim=1)  # (B, 91, D)
        ones_gt = torch.ones((bsz, 1 + SURROGATE_NUM_TILES), dtype=torch.bool, device=device)
        valid_mask = torch.cat(
            [
                ones_gt,
                obs["board_mask"] > 0,
                obs["bond_mask"] > 0,
                obs["wave_mask"] > 0,
            ],
            dim=1,
        )

        attn_mask = valid_mask[:, None, None, :]
        x = seq
        for blk in self.blocks:
            x, _ = blk(x, attn_mask)
        x = self.final_norm(x)

        o_tile = 1
        o_unit = o_tile + SURROGATE_NUM_TILES
        o_bond = o_unit + SURROGATE_NUM_UNITS
        o_wave = o_bond + SURROGATE_NUM_BONDS

        h_global = x[:, 0]
        h_tile = x[:, o_tile:o_unit].mean(dim=1)
        h_unit = self._masked_mean(x[:, o_unit:o_bond], obs["board_mask"] > 0)
        h_wave = self._masked_mean(x[:, o_wave:], obs["wave_mask"] > 0)

        h = self.readout_trunk(torch.cat([h_global, h_tile, h_unit, h_wave], dim=-1))
        lp_logits = self.lp_dist_head(h).float()
        sc = self.scalar_head(h).float()

        lp_probs = fn.softmax(lp_logits, dim=-1)
        bins = self._lp_bins.to(dtype=lp_probs.dtype)
        exp_lp = (lp_probs * bins).sum(dim=-1)
        lp_entropy = -(lp_probs * lp_probs.clamp_min(1e-8).log()).sum(dim=-1)

        return {
            "lp_logits": lp_logits,
            "lp_probs": lp_probs,
            "exp_lp_loss": exp_lp,
            "lp_entropy": lp_entropy,
            "perfect_logit": sc[:, 0],
            "leaked_log": fn.softplus(sc[:, 1]),
            "kill_ratio": torch.sigmoid(sc[:, 2]),
            "boss_log_dmg": fn.softplus(sc[:, 3]),
            "boss_log_var": torch.clamp(sc[:, 4], -4.0, 4.0),
            "duration_norm": fn.softplus(sc[:, 5]),
            "layer_gain_norm": fn.softplus(sc[:, 6]),
            "coins_norm": fn.softplus(sc[:, 7]),
        }


def compute_surrogate_loss(
    pred: dict[str, torch.Tensor],
    targets: torch.Tensor,
    is_boss: torch.Tensor,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Multi-head calibrated loss over LP distribution, clean-hold, Boss dmg, and economy."""
    lp_true = targets[:, 0]
    lp_cls = lp_true.round().long().clamp(0, SURROGATE_LP_BINS - 1)
    leaked_log_true = torch.log1p(targets[:, 1].clamp_min(0.0))
    perfect_true = targets[:, 2]
    kill_true = targets[:, 3].clamp(0.0, 1.0)
    boss_log_true = targets[:, 4]
    dur_true = targets[:, 5]
    layer_true = targets[:, 6]
    coins_true = targets[:, 7]

    loss_lp_ce = fn.cross_entropy(pred["lp_logits"], lp_cls)
    loss_lp_reg = fn.smooth_l1_loss(pred["exp_lp_loss"], lp_true.clamp(0.0, 30.0), beta=1.0)
    loss_perf = fn.binary_cross_entropy_with_logits(pred["perfect_logit"], perfect_true)
    loss_leak = fn.smooth_l1_loss(pred["leaked_log"], leaked_log_true, beta=0.5)
    loss_kill = fn.mse_loss(pred["kill_ratio"], kill_true)
    loss_dur = fn.smooth_l1_loss(pred["duration_norm"], dur_true, beta=0.2)
    loss_layer = fn.smooth_l1_loss(pred["layer_gain_norm"], layer_true, beta=0.2)
    loss_coins = fn.smooth_l1_loss(pred["coins_norm"], coins_true, beta=0.2)

    boss_mask = is_boss > 0.5
    if bool(boss_mask.any()):
        b_err = pred["boss_log_dmg"][boss_mask] - boss_log_true[boss_mask]
        b_lv = pred["boss_log_var"][boss_mask]
        nll = 0.5 * (torch.exp(-b_lv) * (b_err**2) + b_lv).mean()
        huber = fn.smooth_l1_loss(
            pred["boss_log_dmg"][boss_mask], boss_log_true[boss_mask], beta=0.5
        )
        loss_boss = 0.5 * nll + 1.5 * huber
    else:
        loss_boss = pred["boss_log_dmg"].sum() * 0.0

    total = (
        1.0 * loss_lp_ce
        + 0.5 * loss_lp_reg
        + 0.6 * loss_perf
        + 0.4 * loss_leak
        + 0.3 * loss_kill
        + 1.2 * loss_boss
        + 0.15 * loss_dur
        + 0.20 * loss_layer
        + 0.15 * loss_coins
    )
    return total, {
        "total": total.detach(),
        "lp_ce": loss_lp_ce.detach(),
        "lp_reg": loss_lp_reg.detach(),
        "perf": loss_perf.detach(),
        "boss": loss_boss.detach(),
    }


@dataclass(frozen=True)
class SurrogateTrainConfig:
    """Hyperparameters for pure-GPU DDP Battle Surrogate training."""

    data_dirs: tuple[Path, ...]
    checkpoint_dir: Path
    preset: str = "accurate_35m"
    epochs: int = 30
    batch_size: int = 1024
    learning_rate: float = 4e-4
    min_lr_ratio: float = 0.05
    weight_decay: float = 0.02
    val_frac: float = 0.10
    use_bf16: bool = True
    compile_model: bool = False
    resume_from: Path | None = None
    seed: int = 42
    device: str = "auto"
    allow_legacy_encoding: bool = False


@dataclass(frozen=True)
class SurrogateEvalMetrics:
    """Validation metrics including paired counterfactual placement sensitivity."""

    val_loss: float
    clean_lp_mae: float
    clean_lp_rmse: float
    clean_perfect_acc: float
    clean_perfect_brier: float
    pert_lp_mae: float
    boss_log_mae: float
    boss_r2: float
    paired_delta_corr: float
    paired_delta_dir_acc: float
    paired_by_kind: dict[str, dict[str, float]]
    batch512_ms: float
    battles_per_sec: float


@dataclass(frozen=True)
class SurrogateTrainSummary:
    """Summary returned after Battle Surrogate training finishes."""

    total_samples: int
    train_samples: int
    val_samples: int
    epochs: int
    best_epoch: int
    best_metrics: SurrogateEvalMetrics
    checkpoint_path: Path | None
    elapsed_s: float


def _load_surrogate_shards(
    data_dirs: tuple[Path, ...], *, allow_legacy: bool = False,
) -> tuple[NDArray[np.uint8], NDArray[np.float32], NDArray[np.int32]]:
    obs_list: list[NDArray[np.uint8]] = []
    tgt_list: list[NDArray[np.float32]] = []
    meta_list: list[NDArray[np.int32]] = []
    pair_offset = 0
    for d in data_dirs:
        check_shard_encoding(d, SURROGATE_ENCODING, allow_legacy=allow_legacy)
        obs_p = d / "obs_bin.u8"
        tgt_p = d / "targets.f32"
        meta_p = d / "meta.i32"
        n = obs_p.stat().st_size // SURROGATE_BIN_BYTES
        if n <= 0:
            continue
        obs_mm = np.memmap(obs_p, dtype=np.uint8, mode="r", shape=(n, SURROGATE_BIN_BYTES))
        tgt_mm = np.memmap(tgt_p, dtype=np.float32, mode="r", shape=(n, SURROGATE_TARGET_DIM))
        meta_mm = np.memmap(meta_p, dtype=np.int32, mode="r", shape=(n, SURROGATE_META_DIM))
        obs_list.append(np.asarray(obs_mm))
        tgt_list.append(np.asarray(tgt_mm))
        meta_cp = np.asarray(meta_mm).copy()
        meta_cp[:, 3] = meta_cp[:, 3] + np.int32(pair_offset)
        pair_offset += int(meta_cp[:, 3].max()) + 1 if n > 0 else 0
        meta_list.append(meta_cp)

    if not obs_list:
        msg = f"No surrogate shard samples found in {data_dirs}"
        raise RuntimeError(msg)
    if len(obs_list) == 1:
        return obs_list[0], tgt_list[0], meta_list[0]
    return (
        np.concatenate(obs_list, axis=0),
        np.concatenate(tgt_list, axis=0),
        np.concatenate(meta_list, axis=0),
    )


def _paired_group_split(
    pair_ids: NDArray[np.int32],
    val_frac: float,
    seed: int,
) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """Split indices by pair_id so clean + counterfactual pairs never leak across train/val."""
    uniq = np.unique(pair_ids)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(uniq)
    n_val_groups = max(1, round(len(uniq) * val_frac)) if len(uniq) > 1 else 0
    val_groups = set(perm[:n_val_groups].tolist())
    is_val = np.isin(pair_ids, list(val_groups))
    val_idx = np.nonzero(is_val)[0].astype(np.int64)
    tr_idx = np.nonzero(~is_val)[0].astype(np.int64)
    if len(tr_idx) == 0:
        return val_idx, val_idx
    if len(val_idx) == 0:
        return tr_idx, tr_idx[: max(1, min(64, len(tr_idx)))]
    return tr_idx, val_idx


@torch.no_grad()
def evaluate_surrogate(
    model: BattleSurrogateNet,
    obs_raw: NDArray[np.uint8],
    targets: NDArray[np.float32],
    meta: NDArray[np.int32],
    indices: NDArray[np.int64],
    device: torch.device,
    *,
    batch_size: int = 1024,
    bf16_active: bool = True,
    benchmark_latency: bool = False,
) -> SurrogateEvalMetrics:
    """Compute LP accuracy, Boss R^2, paired placement sensitivity, and GPU latency."""
    model.eval()
    n = len(indices)
    pred_lp = np.zeros(n, dtype=np.float32)
    pred_perf = np.zeros(n, dtype=np.float32)
    pred_boss = np.zeros(n, dtype=np.float32)
    loss_sum = 0.0
    ctx = (
        torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        if bf16_active
        else contextlib.nullcontext()
    )

    for start in range(0, n, batch_size):
        end = min(n, start + batch_size)
        idx = indices[start:end]
        obs_t = unpack_surrogate_binary_batch(obs_raw[idx], device)
        tgt_t = torch.from_numpy(targets[idx]).to(device, non_blocking=device.type == "cuda")
        boss_t = torch.from_numpy((meta[idx, 2] > 0).astype(np.float32)).to(
            device, non_blocking=device.type == "cuda"
        )
        with ctx:
            out = model(obs_t)
            loss_t, _ = compute_surrogate_loss(out, tgt_t, boss_t)
        loss_sum += float(loss_t.item()) * (end - start)
        pred_lp[start:end] = out["exp_lp_loss"].cpu().numpy()
        pred_perf[start:end] = torch.sigmoid(out["perfect_logit"]).cpu().numpy()
        pred_boss[start:end] = out["boss_log_dmg"].cpu().numpy()

    sub_t = targets[indices]
    sub_m = meta[indices]
    pkind = sub_m[:, 0]
    is_clean = pkind == 0
    is_pert = pkind > 0
    is_boss = sub_m[:, 2] == 1

    lp_true = np.clip(sub_t[:, 0], 0.0, 30.0)
    perf_true = sub_t[:, 2]
    boss_true = sub_t[:, 4]

    if is_clean.any():
        c_err = pred_lp[is_clean] - lp_true[is_clean]
        clean_lp_mae = float(np.mean(np.abs(c_err)))
        clean_lp_rmse = float(np.sqrt(np.mean(c_err**2)))
        clean_perf_acc = float(
            np.mean((pred_perf[is_clean] >= 0.5) == (perf_true[is_clean] >= 0.5))
        )
        clean_perf_brier = float(np.mean((pred_perf[is_clean] - perf_true[is_clean]) ** 2))
    else:
        clean_lp_mae = clean_lp_rmse = clean_perf_acc = clean_perf_brier = 0.0

    pert_lp_mae = (
        float(np.mean(np.abs(pred_lp[is_pert] - lp_true[is_pert]))) if is_pert.any() else 0.0
    )

    if is_boss.any():
        b_p = pred_boss[is_boss]
        b_y = boss_true[is_boss]
        boss_log_mae = float(np.mean(np.abs(b_p - b_y)))
        ss_res = float(np.sum((b_p - b_y) ** 2))
        ss_tot = float(np.sum((b_y - float(np.mean(b_y))) ** 2))
        boss_r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-6 else 0.0
    else:
        boss_log_mae = boss_r2 = 0.0

    # Paired counterfactual sensitivity: match perturbed rows to clean row sharing pair_id
    clean_by_pair: dict[int, int] = {}
    for pos in range(n):
        if pkind[pos] == 0:
            clean_by_pair[int(sub_m[pos, 3])] = pos

    all_true_d: list[float] = []
    all_pred_d: list[float] = []
    by_kind_true: dict[int, list[float]] = {k: [] for k in range(1, 6)}
    by_kind_pred: dict[int, list[float]] = {k: [] for k in range(1, 6)}
    for pos in range(n):
        k_id = int(pkind[pos])
        if k_id <= 0:
            continue
        c_pos = clean_by_pair.get(int(sub_m[pos, 3]))
        if c_pos is None:
            continue
        td = float(lp_true[pos] - lp_true[c_pos])
        pd = float(pred_lp[pos] - pred_lp[c_pos])
        all_true_d.append(td)
        all_pred_d.append(pd)
        if k_id in by_kind_true:
            by_kind_true[k_id].append(td)
            by_kind_pred[k_id].append(pd)

    def _corr_and_dir(td_list: list[float], pd_list: list[float]) -> tuple[float, float]:
        if len(td_list) < 2:
            return 0.0, 0.0
        t_arr = np.asarray(td_list, dtype=np.float64)
        p_arr = np.asarray(pd_list, dtype=np.float64)
        t_std = float(np.std(t_arr))
        p_std = float(np.std(p_arr))
        corr = float(np.corrcoef(t_arr, p_arr)[0, 1]) if t_std > 1e-6 and p_std > 1e-6 else 0.0
        sig_mask = np.abs(t_arr) >= 1.0
        if sig_mask.any():
            dir_acc = float(np.mean(np.sign(p_arr[sig_mask]) == np.sign(t_arr[sig_mask])))
        else:
            dir_acc = 0.0
        return corr, dir_acc

    paired_corr, paired_dir = _corr_and_dir(all_true_d, all_pred_d)
    paired_by_kind: dict[str, dict[str, float]] = {}
    for k_id in range(1, 6):
        tl = by_kind_true[k_id]
        pl = by_kind_pred[k_id]
        if tl:
            ck, dk = _corr_and_dir(tl, pl)
            paired_by_kind[PERTURB_NAMES[k_id]] = {
                "n": float(len(tl)),
                "true_delta_lp": float(np.mean(tl)),
                "pred_delta_lp": float(np.mean(pl)),
                "corr": ck,
                "dir_acc": dk,
            }

    batch512_ms = 0.0
    battles_per_sec = 0.0
    if benchmark_latency and n > 0:
        b_n = min(512, n)
        bench_idx = indices[:b_n]
        bench_obs = unpack_surrogate_binary_batch(obs_raw[bench_idx], device)
        for _ in range(3):
            with ctx:
                _ = model(bench_obs)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        iters = 20
        for _ in range(iters):
            with ctx:
                _ = model(bench_obs)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        dt = max(1e-6, (time.perf_counter() - t0) / iters)
        batch512_ms = dt * 1000.0 * (512.0 / b_n)
        battles_per_sec = b_n / dt

    return SurrogateEvalMetrics(
        val_loss=loss_sum / max(1, n),
        clean_lp_mae=clean_lp_mae,
        clean_lp_rmse=clean_lp_rmse,
        clean_perfect_acc=clean_perf_acc,
        clean_perfect_brier=clean_perf_brier,
        pert_lp_mae=pert_lp_mae,
        boss_log_mae=boss_log_mae,
        boss_r2=boss_r2,
        paired_delta_corr=paired_corr,
        paired_delta_dir_acc=paired_dir,
        paired_by_kind=paired_by_kind,
        batch512_ms=batch512_ms,
        battles_per_sec=battles_per_sec,
    )


def _save_surrogate_checkpoint(
    path: Path,
    model: BattleSurrogateNet,
    cfg: SurrogateTrainConfig,
    epoch: int,
    metrics: SurrogateEvalMetrics,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "arch_cfg": model.arch_config(),
            "surrogate_cfg": portable_cfg_dict(cfg),
            "epoch": epoch,
            "val_metrics": {
                "val_loss": metrics.val_loss,
                "clean_lp_mae": metrics.clean_lp_mae,
                "clean_lp_rmse": metrics.clean_lp_rmse,
                "clean_perfect_acc": metrics.clean_perfect_acc,
                "pert_lp_mae": metrics.pert_lp_mae,
                "boss_log_mae": metrics.boss_log_mae,
                "boss_r2": metrics.boss_r2,
                "paired_delta_corr": metrics.paired_delta_corr,
                "paired_delta_dir_acc": metrics.paired_delta_dir_acc,
            },
        },
        path,
    )


def load_surrogate_from_checkpoint(
    checkpoint_path: Any,
    device: torch.device,
) -> BattleSurrogateNet:
    """Reconstruct ``BattleSurrogateNet`` from a saved checkpoint across Linux/Windows."""
    payload = load_checkpoint_payload(checkpoint_path, device)
    arch = payload.get("arch_cfg") or {}
    model = BattleSurrogateNet(
        preset=arch.get("preset"),
        d_model=int(arch.get("d_model", 256)),
        nhead=int(arch.get("nhead", 8)),
        num_layers=int(arch.get("num_layers", 6)),
        dim_feedforward=arch.get("dim_feedforward"),
        id_emb_dim=int(arch.get("id_emb_dim", 48)),
    ).to(device)
    model.load_state_dict(payload["model_state_dict"])
    return model


@dataclass(frozen=True)
class SurrogatePrediction:
    """Structured "Bob's Buddy" battle prediction for a batch of pre-battle snapshots."""

    p_perfect: NDArray[np.float32]
    expected_lp_loss: NDArray[np.float32]
    p90_lp_loss: NDArray[np.float32]
    lp_entropy: NDArray[np.float32]
    expected_boss_damage: NDArray[np.float32]
    expected_duration_s: NDArray[np.float32]
    expected_layer_gain: NDArray[np.float32]
    expected_coins: NDArray[np.float32]


class BattleSurrogatePredictor:
    """Fast GPU/CPU inference wrapper for live prediction plugins and Dyna RL."""

    def __init__(
        self,
        checkpoint_path: Path,
        device: str | torch.device = "auto",
        *,
        use_bf16: bool = True,
    ) -> None:
        if isinstance(device, str):
            self.device = (
                torch.device("cuda")
                if device == "auto" and torch.cuda.is_available()
                else torch.device("cpu" if device == "auto" else device)
            )
        else:
            self.device = device
        self.bf16 = bool(
            use_bf16 and self.device.type == "cuda" and torch.cuda.is_bf16_supported()
        )
        self.model = load_surrogate_from_checkpoint(checkpoint_path, self.device)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def predict_batch(self, raw_batch: NDArray[np.uint8]) -> SurrogatePrediction:
        """Predict battle outcomes for ``(B, SURROGATE_BIN_BYTES)`` snapshots."""
        obs_t = unpack_surrogate_binary_batch(raw_batch, self.device)
        ctx = (
            torch.autocast(device_type="cuda", dtype=torch.bfloat16)
            if self.bf16
            else contextlib.nullcontext()
        )
        with ctx:
            out = self.model(obs_t)

        probs = out["lp_probs"].cpu().numpy().astype(np.float32)
        cdf = np.cumsum(probs, axis=-1)
        p90 = np.argmax(cdf >= 0.90, axis=-1).astype(np.float32)
        p_perf = (
            0.5 * probs[:, 0] + 0.5 * torch.sigmoid(out["perfect_logit"]).cpu().numpy()
        ).astype(np.float32)
        boss_dmg = np.expm1(np.clip(out["boss_log_dmg"].cpu().numpy(), 0.0, 17.5)).astype(
            np.float32
        )

        return SurrogatePrediction(
            p_perfect=p_perf,
            expected_lp_loss=out["exp_lp_loss"].cpu().numpy().astype(np.float32),
            p90_lp_loss=p90,
            lp_entropy=out["lp_entropy"].cpu().numpy().astype(np.float32),
            expected_boss_damage=boss_dmg,
            expected_duration_s=(out["duration_norm"].cpu().numpy() * 120.0).astype(np.float32),
            expected_layer_gain=(out["layer_gain_norm"].cpu().numpy() * 20.0).astype(np.float32),
            expected_coins=(out["coins_norm"].cpu().numpy() * 10.0).astype(np.float32),
        )


def train_battle_surrogate(cfg: SurrogateTrainConfig) -> SurrogateTrainSummary:
    """Train ``BattleSurrogateNet`` on 1..N GPUs with BF16, torch.compile, and paired validation."""
    device, rank, world_size, use_ddp = _resolve_device_and_ddp(cfg.device)
    torch.manual_seed(cfg.seed + rank * 1009)
    np.random.seed(cfg.seed + rank * 1009)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")

    bf16_active = bool(cfg.use_bf16 and device.type == "cuda" and torch.cuda.is_bf16_supported())
    obs_raw, targets, meta = _load_surrogate_shards(
        cfg.data_dirs, allow_legacy=cfg.allow_legacy_encoding
    )
    tr_idx, val_idx = _paired_group_split(meta[:, 3], cfg.val_frac, cfg.seed)

    if cfg.resume_from is not None and cfg.resume_from.exists():
        base_model = load_surrogate_from_checkpoint(cfg.resume_from, device)
    else:
        base_model = BattleSurrogateNet(preset=cfg.preset).to(device)
    train_module: nn.Module = base_model
    if cfg.compile_model and device.type == "cuda" and hasattr(torch, "compile"):
        train_module = torch.compile(base_model, dynamic=True)  # type: ignore[assignment]
    model: nn.Module = (
        DistributedDataParallel(
            train_module,
            device_ids=[device.index] if device.type == "cuda" else None,
        )
        if use_ddp
        else train_module
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.learning_rate,
        weight_decay=cfg.weight_decay,
        fused=device.type == "cuda",
    )

    started = time.perf_counter()
    best_val_loss = float("inf")
    best_epoch = 0
    best_metrics = SurrogateEvalMetrics(
        val_loss=float("inf"),
        clean_lp_mae=0.0,
        clean_lp_rmse=0.0,
        clean_perfect_acc=0.0,
        clean_perfect_brier=0.0,
        pert_lp_mae=0.0,
        boss_log_mae=0.0,
        boss_r2=0.0,
        paired_delta_corr=0.0,
        paired_delta_dir_acc=0.0,
        paired_by_kind={},
        batch512_ms=0.0,
        battles_per_sec=0.0,
    )
    ckpt_path: Path | None = None

    if rank == 0:
        print(
            f"[surrogate-train] preset={cfg.preset} params={base_model.param_count():,} "
            f"world={world_size} bf16={bf16_active} compile={cfg.compile_model} "
            f"total={len(obs_raw):,} train={len(tr_idx):,} val={len(val_idx):,}",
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
            # Evenly shard across DDP ranks with identical step count per rank
            usable = (len(perm) // (cfg.batch_size * world_size)) * (cfg.batch_size * world_size)
            rank_idx = perm[rank::world_size] if usable == 0 else perm[:usable][rank::world_size]

            # Warmup (1 epoch) + cosine LR decay
            if epoch == 1 and cfg.epochs > 2:
                lr_now = cfg.learning_rate * 0.5
            else:
                prog = (epoch - 1) / max(1, cfg.epochs - 1)
                cos = 0.5 * (1.0 + math.cos(math.pi * prog))
                lr_now = cfg.learning_rate * (
                    cfg.min_lr_ratio + (1.0 - cfg.min_lr_ratio) * cos
                )
            optimizer.param_groups[0]["lr"] = lr_now

            model.train()
            tr_loss_sum = 0.0
            tr_steps = 0
            for start in range(0, len(rank_idx), cfg.batch_size):
                batch_ids = rank_idx[start : start + cfg.batch_size]
                if len(batch_ids) == 0:
                    continue
                obs_t = unpack_surrogate_binary_batch(obs_raw[batch_ids], device)
                tgt_t = torch.from_numpy(targets[batch_ids]).to(
                    device, non_blocking=device.type == "cuda"
                )
                boss_t = torch.from_numpy((meta[batch_ids, 2] > 0).astype(np.float32)).to(
                    device, non_blocking=device.type == "cuda"
                )
                with ctx_fn():
                    out = model(obs_t)
                    loss, _ = compute_surrogate_loss(out, tgt_t, boss_t)

                optimizer.zero_grad(set_to_none=True)
                loss.backward()  # type: ignore[no-untyped-call]
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                tr_loss_sum += float(loss.item())
                tr_steps += 1

            if rank == 0:
                is_last = epoch == cfg.epochs
                metrics = evaluate_surrogate(
                    base_model,
                    obs_raw,
                    targets,
                    meta,
                    val_idx,
                    device,
                    batch_size=max(cfg.batch_size, 1024),
                    bf16_active=bf16_active,
                    benchmark_latency=is_last,
                )
                ep_s = time.perf_counter() - t_ep
                tr_loss = tr_loss_sum / max(1, tr_steps)
                perf_pct = metrics.clean_perfect_acc * 100.0
                dir_pct = metrics.paired_delta_dir_acc * 100.0
                print(
                    f"[surrogate ep {epoch:02d}/{cfg.epochs}] lr={lr_now:.2e} "
                    f"tr={tr_loss:.4f} val={metrics.val_loss:.4f} | "
                    f"clean_mae={metrics.clean_lp_mae:.3f} perf={perf_pct:.1f}% | "
                    f"pert_mae={metrics.pert_lp_mae:.3f} "
                    f"pair_r={metrics.paired_delta_corr:.3f} dir={dir_pct:.1f}% | "
                    f"boss_r2={metrics.boss_r2:.3f} lmae={metrics.boss_log_mae:.3f} ({ep_s:.1f}s)",
                    flush=True,
                )
                if metrics.val_loss < best_val_loss:
                    best_val_loss = metrics.val_loss
                    best_epoch = epoch
                    best_metrics = metrics
                    ckpt_path = cfg.checkpoint_dir / "surrogate_best.pt"
                    _save_surrogate_checkpoint(ckpt_path, base_model, cfg, epoch, metrics)

            if use_ddp and dist.is_initialized():
                dist.barrier()

        if rank == 0:
            latest_path = cfg.checkpoint_dir / "surrogate_latest.pt"
            final_metrics = evaluate_surrogate(
                base_model,
                obs_raw,
                targets,
                meta,
                val_idx,
                device,
                batch_size=max(cfg.batch_size, 1024),
                bf16_active=bf16_active,
                benchmark_latency=True,
            )
            _save_surrogate_checkpoint(latest_path, base_model, cfg, cfg.epochs, final_metrics)
            if ckpt_path is not None and ckpt_path.exists():
                best_net = load_surrogate_from_checkpoint(ckpt_path, device)
                best_metrics = evaluate_surrogate(
                    best_net,
                    obs_raw,
                    targets,
                    meta,
                    val_idx,
                    device,
                    batch_size=max(cfg.batch_size, 1024),
                    bf16_active=bf16_active,
                    benchmark_latency=True,
                )
            report = {
                "preset": cfg.preset,
                "params": base_model.param_count(),
                "total_samples": len(obs_raw),
                "train_samples": len(tr_idx),
                "val_samples": len(val_idx),
                "best_epoch": best_epoch,
                "best_val_loss": best_metrics.val_loss,
                "clean_lp_mae": best_metrics.clean_lp_mae,
                "clean_lp_rmse": best_metrics.clean_lp_rmse,
                "clean_perfect_acc": best_metrics.clean_perfect_acc,
                "clean_perfect_brier": best_metrics.clean_perfect_brier,
                "pert_lp_mae": best_metrics.pert_lp_mae,
                "boss_log_mae": best_metrics.boss_log_mae,
                "boss_r2": best_metrics.boss_r2,
                "paired_delta_corr": best_metrics.paired_delta_corr,
                "paired_delta_dir_acc": best_metrics.paired_delta_dir_acc,
                "paired_by_kind": best_metrics.paired_by_kind,
                "batch512_ms": best_metrics.batch512_ms,
                "battles_per_sec": best_metrics.battles_per_sec,
            }
            (cfg.checkpoint_dir / "surrogate_eval.json").write_text(
                json.dumps(report, indent=2), encoding="utf-8"
            )
            bps = best_metrics.battles_per_sec
            print(
                f"[surrogate-done] best_ep={best_epoch} mae={best_metrics.clean_lp_mae:.3f} "
                f"perf={best_metrics.clean_perfect_acc * 100:.1f}% "
                f"pair_r={best_metrics.paired_delta_corr:.3f} "
                f"boss_r2={best_metrics.boss_r2:.3f} "
                f"b512={best_metrics.batch512_ms:.2f}ms ({bps:,.0f} battles/s)",
                flush=True,
            )
    finally:
        if use_ddp and dist.is_initialized():
            dist.destroy_process_group()

    return SurrogateTrainSummary(
        total_samples=len(obs_raw),
        train_samples=len(tr_idx),
        val_samples=len(val_idx),
        epochs=cfg.epochs,
        best_epoch=best_epoch,
        best_metrics=best_metrics,
        checkpoint_path=ckpt_path,
        elapsed_s=max(1e-6, time.perf_counter() - started),
    )


def main_surrogate_train(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="ash-surrogate-train",
        description="Pure-GPU DDP trainer for the Neural Battle Surrogate (v4).",
    )
    parser.add_argument("--allow-legacy-encoding", action="store_true")
    parser.add_argument("--data-dir", type=Path, nargs="+", required=True)
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument(
        "--preset",
        default="accurate_35m",
        choices=sorted(SURROGATE_PRESETS.keys()),
    )
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--lr", type=float, default=4e-4)
    parser.add_argument("--val-frac", type=float, default=0.10)
    parser.add_argument("--no-bf16", action="store_true")
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args(argv)

    summary = train_battle_surrogate(
        SurrogateTrainConfig(
            data_dirs=tuple(args.data_dir),
            allow_legacy_encoding=args.allow_legacy_encoding,
            checkpoint_dir=args.checkpoint_dir,
            preset=args.preset,
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.lr,
            val_frac=args.val_frac,
            use_bf16=not args.no_bf16,
            compile_model=args.compile,
            resume_from=args.resume,
            seed=args.seed,
            device=args.device,
        )
    )
    print(f"Battle Surrogate training complete: {summary}")


@dataclass
class _SurrogateReq:
    raw_batch: NDArray[np.uint8]
    event: threading.Event
    results: list[dict[str, float]] | None = None
    error: Exception | None = None


class SurrogateInferenceServer:
    """Thread-safe coalescing GPU batch inference server for ``DynaBattle`` workers.

    Gathers ``need_surrogate`` battle requests across all N Node worker threads within
    ``coalesce_ms`` and evaluates them in a single BF16 GPU forward pass (~98k battles/s
    for ``fast_8m`` on B20Z), sampling LP loss from the calibrated 31-bin categorical head.
    """

    def __init__(
        self,
        checkpoint_path: Path | None = None,
        *,
        model: BattleSurrogateNet | None = None,
        device: torch.device | None = None,
        use_bf16: bool = True,
        stochastic_lp: bool = True,
        pessimism_beta: float = 0.12,
        coalesce_ms: float = 0.5,
        max_batch: int = 256,
        seed: int = 1337,
    ) -> None:
        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.device = device
        self.bf16 = bool(
            use_bf16 and device.type == "cuda" and torch.cuda.is_bf16_supported()
        )
        if model is not None:
            self.model = model.to(device)
        elif checkpoint_path is not None:
            self.model = load_surrogate_from_checkpoint(checkpoint_path, device)
        else:
            msg = "Either checkpoint_path or model must be provided to SurrogateInferenceServer."
            raise ValueError(msg)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

        self._lock = threading.Lock()
        self._stream = (
            torch.cuda.Stream(device=device) if device.type == "cuda" else None  # type: ignore[no-untyped-call]
        )
        self._stochastic_lp = stochastic_lp
        self._pessimism_beta = max(0.0, float(pessimism_beta))
        bins = np.arange(SURROGATE_LP_BINS, dtype=np.float32)
        self._tilt_weights = np.exp(np.minimum(self._pessimism_beta * bins, 2.0)).astype(
            np.float32
        )
        self._coalesce_s = max(0.0, coalesce_ms / 1000.0)
        self._max_batch = max(1, max_batch)
        self._rng = np.random.default_rng(seed)
        self._q: queue.Queue[_SurrogateReq | None] = queue.Queue()
        self._closed = False
        self.total_battles_served = 0
        self.total_batches_served = 0
        self._thread = threading.Thread(
            target=self._serve_loop, name="surrogate-gpu-server", daemon=True
        )
        self._thread.start()

    def reload_state_dict(self, state_dict: dict[str, torch.Tensor]) -> None:
        """Hot-swap updated weights after online Dyna fine-tuning."""
        with self._lock:
            self.model.load_state_dict(state_dict)
            self.model.eval()

    def predict(self, raw_batch: NDArray[np.uint8]) -> list[dict[str, float]]:
        """Submit ``(K, SURROGATE_BIN_BYTES)`` battles and block until GPU batch completes."""
        req = _SurrogateReq(raw_batch=raw_batch, event=threading.Event())
        self._q.put(req)
        req.event.wait()
        if req.error is not None:
            raise req.error
        assert req.results is not None
        return req.results

    def _run_batch(self, reqs: list[_SurrogateReq]) -> None:
        chunks = [r.raw_batch for r in reqs]
        counts = [int(c.shape[0]) for c in chunks]
        merged = chunks[0] if len(chunks) == 1 else np.concatenate(chunks, axis=0)
        n_total = int(merged.shape[0])

        try:
            with self._lock, torch.no_grad():
                stream_ctx = (
                    torch.cuda.stream(self._stream)
                    if self._stream is not None
                    else contextlib.nullcontext()
                )
                amp_ctx = (
                    torch.autocast(device_type="cuda", dtype=torch.bfloat16)
                    if self.bf16
                    else contextlib.nullcontext()
                )
                with stream_ctx, amp_ctx:
                    obs_t = unpack_surrogate_binary_batch(merged, self.device)
                    out = self.model(obs_t)
                if self._stream is not None:
                    self._stream.synchronize()

                probs = out["lp_probs"].cpu().numpy()
                exp_lp = out["exp_lp_loss"].cpu().numpy()
                kill_r = out["kill_ratio"].cpu().numpy()
                dur_s = out["duration_norm"].cpu().numpy() * 120.0
                lay_g = out["layer_gain_norm"].cpu().numpy() * 20.0
                coins = out["coins_norm"].cpu().numpy() * 10.0

            if self._pessimism_beta > 0.0:
                # Upper-tail exponential tilting: p'_k ∝ p_k * exp(min(beta*k, 2.0)).
                # Penalizes uncertain/OOD layouts (~mu + beta*sigma^2) while keeping clean holds.
                tilted = probs * self._tilt_weights[None, :]
                denom = np.maximum(tilted.sum(axis=-1, keepdims=True), 1e-8)
                probs_use = tilted / denom
            else:
                probs_use = probs

            if self._stochastic_lp:
                cdf = np.cumsum(probs_use, axis=-1)
                cdf[:, -1] = 1.0
                u = self._rng.random((n_total, 1), dtype=np.float32)
                lp_vals = np.argmax(cdf >= u, axis=-1).astype(np.float32)
            else:
                bins = np.arange(probs_use.shape[-1], dtype=np.float32)
                lp_vals = (
                    np.rint((probs_use * bins[None, :]).sum(axis=-1)).astype(np.float32)
                    if self._pessimism_beta > 0.0
                    else np.rint(exp_lp).astype(np.float32)
                )

            self.total_battles_served += n_total
            self.total_batches_served += 1

            off = 0
            for req, cnt in zip(reqs, counts, strict=True):
                res_list: list[dict[str, float]] = []
                for i in range(off, off + cnt):
                    lp = float(lp_vals[i])
                    res_list.append(
                        {
                            "lp_loss": lp,
                            "perfect": 1.0 if lp < 0.5 else 0.0,
                            "kill_ratio": float(kill_r[i]),
                            "duration_s": float(dur_s[i]),
                            "layer_gain": float(lay_g[i]),
                            "coins": float(coins[i]),
                        }
                    )
                off += cnt
                req.results = res_list
                req.event.set()
        except Exception as exc:  # pragma: no cover - error propagation
            for req in reqs:
                req.error = exc
                req.event.set()

    def _serve_loop(self) -> None:
        while True:
            first = self._q.get()
            if first is None:
                break
            batch: list[_SurrogateReq] = [first]
            total = int(first.raw_batch.shape[0])
            deadline = time.perf_counter() + self._coalesce_s
            while total < self._max_batch:
                rem = deadline - time.perf_counter()
                if rem <= 0.0:
                    break
                try:
                    nxt = self._q.get(timeout=rem)
                except queue.Empty:
                    break
                if nxt is None:
                    self._run_batch(batch)
                    return
                batch.append(nxt)
                total += int(nxt.raw_batch.shape[0])
            self._run_batch(batch)

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self._q.put(None)
            self._thread.join(timeout=5.0)


if __name__ == "__main__":
    main_surrogate_train()
