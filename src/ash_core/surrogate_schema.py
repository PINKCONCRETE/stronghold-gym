"""Canonical fixed-layout binary schema for the Neural Battle Surrogate (v4).

Captures the full pre-battle tactical snapshot — 36-tile battlefield geometry with
special tile/device effects and enemy routes, 12 deployed units/summons with exact
``(row, col, dir)`` and up to 4 item IDs, 26 bonds with layers, and 16 wave enemy groups —
in a compact 9,790-byte zero-copy frame shared between Node.js and PyTorch.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING:
    import torch

SURROGATE_GLOBAL_DIM = 32
SURROGATE_NUM_GLOBAL_IDS = 4  # [stage_id, boss_id, band_id, wave_id]

SURROGATE_NUM_TILES = 36  # Fixed 4x9 own deploy field (rows 9..12, cols 2..10)
SURROGATE_TILE_FEAT_DIM = 28

SURROGATE_NUM_UNITS = 12  # Up to 8 operators + 4 summons/tokens on field
SURROGATE_UNIT_FEAT_DIM = 44
SURROGATE_MAX_UNIT_ITEMS = 4  # Supports 4-slot carriers like Eunectes (band_mech)

SURROGATE_NUM_BONDS = 26
SURROGATE_BOND_FEAT_DIM = 18

SURROGATE_NUM_WAVES = 16
SURROGATE_WAVE_FEAT_DIM = 16

SURROGATE_LP_BINS = 31  # Categorical LP-loss bins: 0, 1, ..., 29, 30+
SURROGATE_TARGET_DIM = 8
# Targets layout (float32):
#   0: lp_loss (counted leaks capped by lpCapPerRound, >= 0)
#   1: leaked_count (raw counted leaks, >= 0)
#   2: perfect (1.0 if counted_leaks == 0 else 0.0)
#   3: kill_ratio (killed / max(1, total))
#   4: log_boss_damage (log1p(bossDamage))
#   5: duration_norm (battle duration in game seconds / 120.0)
#   6: layer_gain_norm (sum of bond layerGains / 20.0)
#   7: coins_norm (combat bounty coins / 10.0)

SURROGATE_META_DIM = 4
# Meta layout (int32):
#   0: perturb_kind (0=clean, 1=flip_dirs, 2=shift_tiles, 3=drop_units,
#                    4=strip_items, 5=random_layout)
#   1: round_index
#   2: is_boss_round (0 or 1)
#   3: pair_id (shared across clean + its counterfactual perturbations in one episode/round)

PERTURB_NAMES: dict[int, str] = {
    0: "clean",
    1: "flip_dirs",
    2: "shift_tiles",
    3: "drop_units",
    4: "strip_items",
    5: "random_layout",
}

SURROGATE_F32_COUNT = (
    SURROGATE_GLOBAL_DIM
    + SURROGATE_NUM_TILES * SURROGATE_TILE_FEAT_DIM
    + SURROGATE_NUM_UNITS * SURROGATE_UNIT_FEAT_DIM
    + SURROGATE_NUM_BONDS * SURROGATE_BOND_FEAT_DIM
    + SURROGATE_NUM_WAVES * SURROGATE_WAVE_FEAT_DIM
)  # 2292
SURROGATE_I32_COUNT = (
    SURROGATE_NUM_GLOBAL_IDS
    + SURROGATE_NUM_TILES
    + SURROGATE_NUM_UNITS
    + SURROGATE_NUM_UNITS * SURROGATE_MAX_UNIT_ITEMS
    + SURROGATE_NUM_BONDS
    + SURROGATE_NUM_WAVES
)  # 142
SURROGATE_I8_COUNT = SURROGATE_NUM_UNITS + SURROGATE_NUM_BONDS + SURROGATE_NUM_WAVES  # 54

SURROGATE_I32_BYTE_OFF = SURROGATE_F32_COUNT * 4  # 9168
SURROGATE_I8_BYTE_OFF = SURROGATE_I32_BYTE_OFF + SURROGATE_I32_COUNT * 4  # 9736
SURROGATE_BIN_BYTES = SURROGATE_I8_BYTE_OFF + SURROGATE_I8_COUNT  # 9790


def unpack_surrogate_binary_batch(
    raw_batch: NDArray[np.uint8],
    device: torch.device,
) -> dict[str, torch.Tensor]:
    """Zero-loop unpack of ``(B, SURROGATE_BIN_BYTES)`` uint8 buffer onto ``device``."""
    import torch

    if raw_batch.ndim != 2 or int(raw_batch.shape[1]) != SURROGATE_BIN_BYTES:
        msg = f"Expected shape (B, {SURROGATE_BIN_BYTES}), got {tuple(raw_batch.shape)}"
        raise ValueError(msg)
    bsz = int(raw_batch.shape[0])

    f32 = (
        np.array(raw_batch[:, :SURROGATE_I32_BYTE_OFF], dtype=np.uint8, copy=True, order="C")
        .view("<f4")
        .reshape(bsz, SURROGATE_F32_COUNT)
    )
    ids = (
        np.array(
            raw_batch[:, SURROGATE_I32_BYTE_OFF:SURROGATE_I8_BYTE_OFF],
            dtype=np.uint8,
            copy=True,
            order="C",
        )
        .view("<i4")
        .reshape(bsz, SURROGATE_I32_COUNT)
        .astype(np.int64)
    )
    masks = (
        np.array(
            raw_batch[:, SURROGATE_I8_BYTE_OFF:SURROGATE_BIN_BYTES],
            dtype=np.uint8,
            copy=True,
            order="C",
        )
        .view(np.int8)
        .reshape(bsz, SURROGATE_I8_COUNT)
    )

    use_cuda = device.type == "cuda"
    if use_cuda:
        t_f32 = torch.from_numpy(f32).pin_memory().to(device, non_blocking=True)
        t_ids = torch.from_numpy(ids).pin_memory().to(device, non_blocking=True)
        t_msk = torch.from_numpy(masks).pin_memory().to(device, non_blocking=True)
    else:
        t_f32 = torch.from_numpy(f32).to(device)
        t_ids = torch.from_numpy(ids).to(device)
        t_msk = torch.from_numpy(masks).to(device)

    o_tile_f = SURROGATE_GLOBAL_DIM
    o_unit_f = o_tile_f + SURROGATE_NUM_TILES * SURROGATE_TILE_FEAT_DIM
    o_bond_f = o_unit_f + SURROGATE_NUM_UNITS * SURROGATE_UNIT_FEAT_DIM
    o_wave_f = o_bond_f + SURROGATE_NUM_BONDS * SURROGATE_BOND_FEAT_DIM

    o_tile_i = SURROGATE_NUM_GLOBAL_IDS
    o_unit_i = o_tile_i + SURROGATE_NUM_TILES
    o_item_i = o_unit_i + SURROGATE_NUM_UNITS
    o_bond_i = o_item_i + SURROGATE_NUM_UNITS * SURROGATE_MAX_UNIT_ITEMS
    o_wave_i = o_bond_i + SURROGATE_NUM_BONDS

    o_bond_m = SURROGATE_NUM_UNITS
    o_wave_m = o_bond_m + SURROGATE_NUM_BONDS

    return {
        "global_vec": t_f32[:, :o_tile_f],
        "tile_tokens": t_f32[:, o_tile_f:o_unit_f].view(
            bsz, SURROGATE_NUM_TILES, SURROGATE_TILE_FEAT_DIM
        ),
        "board_tokens": t_f32[:, o_unit_f:o_bond_f].view(
            bsz, SURROGATE_NUM_UNITS, SURROGATE_UNIT_FEAT_DIM
        ),
        "bond_tokens": t_f32[:, o_bond_f:o_wave_f].view(
            bsz, SURROGATE_NUM_BONDS, SURROGATE_BOND_FEAT_DIM
        ),
        "wave_tokens": t_f32[:, o_wave_f:].view(bsz, SURROGATE_NUM_WAVES, SURROGATE_WAVE_FEAT_DIM),
        "global_ids": t_ids[:, :o_tile_i],
        "tile_ids": t_ids[:, o_tile_i:o_unit_i],
        "board_ids": t_ids[:, o_unit_i:o_item_i],
        "board_item_ids": t_ids[:, o_item_i:o_bond_i].view(
            bsz, SURROGATE_NUM_UNITS, SURROGATE_MAX_UNIT_ITEMS
        ),
        "bond_ids": t_ids[:, o_bond_i:o_wave_i],
        "wave_ids": t_ids[:, o_wave_i:],
        "board_mask": t_msk[:, :o_bond_m],
        "bond_mask": t_msk[:, o_bond_m:o_wave_m],
        "wave_mask": t_msk[:, o_wave_m:],
    }
