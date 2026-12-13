"""Compact the dense actor's encoder without losing visible keys or legal action queries."""

import numpy as np
import torch
from numpy.typing import NDArray

from ash_core import tactical_schema as tac

FIXED = 1 + tac.TACTICAL_NUM_TILES
SHOP = tac.TACTICAL_NUM_BONDS
UNITS = SHOP + tac.TACTICAL_NUM_SHOP
CHOICES = UNITS + tac.TACTICAL_NUM_UNITS
MASK_WIDTH = (
    CHOICES + tac.TACTICAL_NUM_CHOICES + tac.TACTICAL_NUM_TEAMMATES + tac.TACTICAL_NUM_WAVES
)
TOKENS = FIXED + MASK_WIDTH


def _required(
    raw: NDArray[np.uint8], *, allow_empty: bool, keep_slots: bool = False
) -> NDArray[np.bool_] | None:
    batch = len(raw)
    masks = raw[:, tac.TACTICAL_I8_BYTE_OFF :].view(np.int8)
    primary = masks[:, MASK_WIDTH : MASK_WIDTH + tac.TACTICAL_NUM_PRIMARY] > 0
    empty = ~primary.any(axis=1)
    if empty.any():
        if not allow_empty:
            return None
        primary[empty] = True
    keep = masks[:, :MASK_WIDTH] > 0
    keep[:, CHOICES : CHOICES + tac.TACTICAL_NUM_CHOICES] |= primary[
        :, tac.TACTICAL_PICK_OPTION_BASE :
    ]
    if keep_slots:
        # Retain the existing dynamic PPO layout for old training runs.
        keep[:, SHOP:CHOICES] = True
        return keep
    keep[:, SHOP:UNITS] |= primary[:, : tac.TACTICAL_NUM_SHOP]
    # A masked key can still be a query used by an action head. Retain the
    # selected unit as well as every legal equipment destination in that case.
    units = keep[:, UNITS:CHOICES]
    places = tac.TACTICAL_NUM_PLACE_UNITS
    units |= primary[:, tac.TACTICAL_SELL_BENCH_BASE : tac.TACTICAL_USE_COMMAND]
    units[:, :places] |= primary[:, tac.TACTICAL_PLACE_BASE : tac.TACTICAL_RETREAT_BASE]
    units[:, tac.TACTICAL_NUM_BENCH : places] |= primary[
        :, tac.TACTICAL_RETREAT_BASE : tac.TACTICAL_READY
    ]
    equip = primary[:, tac.TACTICAL_EQUIP_BASE : tac.TACTICAL_PLACE_BASE]
    if equip.any():
        units[:, places:] |= equip
        targets = masks[:, -tac.TACTICAL_NUM_EQUIP * places :].reshape(batch, -1, places) > 0
        targets |= ~targets.any(axis=2, keepdims=True)
        units[:, :places] |= (targets & equip[:, :, None]).any(axis=1)
    return keep


def _pack(keep: NDArray[np.bool_], count: NDArray[np.int64], out: NDArray[np.int64]) -> None:
    out[:, :FIXED] = np.arange(FIXED)
    out[:, FIXED:] = TOKENS
    rows, columns = np.nonzero(keep)
    within = np.arange(len(rows)) - (count.cumsum() - count)[rows]
    out[rows, FIXED + within] = FIXED + columns


def plan_tokens(raw: NDArray[np.uint8], out: NDArray[np.int64]) -> bool:
    """Fit a whole batch in a shorter graph without ever dropping an action pointer."""
    batch, limit = out.shape
    if raw.shape != (batch, tac.TACTICAL_BIN_BYTES) or not FIXED <= limit < TOKENS:
        raise ValueError("Expected complete frames and a shorter encoder width")
    keep = _required(raw, allow_empty=False)
    if keep is None:
        return False
    count = keep.sum(axis=1, dtype=np.int64)
    if (count > limit - FIXED).any():
        return False
    _pack(keep, count, out)
    return True


class TokenPlan:
    def __init__(self, raw: NDArray[np.uint8], *, bucketed: bool = False) -> None:
        if not len(raw) or raw.shape != (len(raw), tac.TACTICAL_BIN_BYTES):
            raise ValueError("Expected complete tactical frames")
        keep = _required(raw, allow_empty=True, keep_slots=not bucketed)
        assert keep is not None
        count = keep.sum(axis=1, dtype=np.int64)
        self.count = count + FIXED
        if bucketed:
            # Pad within a minibatch without changing its order. The sentinel
            # always maps to the extra masked key, never a real game token.
            self.count = np.where(self.count <= 96, 96, np.where(self.count <= 128, 128, TOKENS))
        self.indices = np.empty((len(raw), self.count.max()), dtype=np.int64)
        _pack(keep, count, self.indices)

    def batch(self, rows: torch.Tensor, device: torch.device) -> torch.Tensor:
        ids = rows.numpy()
        return torch.from_numpy(self.indices[ids, : self.count[ids].max()]).to(device)
