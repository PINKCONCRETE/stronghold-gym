"""Canonical v2 Full-Information Observation & 107-Action Pointer Space for Stronghold RL."""

from __future__ import annotations

from dataclasses import dataclass

# Fixed entity token counts (total sequence length = 1 + 26 + 5 + 23 + 64 + 3 = 122 tokens)
NUM_BOND_SLOTS = 26
NUM_SHOP_SLOTS = 5
NUM_BENCH_SLOTS = 10
NUM_BOARD_SLOTS = 8
NUM_EQUIP_ROW_SLOTS = 5
NUM_UNIT_SLOTS = NUM_BENCH_SLOTS + NUM_BOARD_SLOTS + NUM_EQUIP_ROW_SLOTS  # 23
NUM_CHOICE_SLOTS = 64  # Covers ALL 61 Regulation bands without truncation!
NUM_TEAMMATE_SLOTS = 3
NUM_LAYOUT_VARIANTS = 4

# Continuous feature dimensions per token family
GLOBAL_DIM = 64
BOND_FEAT_DIM = 18
SHOP_FEAT_DIM = 28
UNIT_FEAT_DIM = 36
CHOICE_FEAT_DIM = 24
TEAMMATE_FEAT_DIM = 24

# Stable semantic ID vocabulary size (0 = pad/empty, 1 = <UNK>, 2..2047 = hashed entity IDs)
ENTITY_VOCAB_SIZE = 2048
NUM_GLOBAL_IDS = 4  # [stage_id, boss_id, band_id, command_id]

# Canonical 107-action layout shared between Node IPC bridge, Gymnasium/PettingZoo envs, and PPO:
#   0..4    : buy shop slot 0..4             (Pointer -> shop_tokens[0..4])
#   5       : refresh shop                   (Global head)
#   6       : upgrade shop level             (Global head)
#   7       : toggle shop freeze             (Global head)
#   8..17   : sell/destroy bench slot 0..9   (Pointer -> unit_tokens[0..9])
#   18..25  : sell board slot 0..7           (Pointer -> unit_tokens[10..17])
#   26..30  : destroy equip row slot 0..4    (Pointer -> unit_tokens[18..22])
#   31      : use Regulation command         (Global head)
#   32      : auto-equip items onto carriers (Global head)
#   33..36  : arrange layout variant 0..3    (Global head)
#   37..41  : explicitly deploy bench 0..4   (Pointer -> unit_tokens[0..4])
#   42      : ready / start combat           (Global head)
#   43..106 : pick choice/option 0..63       (Pointer -> choice_tokens[0..63])
ACTION_BUY_BASE = 0
ACTION_REFRESH = 5
ACTION_UPGRADE = 6
ACTION_FREEZE = 7
ACTION_SELL_BENCH_BASE = 8
ACTION_SELL_BOARD_BASE = 18
ACTION_DESTROY_EQUIP_BASE = 26
ACTION_USE_COMMAND = 31
ACTION_AUTO_EQUIP = 32
ACTION_LAYOUT_BASE = 33
ACTION_DEPLOY_BENCH_BASE = 37
ACTION_END_PREP_READY = 42
ACTION_PICK_OPTION_BASE = 43
NUM_RICH_ACTIONS = 107


@dataclass(frozen=True)
class ActionIndexSpec:
    """Human-readable label for a rich discrete action ID."""

    action_id: int
    name: str


def describe_rich_action(action_id: int) -> str:
    """Return a concise readable label for diagnostics and replay logs."""
    if 0 <= action_id < 5:
        return f"buy_slot_{action_id}"
    if action_id == ACTION_REFRESH:
        return "refresh_shop"
    if action_id == ACTION_UPGRADE:
        return "upgrade_shop"
    if action_id == ACTION_FREEZE:
        return "toggle_freeze"
    if 8 <= action_id < 18:
        return f"sell_bench_{action_id - ACTION_SELL_BENCH_BASE}"
    if 18 <= action_id < 26:
        return f"sell_board_{action_id - ACTION_SELL_BOARD_BASE}"
    if 26 <= action_id < 31:
        return f"destroy_equip_{action_id - ACTION_DESTROY_EQUIP_BASE}"
    if action_id == ACTION_USE_COMMAND:
        return "use_command"
    if action_id == ACTION_AUTO_EQUIP:
        return "auto_equip"
    if 33 <= action_id < 37:
        return f"layout_variant_{action_id - ACTION_LAYOUT_BASE}"
    if 37 <= action_id < 42:
        return f"deploy_bench_{action_id - ACTION_DEPLOY_BENCH_BASE}"
    if action_id == ACTION_END_PREP_READY:
        return "ready_start_battle"
    if 43 <= action_id < NUM_RICH_ACTIONS:
        return f"pick_option_{action_id - ACTION_PICK_OPTION_BASE}"
    return f"unknown_{action_id}"
