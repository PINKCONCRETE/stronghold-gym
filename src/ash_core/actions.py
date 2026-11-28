"""Canonical 44-action discrete space and fixed entity-tensor dimensions for RL."""

from __future__ import annotations

from dataclasses import dataclass

NUM_SHOP_SLOTS = 5
NUM_BENCH_SLOTS = 10
NUM_BOARD_SLOTS = 8
NUM_UNIT_SLOTS = NUM_BENCH_SLOTS + NUM_BOARD_SLOTS  # 18
NUM_CHOICE_SLOTS = 6
NUM_TEAMMATE_SLOTS = 3
NUM_LAYOUT_VARIANTS = 4

GLOBAL_DIM = 32
SHOP_FEAT_DIM = 16
UNIT_FEAT_DIM = 20
CHOICE_FEAT_DIM = 12
TEAMMATE_FEAT_DIM = 10

# Canonical 44-action layout shared between Node IPC bridge, Gymnasium/PettingZoo envs, and PPO:
#   0..4   : buy shop slot 0..4
#   5      : refresh shop
#   6      : upgrade shop level
#   7      : toggle shop freeze
#   8..17  : sell/destroy bench slot 0..9
#   18..25 : sell board slot 0..7
#   26..31 : pick option 0..5 (band draft / SP 6-pick-1 / merge reward / personal choice / offer)
#   32     : use Regulation command (g.command)
#   33     : equip inventory items onto carriers
#   34..37 : arrange battlefield with layout tactic variant 0..3
#   38..42 : explicitly deploy bench slot 0..4 to best open tile
#   43     : ready / start combat
ACTION_BUY_BASE = 0
ACTION_REFRESH = 5
ACTION_UPGRADE = 6
ACTION_FREEZE = 7
ACTION_SELL_BENCH_BASE = 8
ACTION_SELL_BOARD_BASE = 18
ACTION_PICK_OPTION_BASE = 26
ACTION_USE_COMMAND = 32
ACTION_AUTO_EQUIP = 33
ACTION_LAYOUT_BASE = 34
ACTION_DEPLOY_BENCH_BASE = 38
ACTION_END_PREP_READY = 43
NUM_RICH_ACTIONS = 44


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
    if 26 <= action_id < 32:
        return f"pick_option_{action_id - ACTION_PICK_OPTION_BASE}"
    if action_id == ACTION_USE_COMMAND:
        return "use_command"
    if action_id == ACTION_AUTO_EQUIP:
        return "auto_equip"
    if 34 <= action_id < 38:
        return f"layout_variant_{action_id - ACTION_LAYOUT_BASE}"
    if 38 <= action_id < 43:
        return f"deploy_bench_{action_id - ACTION_DEPLOY_BENCH_BASE}"
    if action_id == ACTION_END_PREP_READY:
        return "ready_start_battle"
    return f"unknown_{action_id}"
