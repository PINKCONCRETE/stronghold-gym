"""Arknights targeting and aggro priority reference engine."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class TargetCandidate:
    """Enemy candidate currently inside an operator's attack range."""

    enemy_id: str
    remaining_path_distance: float
    is_blocked_by_self: bool = False
    is_flying: bool = False
    is_invisible: bool = False
    taunt_level: int = 0
    defense: int = 0
    max_hp: int = 1
    current_hp: int = 1


@dataclass(frozen=True)
class UnitTargetingProfile:
    """Operator targeting capabilities and tie-break behavior."""

    can_hit_air: bool = False
    prioritize_air: bool = False
    reveals_invisible: bool = False
    prefer_lowest_def: bool = False


def select_target(
    candidates: Sequence[TargetCandidate],
    profile: UnitTargetingProfile,
) -> TargetCandidate | None:
    """Select the primary target using Arknights deterministic priority rules.

    Priority order:
      1. Filter out invisible targets (unless revealed) and air targets (if ground-only).
      2. Taunt level (higher wins).
      3. Blocked by self (for melee blockers).
      4. Anti-air priority (if operator prioritizes aerial units).
      5. Optional trait preference (e.g., lowest defense) or shortest remaining path to blue box.
    """
    valid = [
        c
        for c in candidates
        if (not c.is_invisible or profile.reveals_invisible)
        and (not c.is_flying or profile.can_hit_air)
    ]
    if not valid:
        return None

    def _sort_key(c: TargetCandidate) -> tuple[int, int, int, float, float, str]:
        air_prio = 0 if (profile.prioritize_air and c.is_flying) else 1
        trait_score = float(c.defense) if profile.prefer_lowest_def else c.remaining_path_distance
        return (
            -c.taunt_level,
            0 if c.is_blocked_by_self else 1,
            air_prio,
            trait_score,
            c.remaining_path_distance,
            c.enemy_id,
        )

    return min(valid, key=_sort_key)


def select_aggro_operator(deployed_order: Sequence[tuple[str, int, int]]) -> str | None:
    """Select enemy target among in-range operators using taunt then last-deployed order.

    Each tuple is ``(operator_instance_id, taunt_level, deploy_order_index)``.
    """
    if not deployed_order:
        return None
    chosen = max(deployed_order, key=lambda item: (item[1], item[2]))
    return chosen[0]
