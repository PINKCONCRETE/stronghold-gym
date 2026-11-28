"""Tests for 30/20 FPS tick math, Arknights targeting priority, and Ultimate/Alliance env."""

from __future__ import annotations

import random

import pytest

from ash_core.config import DifficultyMode, MatchFormat, ModeConfig, TickRateConfig
from ash_core.schema import ActionKind
from ash_sim.env import StrongholdSingleSeatEnv
from ash_sim.targeting import (
    TargetCandidate,
    UnitTargetingProfile,
    select_aggro_operator,
    select_target,
)
from ash_sim.tick_scheduler import TickScheduler


def test_tick_scheduler_normal_30fps_and_boss_20fps() -> None:
    sched = TickScheduler(TickRateConfig(normal_fps=30, boss_fps=20))
    assert sched.effective_fps(is_boss_phase=False) == 30
    assert sched.effective_fps(is_boss_phase=True) == 20
    assert sched.attack_interval_frames(1.0, aspd_bonus=0.0, is_boss_phase=False) == 30
    assert sched.attack_interval_frames(1.0, aspd_bonus=0.0, is_boss_phase=True) == 20
    # 50 ASPD -> 1.0 / 1.5 = 0.6667s -> 20 frames at 30 FPS
    assert sched.attack_interval_frames(1.0, aspd_bonus=50.0, is_boss_phase=False) == 20
    assert sched.is_targeting_scan_tick(0) is True
    assert sched.is_targeting_scan_tick(2) is False
    assert sched.is_targeting_scan_tick(3) is True

    jitter_sched = TickScheduler(
        TickRateConfig(
            normal_fps=30,
            boss_fps=20,
            enable_boss_frame_drop_jitter=True,
            jitter_min_fps=15,
        )
    )
    rng = random.Random(42)
    samples = {jitter_sched.effective_fps(is_boss_phase=True, rng=rng) for _ in range(30)}
    assert min(samples) >= 15
    assert max(samples) <= 20


def test_targeting_priority_and_last_deployed_aggro() -> None:
    candidates = (
        TargetCandidate("air_fast", remaining_path_distance=2.0, is_flying=True),
        TargetCandidate("stealth_near", remaining_path_distance=1.0, is_invisible=True),
        TargetCandidate("ground_far", remaining_path_distance=8.0, is_blocked_by_self=True),
        TargetCandidate("ground_mid", remaining_path_distance=4.0),
        TargetCandidate("taunter", remaining_path_distance=10.0, taunt_level=1),
    )
    # Taunt outranks blocked and path distance
    chosen = select_target(candidates, UnitTargetingProfile(can_hit_air=False))
    assert chosen is not None
    assert chosen.enemy_id == "taunter"

    # Without taunt, blocked ground target wins for melee unit
    chosen_no_taunt = select_target(candidates[:-1], UnitTargetingProfile(can_hit_air=False))
    assert chosen_no_taunt is not None
    assert chosen_no_taunt.enemy_id == "ground_far"

    # Anti-air sniper skips stealth, prioritizes air over unblocked ground
    chosen_aa = select_target(
        (candidates[0], candidates[1], candidates[3]),
        UnitTargetingProfile(can_hit_air=True, prioritize_air=True),
    )
    assert chosen_aa is not None
    assert chosen_aa.enemy_id == "air_fast"

    # Enemy aggro follows taunt > last-deployed order
    assert select_aggro_operator([("op_1", 0, 1), ("op_2", 0, 5), ("op_3", 0, 3)]) == "op_2"
    assert select_aggro_operator([("op_1", 1, 1), ("op_2", 0, 5)]) == "op_1"


def test_ultimate_mode_speed_scaling_and_action_mask_enforcement() -> None:
    mode = ModeConfig(
        difficulty=DifficultyMode.ULTIMATE,
        match_format=MatchFormat.ALLIANCE,
        num_seats=4,
    )
    assert mode.enemy_speed_multiplier(1) == 1.0
    assert mode.enemy_speed_multiplier(2) == 1.0
    assert mode.enemy_speed_multiplier(3) == pytest.approx(1.15)
    assert mode.coop_defense_grants_bond_stacks is False
    assert mode.merge_team_hp_on_final_boss is True

    env = StrongholdSingleSeatEnv(mode=mode)
    obs, _ = env.reset(seed=7)
    assert obs["gold"][0] == 10

    illegal_idx = list(ActionKind).index(ActionKind.BUY_SLOT)
    with pytest.raises(ValueError, match="Illegal action"):
        env.step(illegal_idx)

    start_idx = list(ActionKind).index(ActionKind.START_BATTLE)
    terminated = False
    for _ in range(mode.total_rounds + 1):
        obs, _, terminated, _, _ = env.step(start_idx)
        if terminated:
            break
    assert terminated is True
    env.close()
