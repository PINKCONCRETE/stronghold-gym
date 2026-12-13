"""Tests for victory-gated competitive Boss DPS share rewards and version-update workflow."""

from __future__ import annotations

from pathlib import Path

import pytest

from ash_core.config import RewardConfig
from ash_core.rewards import compute_terminal_boss_rewards
from ash_data.version_workflow import (
    audit_stronghold_version,
    render_version_profile_scaffold,
)


def test_adversarial_boss_share_reward_strictly_gated_on_victory() -> None:
    """Competitive Boss DPS ranking and share bonuses are strictly zero on defeat."""
    cfg = RewardConfig()
    defeat = compute_terminal_boss_rewards(
        victory=False,
        seat_boss_damages={0: 2_500_000.0, 1: 500_000.0, 2: 200_000.0, 3: 0.0},
        seat_alive={0: False, 1: False, 2: False, 3: False},
        boss_pool_max_hp=4_000_000.0,
        cfg=cfg,
    )
    for outcome in defeat.values():
        assert outcome.competitive_bonus == 0.0
        assert outcome.is_mvp is False
        assert 0.0 <= outcome.terminal_reward <= cfg.defeat_boss_progress_weight
        assert outcome.terminal_reward < cfg.victory_base_bonus


def test_adversarial_boss_share_reward_is_zero_sum_and_rewards_mvp_on_victory() -> None:
    """On victory, higher Boss DPS share strictly earns higher reward & zero-sum net bonus."""
    cfg = RewardConfig()
    win = compute_terminal_boss_rewards(
        victory=True,
        seat_boss_damages={0: 2_400_000.0, 1: 1_000_000.0, 2: 400_000.0, 3: 200_000.0},
        seat_alive={0: True, 1: True, 2: True, 3: True},
        boss_pool_max_hp=4_000_000.0,
        cfg=cfg,
    )
    assert win[0].is_mvp is True
    assert win[0].boss_rank == 1
    assert win[0].boss_share == pytest.approx(0.6)
    assert win[3].boss_rank == 4
    assert (
        win[0].terminal_reward
        > win[1].terminal_reward
        > win[2].terminal_reward
        > win[3].terminal_reward
    )
    # Competitive share + rank bonus must sum to 0.0 across all 4 seats
    assert sum(o.competitive_bonus for o in win.values()) == pytest.approx(0.0, abs=1e-6)
    # Strict lexicographic priority: worst victory (0% share, 4th) beats best defeat
    worst_win = compute_terminal_boss_rewards(
        victory=True,
        seat_boss_damages={0: 2_000_000.0, 1: 1_500_000.0, 2: 500_000.0, 3: 0.0},
        seat_alive={0: True, 1: True, 2: True, 3: True},
        boss_pool_max_hp=4_000_000.0,
        cfg=cfg,
    )[3]
    best_defeat = compute_terminal_boss_rewards(
        victory=False,
        seat_boss_damages={0: 3_999_999.0, 1: 0.0, 2: 0.0, 3: 0.0},
        seat_alive={0: True, 1: True, 2: True, 3: True},
        boss_pool_max_hp=4_000_000.0,
        cfg=cfg,
    )[0]
    assert cfg.lp_loss_penalty == 0.0
    assert cfg.perfect_round_bonus == 0.0
    assert worst_win.terminal_reward > best_defeat.terminal_reward + 2.0


def test_adversarial_boss_share_handles_ties_fairly() -> None:
    """Tied seats split their rank bonus identically and remain zero-sum."""
    win = compute_terminal_boss_rewards(
        victory=True,
        seat_boss_damages={0: 1_000_000.0, 1: 1_000_000.0, 2: 1_000_000.0, 3: 1_000_000.0},
        seat_alive={0: True, 1: True, 2: True, 3: True},
        boss_pool_max_hp=4_000_000.0,
    )
    rewards = [win[s].terminal_reward for s in range(4)]
    assert all(r == pytest.approx(rewards[0]) for r in rewards)
    assert sum(win[s].competitive_bonus for s in range(4)) == pytest.approx(0.0, abs=1e-6)


def test_version_update_workflow_scaffold_and_real_audit() -> None:
    """Scaffold generates valid V3_2 profile and audit-version runs end-to-end on real V3_1."""
    scaffold = render_version_profile_scaffold(
        version_id="act3autochess@V3_2",
        season="act3autochess",
        subversion="V3_2",
        source_sha="0" * 40,
        source="kengxxiao",
    )
    assert "act3autochess@V3_2" in scaffold
    assert "['AUTOCHESS', 'act3autochess', 'V3_2']" in scaffold

    sp_root = Path(__file__).resolve().parents[1] / "third_party" / "stronghold-protocol"
    audit = audit_stronghold_version(
        sp_root=sp_root,
        target_version="act3autochess@V3_1",
        base_version="act2autochess",
        run_node_tools=True,
    )
    assert "act3autochess@V3_1" in audit.markdown_report
    assert audit.bb_audit_findings is not None
    assert audit.kit_total_skills is not None
    assert audit.kit_total_skills > 0
