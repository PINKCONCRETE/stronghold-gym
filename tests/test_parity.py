"""Tests for Sim-to-Real parity evaluation metrics."""

from __future__ import annotations

import pytest

from ash_core.schema import ParitySample, RoundOutcome, StrongholdState
from ash_rl.parity import evaluate_parity


def test_parity_summary_tracks_boss_and_normal_rounds() -> None:
    s1 = ParitySample(
        match_id="m1",
        game_version="2026.11",
        pre_battle_state=StrongholdState(round_index=3, gold=0, hp=20),
        live_outcome=RoundOutcome(round_index=3, won=True, hp_delta=0, remaining_hp=20),
    )
    s2 = ParitySample(
        match_id="m1",
        game_version="2026.11",
        pre_battle_state=StrongholdState(round_index=14, is_boss_round=True, gold=0, hp=20),
        live_outcome=RoundOutcome(
            round_index=14,
            is_boss_round=True,
            won=False,
            hp_delta=-6,
            remaining_hp=14,
        ),
    )
    sim_outcomes = (
        RoundOutcome(round_index=3, won=True, hp_delta=0, remaining_hp=20),
        RoundOutcome(round_index=14, is_boss_round=True, won=True, hp_delta=0, remaining_hp=20),
    )
    summary = evaluate_parity((s1, s2), sim_outcomes)
    assert summary.total_samples == 2
    assert summary.win_match_rate == pytest.approx(0.5)
    assert summary.boss_samples == 1
    assert summary.boss_win_match_rate == pytest.approx(0.0)
    assert summary.mean_abs_hp_delta_error == pytest.approx(3.0)
