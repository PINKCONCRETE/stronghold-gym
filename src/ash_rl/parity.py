"""Sim-to-Real parity evaluation comparing live harness logs against offline simulator outcomes."""

from __future__ import annotations

from collections.abc import Sequence

from pydantic import BaseModel, ConfigDict

from ash_core.schema import ParitySample, RoundOutcome


class ParitySummary(BaseModel):
    """Aggregate accuracy and error metrics between live combat and simulated combat."""

    model_config = ConfigDict(frozen=True)

    total_samples: int
    win_match_rate: float
    boss_samples: int
    boss_win_match_rate: float
    mean_abs_hp_delta_error: float


def evaluate_parity(
    samples: Sequence[ParitySample],
    simulated_outcomes: Sequence[RoundOutcome],
) -> ParitySummary:
    """Compare live outcomes recorded by arknights-harness against offline simulator outputs."""
    if len(samples) != len(simulated_outcomes):
        msg = "samples and simulated_outcomes must have equal length"
        raise ValueError(msg)
    if not samples:
        return ParitySummary(
            total_samples=0,
            win_match_rate=0.0,
            boss_samples=0,
            boss_win_match_rate=0.0,
            mean_abs_hp_delta_error=0.0,
        )

    win_matches = 0
    boss_total = 0
    boss_matches = 0
    hp_errors = 0

    for sample, sim in zip(samples, simulated_outcomes, strict=True):
        live = sample.live_outcome
        matched = live.won == sim.won
        if matched:
            win_matches += 1
        if live.is_boss_round:
            boss_total += 1
            if matched:
                boss_matches += 1
        hp_errors += abs(live.hp_delta - sim.hp_delta)

    total = len(samples)
    return ParitySummary(
        total_samples=total,
        win_match_rate=win_matches / total,
        boss_samples=boss_total,
        boss_win_match_rate=(boss_matches / boss_total) if boss_total else 0.0,
        mean_abs_hp_delta_error=hp_errors / total,
    )
