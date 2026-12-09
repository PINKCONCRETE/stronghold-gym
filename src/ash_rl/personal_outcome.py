"""Score the frozen Node referee's visible terminal frame and settlement."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray

from ash_core.tactical_schema import unpack_tactical_binary_batch


@dataclass(frozen=True)
class PersonalOutcome:
    alive: bool
    reached_boss: bool
    damage: int
    total_damage: int
    rank: int

    @property
    def share(self) -> float:
        return self.damage / self.total_damage if self.total_damage else 0.0

    @property
    def competitive_share(self) -> float:
        return self.share if self.alive and self.reached_boss else 0.0

    def rewards(self, survival_weight: float, share_weight: float) -> tuple[float, float]:
        return survival_weight * self.alive, share_weight * self.competitive_share


def score_terminal(
    frame: NDArray[np.uint8], actor: int, info: dict[str, Any], num_seats: int
) -> list[PersonalOutcome]:
    """Read all seats in Match.order, including eliminated seats, before the next reset."""
    if (
        not info["has_full_summary"]
        or not info["exact_engine"]
        or info["surrogate_battles"]
        or actor != info["acting_seat"]
        or info["terminal_reason"] not in {"victory", "defeat", "eliminated"}
        or any(info[k] for k in ("sim_errors", "match_errors", "handler_errors"))
    ):
        raise ValueError("Incomplete or faulty exact terminal settlement")
    obs = unpack_tactical_binary_batch(frame[None], torch.device("cpu"))
    # publicView.players is seat-sorted. The visible contract keeps presence, alive,
    # and the public number of survivors. LP can be zero while a boss participant is alive.
    others = [s for s in range(num_seats) if s != actor]
    mate_rows = obs["teammate_tokens"][0, : len(others), :2].tolist()
    if any(row[0] != 1 or row[1] not in (0, 1) for row in mate_rows):
        raise ValueError("Missing visible terminal seat")
    alive = dict(zip(others, (bool(r[1]) for r in mate_rows), strict=True))
    own_alive = float(obs["global_vec"][0, 8]) * 4 - sum(alive.values())
    if own_alive not in (0, 1) or not 0 <= actor < num_seats:
        raise ValueError("Inconsistent public survivor count")
    alive[actor] = bool(own_alive)
    # The worker exports the rounded result-screen total and exact per-seat ratios.
    total = int(info["team_boss_damage"])
    shares = info["seat_boss_shares"]
    if total != info["team_boss_damage"] or not 0 <= total < 2**52:
        raise ValueError("Invalid result-screen damage total")
    damages = [round(total * shares[f"seat_{s}"]) for s in range(num_seats)]
    if (
        sum(damages) != total
        or damages[actor] != info["boss_damage"]
        or any(
            d < 0 or (d / total if total else 0) != shares[f"seat_{s}"]
            for s, d in enumerate(damages)
        )
    ):
        raise ValueError("Inconsistent per-seat damage settlement")
    # Under the frozen rules players can be eliminated in normal rounds. In the
    # final assault their LP is merged and a defeat closes the match for all.
    boss_phase = info["terminal_reason"] in {"victory", "defeat"} and bool(obs["global_vec"][0, 1])
    if total and not boss_phase:
        raise ValueError("Boss damage before the boss phase")
    return [
        PersonalOutcome(
            alive[s],
            boss_phase and (alive[s] or d > 0),
            d,
            total,
            1 + sum(other > d for other in damages),
        )
        for s, d in enumerate(damages)
    ]
