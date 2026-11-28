"""Pure reference implementation of victory-gated competitive Boss DPS share rewards."""

from __future__ import annotations

from dataclasses import dataclass

from ash_core.config import RewardConfig


@dataclass(frozen=True)
class SeatCompetitiveOutcome:
    """Per-seat terminal reward breakdown for Alliance Boss DPS share competition."""

    seat: int
    boss_damage: float
    boss_share: float
    boss_rank: int
    is_mvp: bool
    terminal_reward: float
    competitive_bonus: float


def compute_terminal_boss_rewards(
    *,
    victory: bool,
    seat_boss_damages: dict[int, float],
    seat_alive: dict[int, bool],
    boss_pool_max_hp: float,
    cfg: RewardConfig | None = None,
) -> dict[int, SeatCompetitiveOutcome]:
    """Compute victory-gated cooperative + zero-sum competitive Boss DPS share rewards.

    Properties:
      - When ``victory=False``: competitive share/rank bonuses are strictly ``0.0``.
      - When ``victory=True`` and ``len(seats) > 1``:
        ``boss_share_i = boss_damage_i / total_boss_damage``;
        relative share reward ``w * (boss_share_i - 1/N)`` sums to ``0.0`` across all seats;
        rank bonuses tie-average cleanly so tied seats receive identical rewards and sum to ``0.0``.
    """
    rc = cfg or RewardConfig()
    seats = sorted(seat_boss_damages.keys())
    n = len(seats)
    if n == 0:
        return {}

    total_dmg = sum(max(0.0, float(seat_boss_damages[s])) for s in seats)
    shares: dict[int, float] = {
        s: (max(0.0, float(seat_boss_damages[s])) / total_dmg if total_dmg > 0.0 else 0.0)
        for s in seats
    }

    # Descending order by boss damage for dense/tie-averaged ranking
    sorted_by_dmg = sorted(seats, key=lambda s: (-max(0.0, float(seat_boss_damages[s])), s))
    rank_by_seat: dict[int, int] = {}
    rank_bonus_by_seat: dict[int, float] = {}

    if n == 1:
        raw_ranks = [0.0]
    elif n == 4:
        raw_ranks = list(rc.adversarial_rank_bonuses)
    else:
        # Linearly spaced zero-sum rank bonuses between top and bottom for 2 or 3 seats
        hi = rc.adversarial_rank_bonuses[0]
        lo = rc.adversarial_rank_bonuses[-1]
        raw_ranks = [hi + (lo - hi) * (i / (n - 1)) for i in range(n)]

    idx = 0
    while idx < n:
        dmg_val = max(0.0, float(seat_boss_damages[sorted_by_dmg[idx]]))
        end = idx + 1
        while (
            end < n and abs(max(0.0, float(seat_boss_damages[sorted_by_dmg[end]])) - dmg_val) < 1e-6
        ):
            end += 1
        avg_bonus = sum(raw_ranks[idx:end]) / (end - idx)
        for pos in range(idx, end):
            s = sorted_by_dmg[pos]
            rank_by_seat[s] = idx + 1
            rank_bonus_by_seat[s] = avg_bonus
        idx = end

    out: dict[int, SeatCompetitiveOutcome] = {}
    mean_share = 1.0 / n
    max_hp = max(1.0, float(boss_pool_max_hp))

    for s in seats:
        dmg = max(0.0, float(seat_boss_damages[s]))
        share = shares[s]
        rank = rank_by_seat[s]
        if victory:
            if n > 1 and total_dmg > 0.0:
                comp = (
                    rc.adversarial_boss_share_weight * (share - mean_share) + rank_bonus_by_seat[s]
                )
            else:
                comp = 0.0
            term_r = rc.victory_base_bonus + comp
            is_mvp = rank == 1 and dmg > 0.0
        else:
            comp = 0.0
            is_mvp = False
            elim_pen = 0.0 if seat_alive.get(s, True) else -rc.elimination_penalty
            prog = rc.defeat_boss_progress_weight * min(1.0, dmg / max_hp)
            term_r = elim_pen + prog

        out[s] = SeatCompetitiveOutcome(
            seat=s,
            boss_damage=dmg,
            boss_share=share,
            boss_rank=rank,
            is_mvp=is_mvp,
            terminal_reward=term_r,
            competitive_bonus=comp,
        )
    return out
