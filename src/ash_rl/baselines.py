"""Baseline policies (Random & Heuristic) and deterministic multi-seed benchmark evaluator."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np
from numpy.typing import NDArray

from ash_core.actions import (
    ACTION_AUTO_EQUIP,
    ACTION_END_PREP_READY,
    ACTION_LAYOUT_BASE,
    ACTION_PICK_OPTION_BASE,
    ACTION_REFRESH,
    ACTION_UPGRADE,
    ACTION_USE_COMMAND,
)
from ash_core.config import ModeConfig
from ash_sim.rich_env import StrongholdRichEnv


class RichPolicy(Protocol):
    """Minimal policy interface operating on single structured rich observations."""

    def select_action(self, obs: dict[str, NDArray[Any]], rng: np.random.Generator) -> int:
        """Select a valid action ID consistent with obs['action_mask']."""


class RandomMaskedPolicy:
    """Uniform random sampling over currently legal actions."""

    def select_action(self, obs: dict[str, NDArray[Any]], rng: np.random.Generator) -> int:
        mask = obs["action_mask"]
        legal = np.flatnonzero(mask > 0)
        if len(legal) == 0:
            return ACTION_END_PREP_READY
        return int(rng.choice(legal))


class HeuristicStrongholdPolicy:
    """Interpretable heuristic baseline for Ultimate & Alliance Stronghold Protocol.

    Prioritizes:
      1. Draft/choice windows (highest bond/kill-chance option).
      2. Using Regulation commands when ready.
      3. Buying shop units that complete merges or match active bonds.
      4. Leveling up shop on economic curve.
      5. Auto-equipping items & arranging layout before committing Ready.
    """

    def __init__(self) -> None:
        self._arranged_round: int = -1
        self._refreshes_this_round: int = 0

    def reset_episode(self) -> None:
        self._arranged_round = -1
        self._refreshes_this_round = 0

    def select_action(self, obs: dict[str, NDArray[Any]], rng: np.random.Generator) -> int:
        _ = rng
        mask = obs["action_mask"]
        g = obs["global_vec"]
        round_idx = round(float(g[0]) * 15.0)
        if round_idx != self._arranged_round and float(g[6]) > 0.5:
            self._refreshes_this_round = 0

        # 1. Resolve band draft / SP 6-pick-1 / merge rewards / personal choices first
        choice_scores: list[tuple[float, int]] = []
        choice_tokens = obs["choice_tokens"]
        for i in range(choice_tokens.shape[0]):
            act = ACTION_PICK_OPTION_BASE + i
            if act < mask.shape[0] and mask[act] > 0:
                # Band LP + synergy + tier + killChance + merge/bond hit
                score = (
                    2.0 * float(choice_tokens[i, 7])
                    + 1.5 * float(choice_tokens[i, 16])
                    + float(choice_tokens[i, 11])
                    + float(choice_tokens[i, 12])
                    + 2.0 * float(choice_tokens[i, 18])
                    + float(choice_tokens[i, 19])
                    - 2.0 * float(choice_tokens[i, 9])
                )
                choice_scores.append((score, act))
        if choice_scores:
            choice_scores.sort(key=lambda x: x[0], reverse=True)
            return choice_scores[0][1]

        # 2. Activate Regulation command when available
        if mask[ACTION_USE_COMMAND] > 0:
            return ACTION_USE_COMMAND

        # 3. Buy highest-synergy / merge-completing affordable shop slot
        board_count = round(float(g[19]) * 8.0)
        deploy_cap = max(1, round(float(g[20]) * 8.0))
        bench_count = round(float(g[21]) * 10.0)
        need_bodies = (board_count + bench_count) < deploy_cap
        shop_tokens = obs["shop_tokens"]
        best_buy: tuple[float, int] | None = None
        for slot in range(5):
            if mask[slot] <= 0:
                continue
            is_item = float(shop_tokens[slot, 1]) > 0.5
            tier = float(shop_tokens[slot, 3])
            copies = float(shop_tokens[slot, 18])
            merge_hit = float(shop_tokens[slot, 19])
            bond_hits = float(shop_tokens[slot, 20])
            advances_tier = float(shop_tokens[slot, 21])
            score = (
                3.5 * merge_hit + 2.0 * advances_tier + 1.5 * bond_hits + 0.8 * copies + 0.6 * tier
            )
            if is_item:
                score += 0.2 if not need_bodies else -0.5
            elif need_bodies:
                score += 1.0
            if best_buy is None or score > best_buy[0]:
                best_buy = (score, slot)
        min_buy_score = 0.05 if need_bodies else 0.35
        if best_buy is not None and best_buy[0] >= min_buy_score:
            return best_buy[1]

        # 4. Level up shop when affordable and below level 5
        shop_level = round(float(g[11]) * 6.0)
        if mask[ACTION_UPGRADE] > 0 and shop_level < 5:
            return ACTION_UPGRADE

        # 5. Limited shop refresh if still holding gold
        gold = float(g[10]) * 50.0
        if mask[ACTION_REFRESH] > 0 and gold >= 3.0 and self._refreshes_this_round < 4:
            self._refreshes_this_round += 1
            return ACTION_REFRESH

        # 6. Auto-equip items before layout
        if mask[ACTION_AUTO_EQUIP] > 0:
            return ACTION_AUTO_EQUIP

        # 7. Arrange battlefield once per prep round (boss rounds favor variant 3)
        is_boss = float(g[1]) > 0.5
        layout_act = ACTION_LAYOUT_BASE + (3 if is_boss else 0)
        if self._arranged_round != round_idx and mask[layout_act] > 0:
            self._arranged_round = round_idx
            return layout_act

        if mask[ACTION_END_PREP_READY] > 0:
            return ACTION_END_PREP_READY
        legal = np.flatnonzero(mask > 0)
        return int(legal[0]) if len(legal) else ACTION_END_PREP_READY


@dataclass(frozen=True)
class BenchmarkResult:
    """Aggregated deterministic evaluation metrics across a seed suite."""

    policy_name: str
    episodes: int
    win_rate: float
    mean_rounds_passed: float
    mean_return: float
    mean_boss_damage: float
    mean_boss_share: float
    mvp_rate: float
    total_sim_errors: int


def evaluate_policy(
    policy: RichPolicy,
    policy_name: str,
    *,
    seeds: list[int],
    mode: ModeConfig | None = None,
    max_steps_per_ep: int = 1200,
) -> BenchmarkResult:
    """Run deterministic multi-seed evaluation on StrongholdRichEnv."""
    env = StrongholdRichEnv(mode=mode or ModeConfig())
    rng = np.random.default_rng(0)
    wins = 0
    mvps = 0
    rounds_list: list[int] = []
    returns: list[float] = []
    boss_dmgs: list[float] = []
    boss_shares: list[float] = []
    sim_errors = 0

    try:
        for seed in seeds:
            if isinstance(policy, HeuristicStrongholdPolicy):
                policy.reset_episode()
            obs, info = env.reset(seed=seed)
            ep_ret = 0.0
            terminated = False
            steps = 0
            while not terminated and steps < max_steps_per_ep:
                act = policy.select_action(obs, rng)
                obs, reward, terminated, _, info = env.step(act)
                ep_ret += reward
                steps += 1
            if info.get("victory"):
                wins += 1
                if info.get("is_boss_mvp"):
                    mvps += 1
            rounds_list.append(int(info.get("rounds_passed", 0)))
            returns.append(ep_ret)
            boss_dmgs.append(float(info.get("boss_damage", 0.0)))
            boss_shares.append(float(info.get("boss_damage_share", 0.0)))
            sim_errors += int(info.get("sim_errors", 0))
    finally:
        env.close()

    n = max(1, len(seeds))
    return BenchmarkResult(
        policy_name=policy_name,
        episodes=len(seeds),
        win_rate=wins / n,
        mean_rounds_passed=float(np.mean(rounds_list)) if rounds_list else 0.0,
        mean_return=float(np.mean(returns)) if returns else 0.0,
        mean_boss_damage=float(np.mean(boss_dmgs)) if boss_dmgs else 0.0,
        mean_boss_share=float(np.mean(boss_shares)) if boss_shares else 0.0,
        mvp_rate=mvps / n,
        total_sim_errors=sim_errors,
    )
