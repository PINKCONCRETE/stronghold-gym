"""End-to-end test driving real act3autochess@V3_1 4-seat Alliance Ultimate via NodeIpcBackend."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from ash_core.config import DifficultyMode, MatchFormat, ModeConfig
from ash_core.schema import ActionKind, GamePhase
from ash_sim.backend import NodeIpcBackend
from ash_sim.env import StrongholdSingleSeatEnv

SP_ROOT = Path(__file__).resolve().parents[1] / "third_party" / "stronghold-protocol"


@pytest.mark.skipif(
    shutil.which("node") is None or not (SP_ROOT / "server" / "match" / "Match.js").exists(),
    reason="Node.js or Stronghold-Protocol submodule not available",
)
def test_real_regulation_ultimate_alliance_rollout() -> None:
    mode = ModeConfig(
        game_version="act3autochess@V3_1",
        difficulty=DifficultyMode.ULTIMATE,
        match_format=MatchFormat.ALLIANCE,
        num_seats=4,
    )
    backend = NodeIpcBackend()
    env = StrongholdSingleSeatEnv(backend=backend, mode=mode)
    action_order = list(ActionKind)

    try:
        obs, info = env.reset(seed=7)
        state = info["state"]
        assert state.is_ultimate is True
        assert state.is_alliance is True
        assert len(state.teammates) == 3

        # Deterministic simple agent: pick strategy/adaptation, buy & deploy when legal, else ready
        preference = (
            ActionKind.PICK_ADAPTATION,
            ActionKind.BUY_SLOT,
            ActionKind.DEPLOY_UNIT,
            ActionKind.EQUIP_ITEM,
            ActionKind.START_BATTLE,
            ActionKind.NOOP,
        )
        rounds_seen: set[int] = {int(obs["round_index"][0])}
        terminated = False
        steps = 0

        while not terminated and steps < 180:
            mask: dict[ActionKind, bool] = info["action_mask"]
            chosen = next(kind for kind in preference if mask.get(kind, False))
            obs, _, terminated, _, info = env.step(action_order.index(chosen))
            rounds_seen.add(int(obs["round_index"][0]))
            steps += 1
            # Advance across at least 2 real combat rounds to prove full sim loop works
            if max(rounds_seen) >= 3 and info["state"].phase == GamePhase.PREP:
                break

        assert max(rounds_seen) >= 2
        assert info.get("match_errors", 0) == 0
        assert info.get("sim_errors", 0) == 0
    finally:
        env.close()
