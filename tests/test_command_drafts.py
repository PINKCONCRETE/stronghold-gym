"""A real opening with a mandatory two-card command draft in both referees."""

from __future__ import annotations

import shutil
from contextlib import closing

import numpy as np
import pytest

from ash_core import tactical_schema as tac
from ash_core.actions import ACTION_END_PREP_READY, ACTION_PICK_OPTION_BASE
from ash_rl.live_state import hash_entity_id
from ash_sim import StrongholdEnv, encode_action
from ash_sim.ai_env import Scenario, ai_mode
from ash_sim.referees import protocol_directory
from ash_sim.rich_env import StrongholdRichEnv, pack_response_obs

pytestmark = pytest.mark.skipif(
    not shutil.which("node") or not (protocol_directory() / "server/match/Match.js").is_file(),
    reason="Exact Node referee is unavailable",
)


@pytest.mark.parametrize("scenario", ["solo", "alliance"])
@pytest.mark.parametrize("command_actions", [True, False])
def test_visible_skill_draft(scenario: Scenario, command_actions: bool) -> None:
    with StrongholdEnv(scenario, command_actions=command_actions) as env:
        obs, _ = env.reset(seed=57)
        band = int(np.flatnonzero(obs["choice_ids"] == hash_entity_id("band_random")).item())
        base = tac.TACTICAL_PICK_OPTION_BASE
        obs, _, _, _, info = env.step(encode_action(base + band))
        assert info["exec_ok"]
        before = env._game.decision_state()["own"]["commandDraft"]
        cards = before["cards"]
        assert len(cards) == 2
        assert obs["choice_ids"][:2].tolist() == [hash_entity_id(c["effectId"]) for c in cards]
        assert obs["choice_tokens"][:2, 6].all() and obs["choice_mask"].sum() == 2
        assert np.flatnonzero(obs["primary_mask"]).tolist() == [base, base + 1]
        _, _, _, _, info = env.step(encode_action(tac.TACTICAL_READY))
        assert not info["exec_ok"] and info["exec_error"] == "MASKED_ACTION"
        assert env._game.decision_state()["own"]["commandDraft"] == before
        obs, _, _, _, info = env.step(encode_action(base + 1))
        assert info["exec_ok"] and not obs["choice_mask"].any()
        own = env._game.decision_state()["own"]
        assert own["commandDraft"] is None
        assert own["command"]["effectId"] == cards[1]["effectId"]


@pytest.mark.parametrize("binary", [True, False])
def test_rich_draft_masks_and_execution_share_the_same_slots(binary: bool) -> None:
    with closing(StrongholdRichEnv(mode=ai_mode(), binary_obs=binary)) as env:
        obs, _ = env.reset(seed=57)
        band = int(np.flatnonzero(obs["choice_ids"] == hash_entity_id("band_random")).item())
        base = ACTION_PICK_OPTION_BASE
        obs, _, _, _, info = env.step(base + band)
        assert info["exec_ok"] and not obs["action_mask"][ACTION_END_PREP_READY]
        assert obs["choice_tokens"][:2, 6].all() and obs["choice_mask"].sum() == 2
        assert obs["action_mask"][base : base + 2].all()
        chosen = int(obs["choice_ids"][1])
        obs, _, _, _, info = env.step(base + 1)
        assert info["exec_ok"] and not obs["choice_mask"].any()
        assert obs["global_ids"][3] == chosen


def test_legacy_choice_respects_slot_index_and_rejects_missing_cards() -> None:
    with closing(StrongholdRichEnv(mode=ai_mode(), binary_obs=False)) as env:
        obs, _ = env.reset(seed=57)
        band = int(np.flatnonzero(obs["choice_ids"] == hash_entity_id("band_random")).item())
        obs, _, _, _, info = env.step(ACTION_PICK_OPTION_BASE + band)
        assert info["exec_ok"]
        chosen = int(obs["choice_ids"][1])
        for idx in (2, 1):
            reply = env._backend.rpc_raw(
                {"cmd": "step", "action": {"kind": "pick_adaptation", "slot_index": idx}}
            )
            after = pack_response_obs(reply)
            if idx == 2:
                assert reply["info"]["exec_error"] == "INVALID_OPTION"
                np.testing.assert_array_equal(after["choice_ids"], obs["choice_ids"])
            else:
                assert reply["info"]["exec_ok"] and after["global_ids"][3] == chosen
