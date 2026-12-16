from __future__ import annotations

import base64
import json
import logging
import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch

from ash_core.tactical_schema import unpack_tactical_binary_batch
from ash_rl.live_observation import VISIBILITY, LivePosition, encode_tactical
from ash_rl.live_state import LiveNameCatalog, StrongholdState
from ash_rl.serve_live_bridge import LiveBridgeEngine


def test_paired_engine_and_live_fields() -> None:
    fixture = Path(__file__).parent / "fixtures/visible_tactical.mjs"
    samples = json.loads(subprocess.check_output(["node", str(fixture)]))
    catalog = LiveNameCatalog()
    cpu = torch.device("cpu")
    assert [r["state"]["boss_side"] for r in samples] == [None, None, None, "L", "R"]
    for sample in samples:
        state = StrongholdState.model_validate(sample["state"])
        mode = sample["visibility"]
        raw = np.frombuffer(base64.b64decode(sample["obs"]), dtype=np.uint8)[None]
        sim = unpack_tactical_binary_batch(raw, cpu)
        if mode == "full":
            assert sim["wave_tokens"][..., 12:].any()
            continue
        pos = LivePosition(state, catalog)
        live = encode_tactical(pos, pos.legal_moves({}), cpu)
        for name, columns in VISIBILITY["hidden_columns"].items():
            assert not sim[name][..., columns].any()
            assert not live[name][..., columns].any()
        for name in ("wave_tokens", "wave_ids", "wave_mask", "tile_ids", "equip_target_mask"):
            torch.testing.assert_close(sim[name], live[name])
        torch.testing.assert_close(sim["tile_tokens"][..., :12], live["tile_tokens"][..., :12])
        torch.testing.assert_close(sim["teammate_tokens"], live["teammate_tokens"])
        assert sim["global_vec"][0, 7] == live["global_vec"][0, 7]
        if mode == "blind":
            assert not live["teammate_mask"].any()
        if state.round_index == 1:
            assert live["equip_target_mask"].any()
        else:
            missing = LivePosition(state.model_copy(update={"boss_side": None}), catalog)
            encoded = encode_tactical(missing, missing.legal_moves({}), cpu)
            assert missing.terrain(0) is None
            assert encoded["tile_ids"].eq(VISIBILITY["unknown_entity_id"]).all()
            assert encoded["global_vec"][0, 7] == VISIBILITY["unknown_boss_side"]
            assert not encoded["tile_tokens"][..., 2:12].any()


def test_bridge_logs_observed_missing_and_unreported_provenance(
    caplog: pytest.LogCaptureFixture,
) -> None:
    engine = LiveBridgeEngine(device="cpu")
    state = {"hp": 0, "gold": 0, "round_index": 14}
    with caplog.at_level(logging.INFO, logger="ash_rl.serve_live_bridge"):
        for expected in (None, [], ["hp"]):
            request = state if expected is None else state | {"ocr_missing_fields": expected}
            engine.select_action(request, {"noop": True})
            event = json.loads(caplog.records[-1].message)
            assert event["ocr_missing_fields"] == expected
            assert event["policy_fallback"] and event["surrogate_fallback"]
            assert event["policy_version"] == event["surrogate_version"] == "heuristic_fallback"
            assert "boss_side" in event["missing_wire_fields"]
            assert "hp" not in event["missing_wire_fields"]


def test_each_reward_uses_its_own_public_tier() -> None:
    fixture = Path(__file__).parent / "fixtures/visible_tactical.mjs"
    samples = json.loads(subprocess.check_output(["node", str(fixture), "--rewards"]))
    expected = [[6, 4, 2]] * 3 + [[1, 3]] * 3
    assert [r["expected"] for r in samples] == expected
    for row in samples:
        raw = np.frombuffer(base64.b64decode(row["obs"]), dtype=np.uint8)[None]
        frame = unpack_tactical_binary_batch(raw, torch.device("cpu"))
        choices = frame["choice_tokens"][0]
        mask = choices[:, 3].bool()
        assert (choices[mask, 11] * 6).round().tolist() == row["expected"]
        assert frame["primary_mask"][0, 64:][mask].all()
