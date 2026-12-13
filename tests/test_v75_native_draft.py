"""Fused strategy steps must have the same state as the public scalar interface."""

import base64
import gzip
import json
from pathlib import Path

import pytest

native = pytest.importorskip("ash_battle_batch")
ARCHIVE = Path(__file__).resolve().parents[1] / "research/v7/raw/v73/match-opening.json.gz"


def test_fused_strategy_wires_and_retry_at_command_draft() -> None:
    cases = json.loads(gzip.decompress(ARCHIVE.read_bytes()))["cases"]
    rolled_back = completed = 0
    for case in cases:
        args = case["mode"], case["seed"], case["seats"]
        fast, wire, seed, stage, boss, active, bands = native.NativeMatchOpening.reset_wire(
            *args, b"{}"
        )
        scalar = native.NativeMatchOpening(*args)
        setup, obs = json.loads(scalar.setup()), json.loads(scalar.observation())
        assert (wire, seed, stage, boss, active, bands) == (
            scalar.visible_wire(),
            setup["seed"],
            setup["schedule"]["stageId"],
            setup["schedule"]["bossId"],
            obs["active"],
            [seat["band"] for seat in obs["seats"]],
        )
        for i, action in enumerate(case["tape"]):
            seat = action["seat"]
            if action["t"] == "skip":
                fast.skip(seat)
                scalar.skip(seat)
                continue
            primary = 64 + case["states"][i]["bands"].index(action["band"])
            scalar.step_primary(seat, primary)
            prep = i + 1 == len(case["tape"])
            if prep:
                scalar.start_round_one()
                if case["commandDraft"]:
                    before = fast.save_state()
                    for _ in range(2):
                        with pytest.raises(ValueError, match="command draft"):
                            fast.draft_step(seat, primary)
                        assert fast.save_state() == before
                    rolled_back += 1
                    break
                expected = base64.b64decode(case["firstPrep"])
                assert scalar.first_prep_wire() == expected
                next_seat = scalar.prep_seat()
                completed += 1
            else:
                expected = base64.b64decode(case["wires"][i + 1])
                next_seat = case["states"][i + 1]["active"]
            assert fast.draft_step(seat, primary) == (expected, next_seat, prep, action["band"])
            assert fast.save_state() == scalar.save_state(), (*args, i)
    assert completed + rolled_back == len(cases)
    assert rolled_back and completed


def test_reuse_validates_before_replacing_a_live_match() -> None:
    mode = "mode_multi_abyss"
    match = native.NativeMatchOpening(mode, 97330, 4)
    match.draft_step(json.loads(match.observation())["active"], 64)
    before = match.save_state()
    with pytest.raises(ValueError, match="loadout"):
        native.NativeMatchOpening.reset_wire(mode, 601, 4, b'{"unknown":{}}', match)
    assert match.save_state() == before
    reused, *data = native.NativeMatchOpening.reset_wire(mode, 0, 4, b"{}", match)
    fresh, *expected = native.NativeMatchOpening.reset_wire(mode, 1, 4, b"{}")
    assert reused is match
    assert data == expected
    assert reused.save_state() == fresh.save_state()


def test_draft_batch_prevalidation_and_independent_errors() -> None:
    left, right = (native.NativeMatchOpening("mode_multi_abyss", 601, 4) for _ in range(2))
    saved = left.save_state()
    active = json.loads(left.observation())["active"]
    pick = (active, 64)
    pool = native.NativeFieldPool(2)
    with pytest.raises(ValueError, match="one action"):
        pool.step_drafts([left], [])
    with pytest.raises((RuntimeError, TypeError)):
        pool.step_drafts([left, left], [pick, pick])
    assert left.save_state() == saved
    error, result = pool.step_drafts([left, right], [((active + 1) % 4, 64), pick])
    assert "no active strategy" in error
    assert left.save_state() == saved
    assert result == left.draft_step(*pick)
    assert right.save_state() == left.save_state()


def test_reset_batch_commits_only_after_validation_and_keeps_input_order() -> None:
    pool = native.NativeFieldPool(3)
    mode = "mode_multi_abyss"
    a, b = (native.NativeMatchOpening(mode, seed, 4) for seed in (97330, 601))
    saved = a.save_state(), b.save_state()
    with pytest.raises(ValueError, match="one slot per seed"):
        pool.reset_openings(mode, [213], 4, b"{}", [a, b])
    with pytest.raises((RuntimeError, TypeError)):
        pool.reset_openings(mode, [213, 918], 4, b"{}", [a, a])
    with pytest.raises(ValueError, match="loadout"):
        pool.reset_openings(mode, [213, 918], 4, b'{"unknown":{}}', [a, b])
    assert (a.save_state(), b.save_state()) == saved

    seeds = [918, 0, 213, 918]
    result = pool.reset_openings(mode, seeds, 4, b"{}", [b, None, a, None])
    assert result[0][0] is b and result[2][0] is a
    assert len({id(row[0]) for row in result}) == len(seeds)
    for seed, (opening, *info) in zip(seeds, result, strict=True):
        scalar, *expected = native.NativeMatchOpening.reset_wire(mode, seed, 4, b"{}")
        assert opening.save_state() == scalar.save_state()
        assert info == expected
