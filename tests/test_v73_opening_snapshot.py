"""Resume a native match from its durable mutable state across real decisions."""

import gzip
import json
from contextlib import closing
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from ash_core.config import DEFAULT_GAME_VERSION
from ash_rl.tactical_eval import evaluation_mode
from ash_sim.tactical_env import StrongholdTacticalEnv

native = pytest.importorskip("ash_battle_batch")
RAW = Path(__file__).resolve().parents[1] / "research/v7/raw/v73"


@pytest.mark.parametrize("multiplayer", [False, True])
def test_fork_opening_after_skip_purchase_and_deployment(multiplayer: bool) -> None:
    case = next(
        c
        for c in json.loads(gzip.decompress((RAW / "match-opening.json.gz").read_bytes()))["cases"]
        if (c["seats"] > 1) == multiplayer
        and not c["commandDraft"]
        and (c["tape"][0]["t"] == "skip" if multiplayer else c["placement"])
    )
    original = native.NativeMatchOpening(case["mode"], case["seed"], case["seats"])

    def checkpoint(match: Any) -> Any:
        value = match.save_state()
        restored = native.NativeMatchOpening.from_snapshot(value)
        assert restored.save_state() == value
        return restored

    # A skip changes the order without advancing the cursor.
    tape = iter(case["tape"])
    if multiplayer:
        original.skip(next(tape)["seat"])
    fork = checkpoint(original)
    for action in tape:
        for m in (original, fork):
            if action["t"] == "skip":
                m.skip(action["seat"])
            else:
                m.pick(action["seat"], action["band"])
        assert fork.observation() == original.observation()
    assert fork.start_round_one() == original.start_round_one()
    fork = checkpoint(fork)
    assert fork.first_prep_wire() == original.first_prep_wire()
    slot = case["purchase"]["slot"]
    assert fork.buy(0, slot) == original.buy(0, slot)
    fork = checkpoint(fork)
    if move := case["placement"]:
        assert fork.place(0, move["hand"], move["tile"], move["dir"]) == original.place(
            0, move["hand"], move["tile"], move["dir"]
        )
    assert fork.save_state() == original.save_state()
    fork = checkpoint(fork)
    for i in range(case["seats"]):
        assert fork.ready(i) == original.ready(i)
        assert fork.ready_snapshot() == original.ready_snapshot()
        fork = checkpoint(fork)
    assert fork.normal_fields() == original.normal_fields()


def test_gym_restore_is_atomic_and_supports_an_alternative_action() -> None:
    mode = evaluation_mode(DEFAULT_GAME_VERSION)
    with closing(
        StrongholdTacticalEnv(mode, controlled_seats=(0, 1, 2, 3), native_opening=True)
    ) as env:
        env.reset(97330)
        for action in (65, 82, 67, 98, 1, 0):
            env.step(action)
        saved = env.save_state()
        first = env.step(46, 21, 2)
        env.restore_state(saved)
        bad = json.loads(saved)
        bad["match"]["rng"].pop("draft")
        with pytest.raises(ValueError, match="RNG"):
            env.restore_state(json.dumps(bad).encode())
        assert env.save_state() == saved
        second = env.step(46, 21, 2)
        np.testing.assert_array_equal(first[0], second[0])
        assert first[1:] == second[1:]
        env.restore_state(saved)
        other = env.step(46, 21, 1)
        assert not np.array_equal(first[0], other[0])


def test_restore_before_and_after_four_natural_field_results() -> None:
    cases = json.loads(gzip.decompress((RAW / "policy-normal.json.gz").read_bytes()))["cases"]
    case = next(
        c
        for c in cases
        if not c["checkpoint"] and all(step["action"][0] == 63 for step in c["prepTape"])
    )
    match = native.NativeMatchOpening(case["mode"], case["seed"], case["seats"])
    for pick in case["tape"]:
        match.pick(pick["seat"], pick["band"])
    match.start_round_one()
    match.first_prep_wire()
    for step in case["prepTape"]:
        match.ready(step["seat"])
    before = native.NativeMatchOpening.from_snapshot(match.save_state())
    assert json.loads(before.resolve_normal_fields()) == case["receipts"]
    saved = before.save_state()
    after = native.NativeMatchOpening.from_snapshot(saved)
    assert after.save_state() == saved
    assert json.loads(after.resolve_normal_fields()) == case["receipts"]
    assert after.save_state() == saved
