"""Check shared normal-field execution against the serial Gym and frozen receipts."""

import gzip
import hashlib
import json
from contextlib import closing
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from ash_rl.competitive_rollout import pinned_competitive_mode
from ash_sim.tactical_env import (
    AsyncTacticalVecEnv,
    StrongholdTacticalEnv,
    TacticalBatchError,
    TacticalMatchSpec,
)

native = pytest.importorskip("ash_battle_batch")
RAW = Path(__file__).resolve().parents[1] / "research/v7/raw/v73"
SEATS = (0, 1, 2, 3)
# Exact native boundary after the crate and Caledo fields in seat zero have settled.
R1_ERRORS = {
    439900: "R1 act3autochess_m04 n:p_1 construction: raw chess construction for "
    '"chess_char_1_07_a" (uid 4)',
    991337: "R1 act3autochess_m02 n:p_1 construction: raw chess construction for "
    '"chess_char_1_12_a" (uid 4)',
}


def tape(seed: int) -> dict[str, Any]:
    rows = (RAW / "native-gym-draft.jsonl").read_text(encoding="utf-8").splitlines()
    return next(row for row in map(json.loads, rows) if row["seed"] == seed)


@pytest.mark.parametrize("threads", [1, 2, 4])
def test_field_pool_keeps_receipts_and_snapshots_in_seat_order(threads: int) -> None:
    cases = json.loads(gzip.decompress((RAW / "policy-normal.json.gz").read_bytes()))["cases"]
    pool = native.NativeFieldPool(threads)
    for case in cases:
        serial = native.NativeMatchOpening(case["mode"], case["seed"], case["seats"])
        for pick in case["tape"]:
            serial.pick(pick["seat"], pick["band"])
        serial.start_round_one()
        serial.first_prep_wire()
        for step in case["prepTape"]:
            seat = step["seat"]
            primary, tile, direction = step["action"]
            if primary == 63:
                serial.ready(seat)
            elif primary < 5:
                serial.buy(seat, primary)
            else:
                serial.place(seat, primary - 37, tile, direction)
        saved = serial.save_state()
        match = native.NativeMatchOpening.from_snapshot(saved)
        if case["seed"] in R1_ERRORS:
            first = json.dumps(case["fields"][0]).encode()
            assert list(map(json.loads, pool.resolve_raw([first]))) == case["receipts"][:1]
            for _ in range(2):
                with pytest.raises(ValueError) as error:
                    pool.resolve_opening(match)
                assert str(error.value) == R1_ERRORS[case["seed"]]
                assert match.save_state() == saved
        else:
            expected = serial.resolve_normal_fields()
            assert json.loads(expected) == case["receipts"]
            for _ in range(2):
                assert pool.resolve_opening(match) == expected
                assert match.save_state() == serial.save_state()


def test_shared_pool_across_concurrent_matches_and_failed_ready() -> None:
    seeds = (97330, 439900, 97330, 991337)
    plans = [tape(seed) for seed in seeds]
    steps = [plan["picks"] + plan["prepTape"] for plan in plans]
    mode = pinned_competitive_mode()[0]
    spec = TacticalMatchSpec("pool", mode, SEATS, 0.0, 0, 0.0)
    fields = native.NativeFieldPool(2)

    class FixedSeeds(AsyncTacticalVecEnv):
        def _next_seed(self) -> int:
            return seeds[super()._next_seed()]

    with closing(
        FixedSeeds(
            len(seeds), lambda *_: spec, base_seed=0, native_opening=True, native_field_pool=fields
        )
    ) as vector:
        vector.reset_all()
        for offset in range(max(map(len, steps)) - 1):
            active = [idx for idx, plan in enumerate(steps) if offset < len(plan) - 1]
            vector.step_batch(
                active, np.array([steps[idx][offset]["action"] for idx in active], dtype=np.int64)
            )
        ready = np.array([plan[-1]["action"] for plan in steps], dtype=np.int64)
        with pytest.raises(TacticalBatchError) as error:
            vector.step_batch(range(len(seeds)), ready)
        assert {idx: str(exc) for idx, exc in error.value.failures.items()} == {
            idx: R1_ERRORS[seeds[idx]] for idx in (1, 3)
        }
        results = vector.recv_ready(wait_all=True)
        assert [result.env_idx for result in results] == [0, 2]
        for result in results:
            digest = hashlib.sha256(result.next_obs_u8.tobytes()).hexdigest()
            assert digest == plans[result.env_idx]["readyTransitions"][3]["after"]
            assert result.info["round"] == 2
        assert vector.pending_count == 0


@pytest.mark.parametrize("exact", [False, True])
def test_pool_is_runtime_only_across_gym_restore(exact: bool) -> None:
    class SeparateOperations:
        def resolve_opening(self, opening: Any) -> bytes:
            return bytes(opening.resolve_normal_fields())

    mode = pinned_competitive_mode()[0]
    plan = tape(97330)
    with (
        closing(
            StrongholdTacticalEnv(
                mode,
                controlled_seats=SEATS,
                native_opening=True,
                exact_engine=exact,
                native_field_pool=SeparateOperations(),
            )
        ) as serial,
        closing(
            StrongholdTacticalEnv(
                mode,
                controlled_seats=SEATS,
                native_opening=True,
                exact_engine=exact,
                native_field_pool=native.NativeFieldPool(3),
            )
        ) as parallel,
    ):
        serial.reset(97330)
        for entry in plan["picks"] + plan["prepTape"][:-1]:
            serial.step(*entry["action"])
        parallel.restore_state(serial.save_state())
        for entry in [plan["prepTape"][-1], *plan["nextPrepTape"]]:
            expected = serial.step(*entry["action"])
            actual = parallel.step(*entry["action"])
            np.testing.assert_array_equal(actual[0], expected[0])
            assert actual[1:] == expected[1:]
        assert parallel.save_state() == serial.save_state()


def test_field_pool_requires_native_backend() -> None:
    with pytest.raises(ValueError, match="native_opening"):
        StrongholdTacticalEnv(native_field_pool=native.NativeFieldPool(1))


def test_prep_batch_partial_failure_and_mixed_phases() -> None:
    mode = pinned_competitive_mode()[0]
    spec = TacticalMatchSpec("prep", mode, SEATS, 0.0, 0, 0.0)
    plan = tape(97330)

    class SameSeed(AsyncTacticalVecEnv):
        def _next_seed(self) -> int:
            return 97330

    pool = native.NativeFieldPool(2)
    with (
        closing(SameSeed(3, lambda *_: spec, native_opening=True, native_prep_pool=pool)) as vector,
        closing(StrongholdTacticalEnv(mode, controlled_seats=SEATS, native_opening=True)) as scalar,
    ):
        vector.reset_all()
        scalar.reset(97330)
        for entry in plan["picks"]:
            scalar.step(*entry["action"])
            vector.step_batch([1, 0, 2], np.tile(entry["action"], (3, 1)))
        buy = plan["prepTape"][0]["action"]
        with pytest.raises(TacticalBatchError) as caught:
            vector.step_batch([2, 0, 1], np.array([buy, [55, 0, 0], buy], dtype=np.int64))
        assert list(caught.value.failures) == [0]
        assert vector.pending_count == 2
        vector.submit_actions([0], np.array([buy], dtype=np.int64))
        results = vector.recv_ready(wait_all=True)
        assert [result.env_idx for result in results] == [0, 1, 2]
        first = scalar.step(*buy)
        for result in results:
            np.testing.assert_array_equal(result.next_obs_u8, first[0])
            assert result.info == {**first[-1], "env_label": "prep"}
        for entry in plan["prepTape"][1:] + plan["nextPrepTape"]:
            action = entry["action"]
            expected = scalar.step(*action)
            results = vector.step_batch([1, 2, 0], np.tile(action, (3, 1)))
            assert [result.env_idx for result in results] == [1, 2, 0]
            for result in results:
                np.testing.assert_array_equal(result.next_obs_u8, expected[0])
                assert (result.next_seat, result.reward, result.terminated) == expected[1:4]
                assert result.info == {**expected[-1], "env_label": "prep"}


def test_prep_pool_prevalidates_lengths_and_aliases_before_mutation() -> None:
    case = json.loads(gzip.decompress((RAW / "policy-normal.json.gz").read_bytes()))["cases"][0]
    match = native.NativeMatchOpening(case["mode"], case["seed"], case["seats"])
    for pick in case["tape"]:
        match.pick(pick["seat"], pick["band"])
    match.start_round_one()
    match.first_prep_wire()
    saved = match.save_state()
    pool = native.NativeFieldPool(2)
    with pytest.raises(ValueError, match="one action"):
        pool.step_preparations([match], [])
    with pytest.raises((RuntimeError, TypeError)):
        pool.step_preparations([match, match], [(7, 0, 0), (7, 0, 0)])
    assert match.save_state() == saved
