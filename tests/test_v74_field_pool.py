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
# First R2 observations from replaying public actions through the pinned Node Gym.
PUBLIC_WIRES = {
    200009: "b3d022285be3d21c05a2f3972bdcaeb4921e25ed371f81cb3d1ddeb302c48e5d",
    200164: "70fbea2c75c0934be7c8115c68d8bd69b3655a519fc0dbe22ef82300fb129b3c",
    200059: "57e3f3ee3cdec399418d847200be48b207be220aba05dded6f2e1c666d051177",
    200060: "94545446095a26bd0497816e203c7ea41c72824eaf2b3498c6d4277d3a1783f7",
}
R2_WIRES = {
    **PUBLIC_WIRES,
    439900: "69a7ed9187ed242152a9078ad77ce6ad1e708ca7be588ced68e04bad3fa59dbb",
    991337: "8ad256265c986edcec9a86318213d5dc089700c8a80e09c5c79c749b7f81bc10",
}
# All 1,024 original first rounds now pass. Vary only the first draft
# choice to exercise an unsupported band in two different seats.
NEGATIVE_PICKS = {200050: 115, 200109: 115}
R1_ERRORS = {
    200050: (
        'R1 act3autochess_m06 n:p_2 construction: raw band registration "act1autochess_band13_buff"'
    ),
    200109: (
        'R1 act3autochess_m06 n:p_3 construction: raw band registration "act1autochess_band13_buff"'
    ),
}


def public_tape(seed: int) -> list[list[int]]:
    archive = RAW.parent / "v75" / "audit-1024.json.gz"
    rows = json.loads(gzip.decompress(archive.read_bytes()))["cases"]
    actions = [
        list(map(int, action))
        for action in next(row["tape"] for row in rows if row["seed"] == seed)
    ]
    if seed in NEGATIVE_PICKS:
        assert actions[0] == [65, 0, 0]
        actions[0][0] = NEGATIVE_PICKS[seed]
    return actions


def tape(seed: int) -> dict[str, Any]:
    rows = (RAW / "native-gym-draft.jsonl").read_text(encoding="utf-8").splitlines()
    return next(row for row in map(json.loads, rows) if row["seed"] == seed)


def replay_first_round(seed: int, primary_pick: int) -> Any:
    actions = public_tape(seed)
    actions[0][0] = primary_pick
    match = native.NativeMatchOpening("mode_multi_abyss", seed, 4)
    for primary, tile, direction in actions:
        if primary >= 64:
            match.draft_step(json.loads(match.observation())["active"], primary)
            continue
        seat = match.prep_seat()
        if primary == 63:
            match.ready(seat)
        elif primary == 7:
            match.freeze(seat)
        elif primary < 5:
            match.buy(seat, primary)
        else:
            assert 37 <= primary < 55
            match.place(seat, primary - 37, tile, direction)
    return match


def test_spend_progress_resolves_in_parallel() -> None:
    # The previous rejection fixture has a valid spend counter. The digest
    # covers all four R1 receipts checked with tests/field_parity.mjs.
    game = replay_first_round(200050, 97)
    expected = game.resolve_normal_fields()
    digest = hashlib.sha256(expected).hexdigest()
    assert digest == "3d6192dbe7f45ad7d0b04bf1259a733469fb41e3ae53c93883d94a267c50da69"
    concurrent = replay_first_round(200050, 97)
    assert native.NativeFieldPool(2).resolve_opening(concurrent) == expected
    assert concurrent.save_state() == game.save_state()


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
        expected = serial.resolve_normal_fields()
        assert json.loads(expected) == case["receipts"]
        for _ in range(2):
            assert pool.resolve_opening(match) == expected
            assert match.save_state() == serial.save_state()

    for seed, reason in R1_ERRORS.items():
        match = replay_first_round(seed, NEGATIVE_PICKS[seed])
        saved = match.save_state()
        prepared = match.ready_snapshot()
        for _ in range(2):
            with pytest.raises(ValueError) as serial_error:
                match.resolve_normal_fields()
            assert str(serial_error.value) == reason
            assert match.ready_snapshot() == prepared
            with pytest.raises(ValueError) as error:
                pool.resolve_opening(match)
            assert str(error.value) == reason
            assert match.save_state() == saved


def test_shared_pool_across_concurrent_matches_and_failed_ready() -> None:
    seeds = (97330, 200050, 439900, 200109, 991337, *PUBLIC_WIRES)
    steps = []
    for seed in seeds:
        if seed in R1_ERRORS or seed in PUBLIC_WIRES:
            steps.append(public_tape(seed))
        else:
            plan = tape(seed)
            steps.append([step["action"] for step in plan["picks"] + plan["prepTape"]])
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
                active, np.array([steps[idx][offset] for idx in active], dtype=np.int64)
            )
        ready = np.array([plan[-1] for plan in steps], dtype=np.int64)
        with pytest.raises(TacticalBatchError) as error:
            vector.step_batch(range(len(seeds)), ready)
        assert {idx: str(exc) for idx, exc in error.value.failures.items()} == {
            idx: R1_ERRORS[seeds[idx]] for idx in (1, 3)
        }
        results = vector.recv_ready(wait_all=True)
        assert [result.env_idx for result in results] == [0, 2, 4, 5, 6, 7, 8]
        for result in results:
            digest = hashlib.sha256(result.next_obs_u8.tobytes()).hexdigest()
            seed = seeds[result.env_idx]
            assert digest == (
                R2_WIRES[seed] if seed in R2_WIRES else tape(seed)["readyTransitions"][3]["after"]
            )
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
