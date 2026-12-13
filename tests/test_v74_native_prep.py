"""Exercise alternative legal actions, not just the archived policy's chosen path."""

import json
import os
from contextlib import ExitStack, closing
from pathlib import Path

import numpy as np
import pytest
import torch
from numpy.typing import NDArray

from ash_core.tactical_schema import (
    TACTICAL_EQUIP_BASE,
    TACTICAL_PLACE_BASE,
    TACTICAL_READY,
    TACTICAL_REFRESH,
    is_place_primary,
    unpack_tactical_binary_batch,
)
from ash_rl.competitive_rollout import pinned_competitive_mode
from ash_rl.stronghold_bench import SUITE
from ash_sim.native_opening import BENCH_SEEDS
from ash_sim.tactical_env import (
    AsyncTacticalVecEnv,
    StrongholdTacticalEnv,
    TacticalBatchError,
    TacticalMatchSpec,
)

batch_module = pytest.importorskip("ash_battle_batch")

RAW = Path(__file__).resolve().parents[1] / "research/v7/raw/v73"
SEATS = (0, 1, 2, 3)
Action = tuple[int, int, int]


def actions(seed: int) -> list[Action]:
    rows = (RAW / "native-gym-draft.jsonl").read_text(encoding="utf-8").splitlines()
    tape = next(row for row in map(json.loads, rows) if row["seed"] == seed)
    steps = tape["picks"] + tape["prepTape"] + tape["nextPrepTape"]
    if tape["firstUnsupported"].startswith("R1 "):
        assert steps[-1]["action"] == tape["nextPrepAction"]
        steps.pop()
    return [tuple(step["action"]) for step in steps]


def environment(*, native: bool, exact: bool = True) -> StrongholdTacticalEnv:
    return StrongholdTacticalEnv(
        pinned_competitive_mode()[0],
        controlled_seats=SEATS,
        native_opening=native,
        exact_engine=exact,
    )


def check_branch(
    native: StrongholdTacticalEnv,
    oracle: StrongholdTacticalEnv | None,
    seed: int,
    prefix: list[Action],
    action: Action,
) -> NDArray[np.uint8]:
    context = f"seed={seed}, step={len(prefix)}, action={action}"
    actual = native.step(*action)
    assert actual[4]["exec_ok"], context
    if oracle is not None:
        oracle.reset(seed)
        for previous in prefix:
            oracle.step(*previous)
        expected = oracle.step(*action)
        np.testing.assert_array_equal(actual[0], expected[0], err_msg=context)
        assert actual[1:] == expected[1:], context
    return actual[0]


@pytest.mark.parametrize(
    ("seed", "states", "primaries", "targets"),
    [(97330, 72, 679, 40), (439900, 27, 159, 4), (991337, 28, 164, 4)],
)
def test_each_advertised_prep_primary_from_policy_snapshots(
    seed: int, states: int, primaries: int, targets: int
) -> None:
    with ExitStack() as stack:
        native = stack.enter_context(closing(environment(native=True)))
        oracle = None
        if os.environ.get("ASH_PREP_ORACLE") == "1":
            oracle = stack.enter_context(closing(environment(native=False)))
        native.reset(seed)
        visited = branches = equipped = 0
        prefix: list[Action] = []
        for step in actions(seed):
            wire, _, _, _, info = native.step(*step)
            prefix.append(step)
            if info["decision_kind"] != "prep":
                continue
            visited += 1
            masks = unpack_tactical_binary_batch(wire[None, :], torch.device("cpu"))
            snapshot = native.save_state()
            for primary in masks["primary_mask"][0].nonzero().flatten().tolist():
                if primary == TACTICAL_READY:
                    continue
                slot = 0
                if is_place_primary(primary):
                    tiles = masks["place_tile_mask"][0, primary - TACTICAL_PLACE_BASE]
                    slot = int(tiles.nonzero()[0].item())
                action = (primary, slot, 0)
                result = check_branch(native, oracle, seed, prefix, action)
                branches += 1
                if primary < TACTICAL_REFRESH:
                    after = unpack_tactical_binary_batch(result[None, :], torch.device("cpu"))
                    bought = native.save_state()
                    for item, target in after["equip_target_mask"][0].nonzero().tolist():
                        equip = (TACTICAL_EQUIP_BASE + item, target, 0)
                        check_branch(native, oracle, seed, [*prefix, action], equip)
                        equipped += 1
                        native.restore_state(bought)
                native.restore_state(snapshot)
        assert (visited, branches, equipped) == (states, primaries, targets)


@pytest.mark.parametrize(
    ("seed", "prefix", "branch"),
    [
        (97330, 6, [(16, 0, 0), (5, 0, 0)]),
        (439900, 7, [(55, 0, 0), (8, 0, 0)]),
        (991337, 8, [(18, 0, 0), (5, 0, 0)]),
        (97330, 32, [(6, 0, 0), (5, 0, 0), (63, 0, 0)]),
        (97330, 4, [(7, 0, 0)] + [(63, 0, 0)] * 4),
        (97330, 4, [(3, 0, 0), (30, 0, 0)]),
        (97330, 5, [(3, 0, 0), (36, 9, 0), (46, 21, 2)]),
        (97330, 32, [(3, 0, 0), (36, 10, 0), (18, 0, 0), (5, 0, 0)]),
        (97330, 53, [(3, 0, 0), (36, 10, 0)]),
        (439900, 12, [(3, 0, 0), (36, 9, 0)]),
    ],
)
def test_alternative_branch_matches_node(seed: int, prefix: int, branch: list[Action]) -> None:
    with closing(environment(native=True)) as native, closing(environment(native=False)) as oracle:
        native.reset(seed)
        oracle.reset(seed)
        for index, action in enumerate(actions(seed)[:prefix] + branch):
            expected = oracle.step(*action)
            assert expected[4]["exec_ok"], (index, action)
            actual = native.step(*action)
            np.testing.assert_array_equal(actual[0], expected[0], err_msg=f"{index}: {action}")
            assert actual[1:] == expected[1:]


@pytest.mark.parametrize(
    ("missing", "error"), [("command", "command upgrade"), ("lp", "missing seat LP")]
)
def test_late_prep_failure_restores_all_fields(missing: str, error: str) -> None:
    game = batch_module.NativeMatchOpening("mode_multi_abyss", 200001, 4)
    seat = json.loads(game.observation())["active"]
    for primary in (65, 82, 67, 98):
        _, seat, _, _ = game.draft_step(seat, primary)
    for bought in (False, True):
        if bought:
            game.buy(seat, 0)
        checkpoint = json.loads(game.save_state())
        del checkpoint["prepLive"]["seats"][seat][missing]
        broken = batch_module.NativeMatchOpening.from_snapshot(json.dumps(checkpoint).encode())
        original = broken.save_state()
        # Fail after staging inventory, shop, move and bond changes. Both the
        # command check and the final observation may reject the candidate.
        with pytest.raises(ValueError, match=error):
            if bought:
                broken.place(seat, 9, 11, 0)
            else:
                broken.buy(seat, 0)
        assert broken.save_state() == original


def test_duplicate_operators_keep_purchase_layers_after_failed_actions_and_restore() -> None:
    # The first seat buys and deploys two copies of the same base operator.
    seed = 200001
    game = batch_module.NativeMatchOpening("mode_multi_abyss", seed, 4)
    with closing(environment(native=False)) as oracle:
        _, seat, _ = oracle.reset(seed)
        for primary in (65, 82, 67, 98):
            wire, seat, _, _ = game.draft_step(seat, primary)
            expected = oracle.step(primary)
            assert (wire, seat) == (expected[0].tobytes(), expected[1])
        # The first buy retires the restored map. The second one may reuse it,
        # but every bond row must agree with a clean rebuild, including absent keys.
        checkpoint = json.loads(game.save_state())
        bonds = checkpoint["prepLive"]["seats"][seat]["bonds"]
        bonds["unknown"] = {}
        bonds["indomShip"].update(harmony=1, count=9)
        del bonds["steadShip"]["tier"]
        dirty = batch_module.NativeMatchOpening.from_snapshot(json.dumps(checkpoint).encode())
        for primary in (0, 1):
            expected_wire = oracle.step(primary)[0].tobytes()
            for match in (game, dirty):
                assert match.buy(seat, primary) == expected_wire
            assert game.save_state() == dirty.save_state()
        saved = game.save_state()
        with pytest.raises(ValueError, match="slot unavailable"):
            game.buy(seat, 1)
        assert game.save_state() == saved
        with pytest.raises(ValueError, match="empty place source"):
            game.place(seat, 0, 11, 0)
        assert game.save_state() == saved
        restored = batch_module.NativeMatchOpening.from_snapshot(saved)
        for source, tile, direction in ((8, 11, 0), (9, 12, 3)):
            wire = oracle.step(TACTICAL_PLACE_BASE + source, tile, direction)[0].tobytes()
            for match in (game, restored, dirty):
                assert match.place(seat, source, tile, direction) == wire
            assert game.save_state() == restored.save_state() == dirty.save_state()
        state = json.loads(game.purchase_state())
        assert [p["id"] for p in state["board"] if p] == ["chess_char_1_10_a"] * 2
        for key in ("indomShip", "steadShip"):
            assert state["bonds"][key] == {"active": False, "tier": 0, "count": 1, "layers": 2}
        # Board slots follow UID order. The first copy moves from 12 to 11.
        expected_wire = oracle.step(TACTICAL_PLACE_BASE + 10, 11, 0)[0].tobytes()
        assert game.place(seat, 10, 11, 0) == expected_wire
        swapped = game.save_state()
        with pytest.raises(ValueError, match="consumed or revisited"):
            game.place(seat, 10, 12, 1)
        assert game.save_state() == swapped


def test_invalid_inventory_operations_leave_snapshot_unchanged() -> None:
    with closing(environment(native=True)) as native:
        native.reset(97330)
        for step in actions(97330)[:5]:
            native.step(*step)
        saved = native.save_state()
        for primary in (6, 17, 18, 26, 36, 55):
            with pytest.raises(ValueError):
                native.step(primary)
            assert native.save_state() == saved


@pytest.mark.parametrize("mixed", [False, True])
def test_pool_reset_preserves_slots_specs_and_held_observations(mixed: bool) -> None:
    mode = pinned_competitive_mode()[0]
    calls: list[tuple[int, int]] = []

    def make_spec(index: int, seed: int) -> TacticalMatchSpec:
        calls.append((index, seed))
        return TacticalMatchSpec(str(index) if mixed else "group", mode, SEATS, 0.0, 0, 0.0)

    vector = AsyncTacticalVecEnv(
        4,
        make_spec,
        base_seed=97330,
        native_opening=True,
        native_prep_pool=batch_module.NativeFieldPool(3),
    )
    with closing(vector), closing(environment(native=True, exact=False)) as scalar:
        retained = []
        for repeat in range(3):
            rows = vector.reset_all()
            assert len(rows) == 4
            for i, (index, seat, frame, info, spec) in enumerate(rows):
                seed = 97330 + repeat * 4 + i
                expected, active, details = scalar.reset(seed)
                assert (index, seat) == (i, active)
                assert info == dict(details, env_label=spec.mode_label)
                retained.append((frame, expected))
            vector.step_observations(range(4), np.array([[64, 0, 0]] * 4, dtype=np.int64))
        for frame, expected in retained:
            np.testing.assert_array_equal(frame, expected)
    assert calls == [(i % 4, 97330 + i) for i in range(12)]


def test_batch_validates_every_normalized_seed_before_replacing_matches() -> None:
    spec = TacticalMatchSpec("group", pinned_competitive_mode()[0], SEATS, 0.0, 0, 0.0)
    vector = AsyncTacticalVecEnv(
        3,
        lambda *_: spec,
        base_seed=(2**32 + 2_100_000_097),
        native_opening=True,
        native_prep_pool=batch_module.NativeFieldPool(2),
    )
    with closing(vector):
        first = vector.reset_all()
        with pytest.raises(ValueError, match="Reserved"):
            vector.reset_all()
        result = vector.step_batch(range(3), np.array([[64, 0, 0]] * 3, dtype=np.int64))
        with closing(environment(native=True, exact=False)) as scalar:
            for row, step in zip(first, result, strict=True):
                scalar.reset(row[3]["seed"])
                np.testing.assert_array_equal(step.next_obs_u8, scalar.step(64)[0])


def test_observations_only_keeps_bytes_and_consumes_seat_rewards_through_r2() -> None:
    spec = TacticalMatchSpec("native", pinned_competitive_mode()[0], SEATS, 0.0, 0, 0.0)
    vector = AsyncTacticalVecEnv(
        1,
        lambda *_: spec,
        base_seed=97330,
        native_opening=True,
        native_prep_pool=batch_module.NativeFieldPool(2),
    )
    with closing(vector), closing(environment(native=True, exact=False)) as scalar:
        vector.reset_all()
        _, seat, _ = scalar.reset(97330)
        retained = []
        for step, action in enumerate(actions(97330)[:48]):
            batch = np.array([action], dtype=np.int64)
            expected, next_seat, reward, done, _ = scalar.step(*action)
            if step in (12, 24, 33, 37, 41, 47):
                result = vector.step_batch([0], batch)[0]
                assert (result.acting_seat, result.next_seat) == (seat, next_seat)
                assert (result.reward, result.terminated) == (reward, done)
                actual = result.next_obs_u8
            else:
                actual = vector.step_observations([0], batch)[0]
                if step != 31:
                    assert not actual.flags.writeable
                retained.append((actual, expected))
            np.testing.assert_array_equal(actual, expected)
            seat = next_seat
        assert vector.pending_count == 0
        for view, original in retained:
            np.testing.assert_array_equal(view, original)


@pytest.mark.parametrize("method", ["async", "blocking", "frames"])
def test_mixed_failure_preserves_uncollected_successes(method: str) -> None:
    spec = TacticalMatchSpec("native", pinned_competitive_mode()[0], SEATS, 0.0, 0, 0.0)
    pool = AsyncTacticalVecEnv(
        3,
        lambda *_: spec,
        base_seed=97330,
        native_opening=True,
        native_prep_pool=batch_module.NativeFieldPool(2) if method == "frames" else None,
    )
    with closing(pool):
        pool.reset_all()
        batch = np.array([[0, 0, 0], [64, 0, 0], [1, 0, 0]], dtype=np.int64)
        with pytest.raises(TacticalBatchError) as caught:
            if method == "frames":
                pool.step_observations([2, 1, 0], batch)
            elif method == "blocking":
                pool.step_batch([2, 1, 0], batch)
            else:
                pool.submit_actions([2, 1, 0], batch)
                pool.recv_ready(wait_all=True)
        assert set(caught.value.failures) == {0, 2}
        assert pool.pending_count == 1
        with pytest.raises(RuntimeError, match="outstanding"):
            pool.submit_actions([1], batch[1:2])
        pool.submit_actions([0, 2], np.repeat(batch[1:2], 2, axis=0))
        results = pool.recv_ready(wait_all=True)
        assert [result.env_idx for result in results] == [0, 1, 2]
        assert pool.recv_ready() == []
        with closing(environment(native=True, exact=False)) as scalar:
            for result in results:
                scalar.reset(97330 + result.env_idx)
                np.testing.assert_array_equal(result.next_obs_u8, scalar.step(64)[0])


def test_training_rejects_normalized_puzzle_seeds_without_resetting() -> None:
    points = json.loads(SUITE.read_bytes()).values()
    assert {entry["point"]["seed"] for entry in points} == BENCH_SEEDS
    with closing(environment(native=True, exact=False)) as training:
        training.reset(97330)
        snapshot = training.save_state()
        for seed in BENCH_SEEDS:
            for offset in (0, 2**32, -(2**32)):
                with pytest.raises(ValueError, match="Reserved"):
                    training.reset(seed + offset)
                assert training.save_state() == snapshot
    with closing(environment(native=True)) as exact:
        for seed in BENCH_SEEDS:
            assert exact.reset(seed)[2]["seed"] == seed
