"""From actual seed and intents, compare the normal-to-unite handoff with frozen Match."""

import base64
import gzip
import hashlib
import json
import socket
import subprocess
from pathlib import Path
from typing import Any

import pytest

native = pytest.importorskip("ash_battle_batch")
RAW = Path(__file__).resolve().parents[1] / "research/v7/raw/v73"


def test_native_post_combat_from_seed_and_after_restore(monkeypatch: pytest.MonkeyPatch) -> None:
    def forbidden(*args: object, **kwargs: object) -> None:
        raise AssertionError("unexpected process or socket in native R1")

    monkeypatch.setattr(subprocess, "Popen", forbidden)
    monkeypatch.setattr(socket.socket, "connect", forbidden)
    truth = json.loads(gzip.decompress((RAW / "r1-handoff.json.gz").read_bytes()))
    following = json.loads(gzip.decompress((RAW / "r2-opening.json.gz").read_bytes()))
    next_by_seed = {case["seed"]: case for case in following["cases"]}
    for c in truth["cases"]:
        match = native.NativeMatchOpening(c["mode"], c["seed"], c["seats"])
        for pick in c["tape"]:
            match.pick(pick["seat"], pick["band"])
        match.start_round_one()
        match.first_prep_wire()
        for step in c["prepTape"]:
            seat = step["seat"]
            act, tile, direction = step["action"]
            if act < 5:
                match.buy(seat, act)
            elif act == 63:
                match.ready(seat)
            else:
                match.place(seat, act - 37, tile, direction)
        match.resolve_normal_fields()
        normal = match.save_state()
        expected = {key: c[key] for key in ("plan", "seatsAfter", "options", "uniteReceipt")}
        assert json.loads(match.resolve_post_combat()) == expected
        from_normal = native.NativeMatchOpening.from_snapshot(normal)
        assert match.resolve_post_combat() == from_normal.resolve_post_combat()
        assert match.save_state() == from_normal.save_state()
        after = native.NativeMatchOpening.from_snapshot(match.save_state())
        assert json.loads(after.resolve_post_combat()) == expected
        assert after.save_state() == match.save_state()
        assert json.loads(after.settle_round_one()) == c["settlement"]
        settled = native.NativeMatchOpening.from_snapshot(after.save_state())
        assert settled.settle_round_one() == after.settle_round_one()
        assert settled.save_state() == after.save_state()

        expected_next = next_by_seed[c["seed"]]
        assert json.loads(settled.start_after_settlement()) == expected_next["opening"]
        assert settled.next_prep_wire() == base64.b64decode(expected_next["wire"])
        live = json.loads(settled.save_state())["prepLive"]
        assert project_round_state(live, expected_next["prep"]) == expected_next["prep"]


def test_gym_round_handoff_rewards_and_checkpoints() -> None:
    from contextlib import closing

    from ash_core.config import DEFAULT_GAME_VERSION
    from ash_rl.tactical_eval import evaluation_mode
    from ash_sim.tactical_env import StrongholdTacticalEnv

    tapes = {
        r["seed"]: r
        for r in map(json.loads, (RAW / "r1-control-actions.jsonl").read_text().splitlines())
    }
    for row in map(json.loads, (RAW / "r2-gym.jsonl").read_text().splitlines()):
        mode = evaluation_mode(DEFAULT_GAME_VERSION)
        mode = mode.model_copy(update={"reward": mode.reward.model_copy(update=row["reward"])})
        with closing(
            StrongholdTacticalEnv(
                mode, controlled_seats=(0, 1, 2, 3), native_opening=True, exact_engine=row["exact"]
            )
        ) as env:
            tape = tapes[row["seed"]]
            env.reset(tape["seed"])
            for step in (tape["picks"] + tape["prepTape"])[:-1]:
                env.step(*step["action"])
            for expected in row["steps"]:
                checkpoint = env.save_state()
                observed = env.step(63)
                assert hashlib.sha256(observed[0].tobytes()).hexdigest() == expected["wire"]
                assert list(observed[1:]) == expected["reply"]
                after = env.save_state()
                env.restore_state(checkpoint)
                resumed = env.step(63)
                assert resumed[0].tobytes() == observed[0].tobytes()
                assert resumed[1:] == observed[1:]
                assert env.save_state() == after
            # Both tapes now clear R2, including the enemy_10083_hlbird wave.
            expected_frontier = "R3 adaptation choice before prep"
            with pytest.raises(ValueError, match=expected_frontier):
                env.step(63)
            blocked = env.save_state()
            env.restore_state(blocked)
            with pytest.raises(ValueError, match=expected_frontier):
                env.step(63)
            assert env.save_state() == blocked


def project_round_state(observed: dict[str, Any], template: dict[str, Any]) -> dict[str, Any]:
    base = {k: observed[k] for k in template if k != "seats"}
    base["seats"] = [
        {k: p.get(k) for k in s} for p, s in zip(observed["seats"], template["seats"], strict=True)
    ]
    return base


def test_small_bc_second_prep() -> None:
    from contextlib import closing

    from ash_rl.competitive_rollout import pinned_competitive_mode
    from ash_sim.tactical_env import StrongholdTacticalEnv

    root = RAW
    oracle = json.loads(gzip.decompress((root / "r2-small-bc-prep.json.gz").read_bytes()))["cases"][
        0
    ]
    tape = next(
        x
        for x in map(
            json.loads, (RAW / "native-gym-draft.jsonl").read_text(encoding="utf-8").splitlines()
        )
        if x["seed"] == oracle["seed"]
    )
    mode, _, _ = pinned_competitive_mode()
    with closing(
        StrongholdTacticalEnv(
            mode, controlled_seats=(0, 1, 2, 3), exact_engine=True, native_opening=True
        )
    ) as env:
        env.reset(tape["seed"])
        for step in tape["picks"] + tape["prepTape"]:
            env.step(*step["action"])
        for t, r in zip(oracle["turns"], tape["nextPrepTape"], strict=True):
            assert t["action"] == r["action"] and t["seat"] == r["seat"]
            out = env.step(*r["action"])
            assert hashlib.sha256(out[0].tobytes()).hexdigest() == r["after"]
            assert list(out[1:]) == r["reply"]
            state = json.loads(env.save_state())["match"]
            got = project_round_state(state["prepLive"], t["state"])
            assert got == t["state"]
            assert state["uidSeq"] == t["uidSeq"] and state["stock"] == [n for _, n in t["stock"]]


def test_second_round_fields_and_cumulative_settlement() -> None:
    from contextlib import closing

    from ash_core.config import DEFAULT_GAME_VERSION
    from ash_rl.competitive_rollout import pinned_competitive_mode
    from ash_rl.tactical_eval import evaluation_mode
    from ash_sim.tactical_env import StrongholdTacticalEnv

    cases = json.loads(gzip.decompress((RAW / "r2-fields.json.gz").read_bytes()))["cases"]
    tapes = {
        r["seed"]: r
        for file in ["native-gym-draft.jsonl", "r1-control-actions.jsonl"]
        for r in map(json.loads, (RAW / file).read_text(encoding="utf-8").splitlines())
    }
    for case in cases:
        tape = tapes[case["seed"]]
        mode = (
            pinned_competitive_mode()[0]
            if tape.get("checkpoint")
            else evaluation_mode(DEFAULT_GAME_VERSION)
        )
        with closing(
            StrongholdTacticalEnv(
                mode, controlled_seats=(0, 1, 2, 3), exact_engine=True, native_opening=True
            )
        ) as env:
            env.reset(case["seed"])
            for step in tape["picks"] + tape["prepTape"] + tape.get("nextPrepTape", []):
                env.step(*step["action"])
            match = native.NativeMatchOpening.from_snapshot(
                json.dumps(json.loads(env.save_state())["match"]).encode()
            )
        while (seat := match.prep_seat()) is not None:
            match.ready(seat)
        assert json.loads(match.normal_fields()) == case["fields"]
        snapshot = json.loads(match.end_prep_snapshot())
        reference = case["endPrep"]
        assert snapshot["rng"] == reference["rng"]
        for actual, expected in zip(snapshot["seats"], reference["seats"], strict=True):
            for key in (
                "ready",
                "funds",
                "round",
                "shop",
                "command",
                "layers",
                "bonds",
                "counters",
                "hand",
                "temp",
                "board",
            ):
                assert actual[key] == expected[key], (case["seed"], key)
        # All twelve specs are checked above. This fixture also has an accepted
        # four-field terminal and cumulative Match settlement for the control seed.
        if case["seed"] != 97319:
            continue
        receipts = json.loads(match.resolve_normal_fields())
        assert receipts == case["receipts"]
        post = json.loads(match.resolve_post_combat())
        assert {k: post[k] for k in ("plan", "options", "uniteReceipt")} == {
            k: case[k] for k in ("plan", "options", "uniteReceipt")
        }
        assert json.loads(match.settle_round_one()) == case["settlement"]
        assert json.loads(match.start_after_settlement()) == case["nextOpening"]
        assert case["nextPhase"] == "SP_DRAFT"
        with pytest.raises(ValueError, match="R3 adaptation choice"):
            match.next_prep_wire()
