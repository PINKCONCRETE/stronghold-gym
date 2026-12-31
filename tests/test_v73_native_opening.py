"""Compare a seed-only native match opening with the frozen Match and its real player intents."""

import base64
import gzip
import json
from pathlib import Path

import pytest

native = pytest.importorskip("ash_battle_batch")
ARCHIVE = Path(__file__).resolve().parents[1] / "research/v7/raw/v73/match-opening.json.gz"


def test_seeded_openings_match_until_every_strategy_is_claimed() -> None:
    cases = json.loads(gzip.decompress(ARCHIVE.read_bytes()))["cases"]
    assert len({case["mode"] for case in cases}) == 26
    for case in cases:
        match = native.NativeMatchOpening(case["mode"], case["seed"], case["seats"])
        assert json.loads(match.setup()) == case["setup"], (case["mode"], case["seed"])
        assert json.loads(match.observation()) == case["states"][0]
        for idx, (action, expected, mask) in enumerate(
            zip(case["tape"], case["states"][1:], case["masks"], strict=True)
        ):
            assert match.primary_mask() == bytes.fromhex(mask)
            assert match.visible_wire() == base64.b64decode(case["wires"][idx])
            if action["t"] == "skip":
                match.skip(action["seat"])
            else:
                primary = 64 + case["states"][idx]["bands"].index(action["band"])
                match.step_primary(action["seat"], primary)
            assert json.loads(match.observation()) == expected, (case["mode"], case["seed"], action)
        first_round = match.start_round_one()
        assert json.loads(first_round) == case["roundOpening"], (case["mode"], case["seed"])
        assert match.start_round_one() == first_round
        if case["commandDraft"]:
            with pytest.raises(ValueError, match="command draft"):
                match.first_prep_wire()
        else:
            assert match.first_prep_wire() == base64.b64decode(case["firstPrep"])
            if case["purchase"]:
                buy = case["purchase"]
                assert match.buy(0, buy["slot"]) == base64.b64decode(buy["wire"])
                assert json.loads(match.purchase_state()) == buy["state"]
                saved = match.purchase_state()
                with pytest.raises(ValueError, match="slot unavailable"):
                    match.buy(0, buy["slot"])
                assert match.purchase_state() == saved
                if placement := case["placement"]:
                    assert match.place(
                        0, placement["hand"], placement["tile"], placement["dir"]
                    ) == base64.b64decode(placement["wire"])
                    assert json.loads(match.purchase_state()) == placement["state"]
            for seat, ready in enumerate(case["readies"]):
                wire = match.ready(seat)
                expected = ready["wire"]
                assert wire == (base64.b64decode(expected) if expected else None)
                assert json.loads(match.ready_snapshot()) == ready["state"]
            if case["fields"]:
                assert json.loads(match.normal_fields()) == case["fields"], (
                    case["mode"],
                    case["seed"],
                )
                assert json.loads(match.end_prep_snapshot()) == case["combatState"], (
                    case["mode"],
                    case["seed"],
                )
        with pytest.raises(ValueError, match="no active strategy decision"):
            match.pick(0, case["tape"][-1]["band"])


def test_invalid_strategy_preserves_the_live_decision() -> None:
    match = native.NativeMatchOpening("mode_multi_abyss", 601, 4)
    before = match.observation()
    state = json.loads(before)
    with pytest.raises(ValueError, match="no active strategy"):
        match.pick((state["active"] + 1) % 4, state["bands"][0])
    with pytest.raises(ValueError, match="unknown or inactive"):
        match.pick(state["active"], "unknown_band")
    assert match.observation() == before
    match.pick(state["active"], state["bands"][0])
    second = match.observation()
    with pytest.raises(ValueError, match="already selected"):
        match.pick(json.loads(second)["active"], state["bands"][0])
    assert match.observation() == second
    with pytest.raises(ValueError, match="incompatible seat count"):
        native.NativeMatchOpening("mode_single_5", 601, 4)


def test_ready_drives_native_normal_fields_from_seed_and_actions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import socket
    import subprocess

    def forbidden(*args: object, **kwargs: object) -> None:
        raise AssertionError("attempted a process or socket in the native match")

    monkeypatch.setattr(subprocess, "Popen", forbidden)
    monkeypatch.setattr(socket.socket, "connect", forbidden)
    cases = json.loads(gzip.decompress(ARCHIVE.with_name("policy-normal.json.gz").read_bytes()))[
        "cases"
    ]
    medic_cases = json.loads(
        gzip.decompress(ARCHIVE.with_name("r1-map-medics.json.gz").read_bytes())
    )["cases"]
    # The archived tapes predate crate and Caledo support. Both first fields now settle.
    boundaries = {
        439900: "R1 act3autochess_m04 n:p_1 construction: raw chess construction for "
        '"chess_char_1_07_a" (uid 4)',
        991337: "R1 act3autochess_m02 n:p_1 construction: raw chess construction for "
        '"chess_char_1_12_a" (uid 4)',
    }
    pool = native.NativeFieldPool(1)
    for case in [*cases, *medic_cases]:
        m = native.NativeMatchOpening(case["mode"], case["seed"], case["seats"])
        for pick in case["tape"]:
            m.pick(pick["seat"], pick["band"])
        m.start_round_one()
        m.first_prep_wire()
        with pytest.raises(ValueError, match="every seat ready"):
            m.normal_fields()
        for step in case["prepTape"]:
            seat = step["seat"]
            primary, tile, dir = step["action"]
            if primary == 63:
                m.ready(seat)
            elif primary < 5:
                m.buy(seat, primary)
            else:
                m.place(seat, primary - 37, tile, dir)
        assert json.loads(m.normal_fields()) == case["fields"]
        assert json.loads(m.end_prep_snapshot()) == case["combatState"]
        prepared = m.ready_snapshot()
        if case["seed"] in boundaries:
            assert case["checkpoint"]
            first = json.dumps(case["fields"][0]).encode()
            assert list(map(json.loads, pool.resolve_raw([first]))) == case["receipts"][:1]
            for _ in range(2):
                with pytest.raises(ValueError) as exc:
                    m.resolve_normal_fields()
                assert str(exc.value) == boundaries[case["seed"]]
                assert m.ready_snapshot() == prepared
        else:
            result = json.loads(m.resolve_normal_fields())
            assert result == case["receipts"]
            assert json.loads(m.resolve_normal_fields()) == result
            if case["checkpoint"] and case["seed"] == 97330:
                capture = json.loads(
                    gzip.decompress(ARCHIVE.with_name("97330-settlement.json.gz").read_bytes())
                )
                reference = capture["cases"][0]
                assert json.loads(m.resolve_post_combat()) == {
                    key: reference[key] for key in ("plan", "seatsAfter", "options", "uniteReceipt")
                }
                assert json.loads(m.settle_round_one()) == reference["settlement"]


def test_native_gym_draft_uses_no_worker_or_network(monkeypatch: pytest.MonkeyPatch) -> None:
    import socket
    import subprocess
    from contextlib import closing

    from ash_core.config import DEFAULT_GAME_VERSION
    from ash_rl.tactical_eval import evaluation_mode
    from ash_sim.tactical_env import StrongholdTacticalEnv

    def forbidden(*args: object, **kwargs: object) -> None:
        raise AssertionError("native opening attempted a process or socket")

    monkeypatch.setattr(subprocess, "Popen", forbidden)
    monkeypatch.setattr(socket.socket, "connect", forbidden)
    mode = evaluation_mode(DEFAULT_GAME_VERSION)
    with closing(
        StrongholdTacticalEnv(mode, controlled_seats=(0, 1, 2, 3), native_opening=True)
    ) as env:
        wire, seat, info = env.reset(97330)
        assert len(wire) == 20303 and info["decision_kind"] == "band"
        for primary in (65, 82, 67, 98):
            wire, following_seat, reward, terminated, info = env.step(primary)
            assert info["acting_seat"] == seat and not terminated and reward == 0.0
            seat = following_seat
        assert info["decision_kind"] == "prep"
        _, _, _, _, info = env.step(1)
        assert info["prep_steps"] == 1
        env.step(0)
        wire, _, _, _, info = env.step(46, 21, 2)
        assert info["prep_steps"] == 3 and len(wire) == 20303
        wire, seat, _, _, info = env.step(63)
        assert seat == 1 and info["acting_seat"] == 0 and info["prep_steps"] == 4
        wire, _, _ = env.reset(991337)
        assert len(wire) == 20303
