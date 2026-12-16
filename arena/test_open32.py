"""Protocol checks and a self-contained four-seat replay."""

import json

import pytest
from panel import GAMES, START
from render import WEB
from suites import BONDS, FROZEN, OFFICIAL, QUICK
from team import PROTOCOL, instrumented, play, read, read_events


def test_public_bundle():
    js = (WEB / "board.js").read_text(encoding="utf-8").strip()
    data = json.loads(js.removeprefix("window.BENCH = ").removesuffix(";"))
    assert data["entries"] == []
    assert data["frozen"] == list(FROZEN)
    assert data["bonds"] == BONDS
    assert data["official"] == OFFICIAL
    assert len(FROZEN) == 256 and not set(FROZEN).intersection(QUICK)
    assert len(BONDS) == 26 and sum(v[1] for v in BONDS.values()) == 10
    assert data["start"] == START
    assert {k: len(v["options"]) for k, v in data["tasks"].items()} == {
        "facing": 6,
        "economy": 3,
        "alliance_defense": 5,
        "r14_equip": 8,
    }
    assert not (WEB / "results").exists()
    assert not (WEB / "archive").exists()


def protocol_lines():
    return [
        json.dumps(
            dict(
                seed=seed,
                controlled_seats=list(range(4)),
                protocol=PROTOCOL,
                actions=[[0, 63, 0, 0]],
            )
        ).encode()
        for seed in range(START, START + GAMES)
    ]


def test_complete_seed_panel(tmp_path):
    path = tmp_path / "panel.jsonl"
    path.write_bytes(b"\n".join(protocol_lines()))
    assert list(read(path)) == list(range(START, START + GAMES))


@pytest.mark.parametrize(
    "change",
    [
        "partial",
        "duplicate",
        "wrong_key",
        "old",
        "seat",
        "bool",
        "range",
        "wrong_actor",
        "float",
        "nested",
    ],
)
def test_reject_bad_inputs(tmp_path, change):
    lines = protocol_lines()
    r = json.loads(lines[0])
    if change == "partial":
        lines.pop()
    elif change == "duplicate":
        lines[-1] = lines[0]
    elif change == "wrong_key":
        lines[-1] = b'{"seed":0,' + lines[-1][1:]
    elif change == "old":
        r["protocol"] = "other"
    elif change == "seat":
        r["controlled_seats"] = [0]
    elif change == "bool":
        r["actions"][0][1] = True
    elif change == "range":
        r["actions"][0][2] = 36
    elif change == "wrong_actor":
        r["actions"][0][0] = 4
    elif change == "float":
        r["actions"][0][2] = 3.5
    elif change == "nested":
        r["actions"][0][3] = [0]
    lines[0] = json.dumps(r).encode()
    path = tmp_path / "invalid.jsonl"
    path.write_bytes(b"\n".join(lines))
    with pytest.raises(ValueError):
        read(path)


def test_replay_does_not_trust_claimed_outcome():
    with instrumented() as runtime:
        r = play(runtime, START, lineup=["custom"] * 4)
        assert {a[0] for a in r["actions"]} == set(range(4))
        with pytest.raises(ValueError, match="wrong actor"):
            play(runtime, START, actions=r["actions"][:1])
        assert play(runtime, START, actions=r["actions"]) == r


def test_frozen_seed_panel(tmp_path):
    path = tmp_path / "official.jsonl"
    rows = [
        dict(seed=seed, controlled_seats=list(range(4)), protocol=OFFICIAL, actions=[[0, 63, 0, 0]])
        for seed in FROZEN
    ]

    def save(items):
        path.write_text("\n".join(json.dumps(r) for r in items), encoding="utf-8")

    save(reversed(rows))
    assert set(read(path)) == set(FROZEN)
    for bad in (
        rows[:-1],
        rows[:-1] + rows[:1],
        [dict(rows[0], seed=START), *rows[1:]],
        [*rows[:-1], dict(rows[-1], protocol=PROTOCOL)],
    ):
        save(bad)
        with pytest.raises(ValueError):
            read(path)


def test_active_layer_counts(tmp_path):
    path = tmp_path / "counters.jsonl"
    row = dict(
        seed=START,
        kind="boss",
        active=[12, None, 0, 7],
        gate=19,
        byBond=[{"victoriaShip": 8, "skillfulShip": 4}, None, {}, {"yanShip": 7}],
    )
    path.write_text(json.dumps(row), encoding="utf-8")
    assert read_events(path, START)[0]["gate"] == 19
    for bad in (
        dict(row, gate=18),
        dict(row, byBond=[{}, None, {}, {}]),
        dict(row, byBond=[{"yanShip": 12}, {}, {}, {"yanShip": 7}]),
        dict(row, byBond=[{"wrongShip": 12}, None, {}, {"yanShip": 7}]),
    ):
        path.write_text(json.dumps(bad), encoding="utf-8")
        with pytest.raises(ValueError):
            read_events(path, START)


def test_published_pins_and_legacy_contract():
    from ash_rl.competitive_rollout import pinned_competitive_mode
    from suites import LEGACY_PINS

    raw = (WEB / "board.js").read_text(encoding="utf-8").strip()
    data = json.loads(raw.removeprefix("window.BENCH = ").removesuffix(";"))
    assert (data["rules"], data["encoding"]) == pinned_competitive_mode()[1:]
    assert tuple(map(tuple, data["legacyPins"])) == LEGACY_PINS
    assert len(set(LEGACY_PINS)) == 2
    assert (data["rules"], data["encoding"]) not in LEGACY_PINS
    for pins in LEGACY_PINS:
        with pytest.raises(ValueError, match="Unknown or mixed rule pins"):
            with instrumented(replay_pins=(pins[0], data["encoding"])):
                pytest.fail("Historical rules accepted with a different encoder")


def test_only_historical_receipts_restore_the_omitted_skill_choice(monkeypatch):
    import numpy as np
    from suites import LEGACY_PINS

    from ash_core.tactical_schema import TACTICAL_DTYPE
    from ash_rl.live_state import hash_entity_id

    # A host environment variable must not change a new run's observation.
    monkeypatch.setenv("OPEN32_LEGACY_DRAFTS", "1")
    for pins in (None, *LEGACY_PINS):
        with instrumented(replay_pins=pins) as (env, *_):
            frame, actor, _ = env.reset(57)
            for _ in range(4):
                obs = frame.view(TACTICAL_DTYPE)[0]
                action = 64
                if actor == 0:
                    action += int(
                        np.flatnonzero(obs["choice_ids"] == hash_entity_id("band_random")).item()
                    )
                frame, actor, _, _, info = env.step(action)
                assert info["exec_ok"]
            assert env.decision_state()["own"]["commandDraft"]["choiceId"] == "skill_change_2"
            mask = frame.view(TACTICAL_DTYPE)[0]["primary_mask"]
            if pins is None:
                assert np.flatnonzero(mask).tolist() == [64, 65]
            else:
                assert not mask[64:].any()


def test_accelerated_stage_log_matches_reference():
    with instrumented("reference") as reference:
        original = play(reference, START, ["center"] * 4)
    with instrumented("fast") as accelerated:
        actual = play(accelerated, START, actions=original["actions"])
    assert original == actual
