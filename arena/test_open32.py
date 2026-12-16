"""Fast publication checks. Full replay: python arena/render.py."""

import hashlib
import json
from contextlib import closing

import pytest
from panel import GAMES, START
from render import ENTRIES, WEB
from verify import replay, validate

from ash_rl.competitive_rollout import pinned_competitive_mode
from ash_sim.tactical_env import StrongholdTacticalEnv


def board():
    js = (WEB / "board.js").read_text(encoding="utf-8").strip()
    return json.loads(js.removeprefix("window.BENCH = ").removesuffix(";"))


def scan():
    return (WEB / "results/scan.jsonl").read_bytes().splitlines()


def test_bundle_matches_receipts():
    data = board()
    assert (data["size"], data["start"]) == (GAMES, START)
    assert {row["id"] for row in data["entries"]} == set(ENTRIES)
    for item in data["entries"]:
        raw = (WEB / "results" / (item["id"] + ".jsonl")).read_bytes().replace(b"\r\n", b"\n")
        rows = validate(raw, data["rules"], data["encoding"])
        assert item["sha256"] == hashlib.sha256(raw).hexdigest()
        assert [g["seed"] for g in item["games"]] == list(range(START, START + GAMES))
        for game in item["games"]:
            row = rows[game["seed"]]
            own = row["seats"][row["learner_seat"]]
            assert game == dict(
                seed=row["seed"],
                seat=row["learner_seat"],
                actions=len(row["actions"]),
                alive=own["alive"],
                boss=own["reached_boss"],
                damage=own["damage"],
                total=own["total_damage"],
                win=row["victory"],
            )


@pytest.mark.parametrize(
    "change",
    [
        "partial",
        "duplicate",
        "wrong_key",
        "stale",
        "seat",
        "count",
        "fraction",
        "bool",
        "range",
        "wrong_actor",
    ],
)
def test_reject_bad_inputs(change):
    data = board()
    lines = scan()
    r = json.loads(lines[0])
    if change == "partial":
        lines.pop()
    elif change == "duplicate":
        lines[-1] = lines[0]
    elif change == "wrong_key":
        lines[-1] = b'{"seed":0,' + lines[-1][1:]
    elif change == "stale":
        r["encoding"] = "different"
    elif change == "seat":
        r["controlled_seats"] = [0, 1]
    elif change == "count":
        r["decisions"] += 1
    elif change == "fraction":
        r["actions"][0][1] = 0.5
    elif change == "bool":
        r["actions"][0][1] = False
    elif change == "range":
        r["actions"][0][2] = 36
    elif change == "wrong_actor":
        r["actions"][0][0] = 3
    lines[0] = json.dumps(r).encode()
    with pytest.raises(ValueError):
        validate(b"\n".join(lines), data["rules"], data["encoding"])


def test_replay_does_not_trust_claimed_outcome():
    mode, rules, encoding = pinned_competitive_mode()
    row = validate(b"\n".join(scan()), rules, encoding)[START]
    with closing(
        StrongholdTacticalEnv(mode, controlled_seats=(0,), exact_engine=True, wait_full_match=True)
    ) as env:
        with pytest.raises(ValueError, match="incomplete"):
            replay(env, {**row, "actions": row["actions"][:1]})
        with pytest.raises(ValueError, match="settlement mismatch"):
            replay(env, {**row, "victory": not row["victory"]})
