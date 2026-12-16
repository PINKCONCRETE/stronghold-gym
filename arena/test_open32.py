"""Quick protocol checks. Full replay: python arena/render.py."""

import json
from collections import Counter

import pytest
from panel import GAMES, START
from render import ENTRIES, WEB, summary
from team import instrumented, play, read


def board():
    js = (WEB / "board.js").read_text(encoding="utf-8").strip()
    return json.loads(js.removeprefix("window.BENCH = ").removesuffix(";"))


def test_bundle_matches_receipts():
    data = board()
    entries = data["panels"]["team32"]["entries"]
    assert {row["id"] for row in entries} == set(ENTRIES)
    for item in entries:
        rows = read(WEB / "results" / ("team-" + item["id"] + ".jsonl"))
        assert list(rows) == list(range(START, START + GAMES))
        assert item["games"] == [summary(r) for r in rows.values()]
        assert all(set(a[0] for a in r["actions"]) == set(range(4)) for r in rows.values())


def test_archives_are_balanced():
    panels = board()["panels"]
    for source in (WEB / "archive").glob("*.json"):
        d = json.loads(source.read_bytes())
        assert d == panels[d["id"]]
        for entry in d["entries"]:
            assert len(set(g["seed"] for g in entry["games"])) in (64, 100)
    for entry in panels["team64"]["entries"]:
        if entry["id"] in ("mix", "expert", "vanilla"):
            assert all(
                set(Counter(g["order"][seat] for g in entry["games"]).values()) == {16}
                for seat in range(4)
            )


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
    lines = (WEB / "results/team-scan.jsonl").read_bytes().splitlines()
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
    r = read(WEB / "results/team-center.jsonl")[START]
    with instrumented() as runtime:
        with pytest.raises(ValueError, match="wrong actor"):
            play(runtime, START, actions=r["actions"][:1])
        assert play(runtime, START, actions=r["actions"]) == r
