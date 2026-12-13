import gzip
import json
import subprocess
from pathlib import Path

import pytest

pytest_plugins = ("test_v7_native_field",)

ROOT = Path(__file__).resolve().parents[1]
OPENING = ROOT / "research/v7/raw/v73/ordinary-opening"


def read_gz(path):
    return json.loads(gzip.decompress(path.read_bytes()))


def group():
    config = json.loads((OPENING / "match-clock.json").read_bytes())["config"]
    return {
        "config": config,
        "fields": [read_gz(OPENING / "input.json.gz")],
        "finalAssault": read_gz(OPENING / "match-context.json.gz")["initial"],
    }


def run(binary, args, value):
    return subprocess.run([binary, *args], input=json.dumps(value).encode(), capture_output=True)


def test_joint_digest_failure_keeps_the_previous_live_sweep(field_binary, tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts/v7"))
    from archive_rollout import read_numbers, state_digest
    from check_coupled_fields import check

    source = OPENING.parent / "ordinary-coupled"
    (tmp_path / "input.json.gz").write_bytes((source / "input.json.gz").read_bytes())
    digests = json.loads((source / "sweep-sha256.json").read_bytes())
    (tmp_path / "sweep-sha256.json").write_text(json.dumps([digests[0], "bad digest"]))
    report = check(tmp_path, field_binary, 2, tmp_path, False)
    assert report["verifiedSweeps"] == 1
    assert report["firstDifference"]["path"] == "sweep[2].sha256"
    checkpoint = read_gz(tmp_path / report["reproducer"])
    replay = run(field_binary, ["boss-run", "1"], checkpoint)
    replay.check_returncode()
    assert state_digest(read_numbers(replay.stdout)) == digests[1]


def test_boss_snapshot_resumes_team_clock_and_rng(field_binary):
    start = group()
    # Shortened overtime is an alternative match policy exercising the same LP hooks.
    start["config"].update(teamLp=3, combatTimeScale=1, overtimeAfterReal=0)
    saved = run(field_binary, ["boss-snapshot", "30"], start)
    saved.check_returncode()
    checkpoint = json.loads(saved.stdout)
    assert (checkpoint["tick"], checkpoint["config"]["teamLp"], checkpoint["overtimeApplied"]) == (
        30,
        2,
        1,
    )
    resumed = run(field_binary, ["boss-battle"], checkpoint)
    resumed.check_returncode()
    original = run(field_binary, ["boss-battle"], start)
    original.check_returncode()
    assert json.loads(resumed.stdout) == json.loads(original.stdout)
    assert json.loads(original.stdout)["ticks"] == 90


def test_reject_different_sequence_boundaries(field_binary):
    start = group()
    second = read_gz(OPENING / "input.json.gz")
    second["state"]["nextBuffSeq"] += 1
    start["fields"].append(second)
    p = run(field_binary, ["boss-run", "1"], start)
    assert p.returncode and b"same pool boundary" in p.stderr


def test_pool_resolves_ordinary_match():
    native = pytest.importorskip("ash_battle_batch")
    data = read_gz(ROOT / "research/v7/raw/v72/boss-ordinary.json.gz")[0]
    field = data["fields"][0]
    expected = {key: field[key] for key in ("ticks", "result", "rng")}
    result = json.loads(native.NativeFieldPool(1).resolve_boss([json.dumps(group()).encode()])[0])
    assert result["receipts"] == [expected]
    assert result["ticks"] == field["ticks"]
    assert result["hp"] == data["finalHp"]
    assert result["shares"] == data["byPlayer"]
    assert result["teamLp"] == 0
    assert result["matchOutcome"] == read_gz(OPENING / "match-context.json.gz")["outcome"]


@pytest.mark.parametrize("field", ["b1", "b2"])
def test_zero_shared_pool_dispatches_local_deaths(field_binary, field, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts/v7"))
    from check_field import first_difference

    base = ROOT / "research/v7/raw/v73/pool-depletion"
    start = read_gz(base / f"{field}-input.json.gz")
    expected = read_gz(base / f"{field}-after.json.gz")
    state = start["state"]
    assert state["lifecycle"]["settlement"]["bossHp"] == 0
    assert any(u["alive"] and u.get("bossPool") for u in state["units"])
    result = run(field_binary, ["bossSync"], start)
    result.check_returncode()
    assert first_difference(expected, json.loads(result.stdout)["state"]) is None


@pytest.mark.parametrize(("name", "index"), [("ordinary", 0), ("hidden", 1)])
def test_match_handoff_and_rewards_from_final_checkpoint(field_binary, name, index):
    cases = ROOT / "research/v7/raw/v73/round-transition"
    state = read_gz(cases / f"{name}-terminal.json.gz")
    oracle = read_gz(ROOT / "research/v7/raw/v72/boss-hidden.json.gz")[index]
    assert all(f["state"]["lifecycle"]["finished"] for f in state["fields"])
    proc = run(field_binary, ["boss-battle"], state)
    proc.check_returncode()
    got = json.loads(proc.stdout)
    assert got["matchOutcome"] == read_gz(cases / "outcomes.json.gz")[index]
    assert got["hp"] == oracle["finalHp"]
    assert got["shares"] == oracle["byPlayer"]
    assert got["ticks"] == max(f["ticks"] for f in oracle["fields"])
    assert got["receipts"] == [
        {key: f[key] for key in ("ticks", "rng", "result")} for f in oracle["fields"]
    ]


@pytest.mark.parametrize("phase", ["clock", "grant", "expiry"])
def test_vigil_skill_tick_matches_frozen_hidden_field(field_binary, phase, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts/v7"))
    from check_field import first_difference

    base = ROOT / "research/v7/raw/v73/vigil-skill"
    initial = read_gz(base / f"vigil-{phase}-before.json.gz")
    expected = read_gz(base / f"vigil-{phase}-after.json.gz")
    actual = run(field_binary, ["skill-tick", str(expected["owner"])], initial)
    actual.check_returncode()
    assert first_difference(expected["state"], json.loads(actual.stdout)) is None


def test_final_coupled_sweep_carries_surviving_seats_into_hidden_round(field_binary, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts/v7"))
    from check_field import first_difference

    root = ROOT / "research/v7/raw/v73/round-transition"
    start = read_gz(root / "ordinary-last/tail-input.json.gz")
    assert [f["state"]["lifecycle"]["finished"] for f in start["fields"]] == [False, True]
    want = read_gz(root / "ordinary-last/sweep-12559.json.gz")
    step = run(field_binary, ["boss-run", "terminal"], start)
    step.check_returncode()
    assert first_difference(want, json.loads(step.stdout)) is None
    terminal = run(field_binary, ["boss-battle"], start)
    terminal.check_returncode()
    assert json.loads(terminal.stdout)["matchOutcome"] == read_gz(root / "outcomes.json.gz")[0]


@pytest.mark.parametrize("phase", ["slow", "expiry"])
def test_projectile_speed_skill_from_live_boss(field_binary, monkeypatch, phase):
    monkeypatch.syspath_prepend(str(ROOT / "scripts/v7"))
    from check_field import first_difference

    root = ROOT / "research/v7/raw/v73/projectile-slow"
    initial = read_gz(root / f"shot-{phase}-before.json.gz")
    expected = read_gz(root / f"shot-{phase}-after.json.gz")
    run_tick = run(field_binary, ["skill-tick", str(expected["owner"])], initial)
    run_tick.check_returncode()
    assert first_difference(expected["state"], json.loads(run_tick.stdout)) is None


@pytest.mark.parametrize("phase", ["rearm", "stale", "hit"])
def test_sand_pulse_from_live_boss(field_binary, monkeypatch, phase):
    monkeypatch.syspath_prepend(str(ROOT / "scripts/v7"))
    from check_field import first_difference

    root = ROOT / "research/v7/raw/v73/sand-pulses"
    before = read_gz(root / f"sand-{phase}-before.json.gz")
    after = read_gz(root / f"sand-{phase}-after.json.gz")
    result = run(field_binary, ["callback", str(after["seq"])], before)
    result.check_returncode()
    assert first_difference(after["state"], json.loads(result.stdout)["state"]) is None
    if phase == "hit":
        initial = before["state"]["lifecycle"]["settlement"]
        final = after["state"]["lifecycle"]["settlement"]
        assert final["bossHp"] < initial["bossHp"]
        assert initial["bossShares"] == final["bossShares"]
