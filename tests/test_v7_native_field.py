import gzip
import json
import os
import shutil
import subprocess
import sys
from itertools import islice
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PEAK = ROOT / "research/v7/raw/peak"
V71 = ROOT / "research/v7/raw/v71"


@pytest.fixture(scope="module")
def field_binary() -> Path:
    binary = os.environ.get("ASH_FIELD_TEST_BINARY")
    if binary:
        return Path(binary).resolve(strict=True)
    if not shutil.which("cargo"):
        pytest.skip("requires Cargo for the native field executable")
    output = subprocess.check_output(
        [
            "cargo",
            "build",
            "--locked",
            "-p",
            "ash-sim",
            "--bin",
            "ash-field",
            "--message-format=json",
        ],
        cwd=ROOT,
        text=True,
    )
    return next(
        Path(row["executable"])
        for row in map(json.loads, output.splitlines())
        if row.get("executable") and row["target"]["name"] == "ash-field"
    )


def test_archived_r13_native_prefix_and_strict_tick_gate(
    field_binary: Path, tmp_path: Path
) -> None:
    result = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/v7/check_field.py"),
            "--bin",
            str(field_binary),
            "--require-complete-tick",
            str(PEAK),
        ],
        cwd=tmp_path,
        env={**os.environ, "PATH": str(tmp_path)},
        capture_output=True,
        text=True,
    )
    assert result.returncode in (0, 2), result.stderr
    tick, buffs = map(json.loads, result.stdout.splitlines())
    assert tick["entry"] == "tick" and "attackCommit" in tick["checkedBoundaries"]
    assert result.returncode == (0 if tick["completed"] else 2)
    assert buffs["entry"] == "buffs" and buffs["completed"]


def test_buff_checkpoint_rejected_at_tick_entry(field_binary: Path, tmp_path: Path) -> None:
    result = subprocess.run(
        [str(field_binary), "tick"],
        cwd=tmp_path,
        env={**os.environ, "PATH": str(tmp_path)},
        input=gzip.decompress((PEAK / "buff-input.json.gz").read_bytes()),
        capture_output=True,
    )
    assert result.returncode == 1 and not result.stdout
    assert b"checkpoint is for buffs, requested tick" in result.stderr


@pytest.mark.parametrize(
    "field", ["peak", "next", "alternate", "t1246", "t1252", "t1309", "t1326", "t1327", "stress"]
)
def test_real_complete_tick(field_binary: Path, field: str, tmp_path: Path) -> None:
    result = subprocess.run(
        [
            sys.executable,
            ROOT / "scripts/v7/check_field.py",
            "--bin",
            field_binary,
            "--require-complete-tick",
            V71 / field,
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    tick, buffs = map(json.loads, result.stdout.splitlines())
    assert tick["completed"] and tick["checkedBoundaries"][-1] == "tickEnd"
    assert buffs["completed"]
    if field == "t1246":
        boundaries = set(tick["checkedBoundaries"])
        for dead, token in ((9, 79), (14, 80)):
            assert f"enemyRemoved[{dead}]" in boundaries
            assert f"tokenDeployed[{token}]" in boundaries
            assert f"allyEnd[{token}]" in boundaries


def test_live_continuation_and_one_frame_reproducer(field_binary: Path, tmp_path: Path) -> None:
    result = subprocess.run(
        [
            sys.executable,
            ROOT / "scripts/v7/check_rollout.py",
            V71 / "peak",
            "100",
            "1000",
            "--bin",
            field_binary,
            "--repro",
            tmp_path,
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode in (0, 2), result.stderr
    prefix, longer = map(json.loads, result.stdout.splitlines())
    assert prefix["completed"] and prefix["lastVerifiedState"] == 1300
    assert longer["lastVerifiedState"] >= 1487
    if not longer["completed"]:
        raw = gzip.decompress((tmp_path / longer["repro"]).read_bytes())
        one = subprocess.run([field_binary, "run", "1"], input=raw, capture_output=True)
        assert one.returncode == 2
        assert json.loads(one.stdout)["reason"] == longer["blocker"]


def test_last_hundred_ticks_to_natural_settlement(field_binary: Path, tmp_path: Path) -> None:
    result = subprocess.run(
        [
            sys.executable,
            ROOT / "scripts/v7/check_rollout.py",
            V71 / "last100",
            "terminal",
            "--bin",
            field_binary,
            "--repro",
            tmp_path,
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    receipt = json.loads(result.stdout)
    assert receipt["finished"] and receipt["completed"]
    assert (receipt["verifiedTicks"], receipt["lastVerifiedState"], receipt["rng"]) == (
        100,
        6560,
        1075164147,
    )


def test_zero_chance_body_hit_still_consumes_the_drone_cold_draw(field_binary: Path) -> None:
    # The ordinary bolt hits 29 this frame, between independent drone attacks.
    with gzip.open(V71 / "peak/frames.jsonl.gz") as frames:
        state = json.loads(next(islice(frames, 1329 - 1201, None)))
    assert state["tick"] == 1329
    caster = next(u for u in state["units"] if u["id"] == 1)
    caster["skill"]["bb"]["attack@prob"] = 0
    run = subprocess.run(
        [field_binary, "run", "1"],
        input=json.dumps({"entry": "tick", "state": state}).encode(),
        capture_output=True,
    )
    assert run.returncode == 0, run.stderr
    frame = json.loads(run.stdout)["state"]
    assert frame["rng"] == (state["rng"] + 0x6D2B79F5) & 0xFFFFFFFF


def test_unknown_tick_listener_stops_native_runtime(field_binary: Path) -> None:
    checkpoint = json.loads(gzip.decompress((V71 / "peak/input.json.gz").read_bytes()))
    checkpoint["state"]["hooks"]["tick"].insert(
        0, {"owner": None, "once": False, "rule": {"kind": "unknown", "symbol": "unported"}}
    )
    result = subprocess.run(
        [field_binary, "run", "1"], input=json.dumps(checkpoint).encode(), capture_output=True
    )
    assert result.returncode == 2
    assert "unported" in json.loads(result.stdout)["reason"]


def test_real_deaths_statuses_and_redeployments(field_binary: Path) -> None:
    result = subprocess.run(
        [sys.executable, ROOT / "scripts/v7/check_lifecycle.py", "--bin", field_binary],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    rows = [json.loads(line) for line in result.stdout.splitlines()]
    assert {r["tick"] for r in rows if r["entry"] == "redeploy"} == {3167, 3657, 4452, 6194, 6413}
    assert {1487, 1491, 1500, 1589, 1649, 1654, 1771, 1801, 1861, 1977, 2250, 2251, 2302} <= {
        r["tick"] for r in rows if r["entry"] == "tick"
    }


@pytest.mark.parametrize("name", ["r13-from-zero", "r13-unseen", "r13-variant", "r13-normal"])
def test_prepared_native_battle_to_natural_settlement(field_binary: Path, name: str) -> None:
    case = ROOT / "research/v7/raw/v72" / name
    raw = gzip.decompress((case / "input.json.gz").read_bytes())
    before = json.loads(raw)["state"]
    assert before["tick"] == 0 and not before["lifecycle"]["started"]
    result = subprocess.run([field_binary, "battle"], input=raw, capture_output=True)
    assert result.returncode == 0, (result.stderr or result.stdout)[-500:]
    expected = json.loads(gzip.decompress((case / "result.json.gz").read_bytes()))
    assert json.loads(result.stdout) == expected


def test_boss_opening_through_leader_deployment(field_binary: Path) -> None:
    from scripts.v7.archive_rollout import read_numbers, state_digest

    case = json.loads(gzip.decompress((V71.parent / "v72/boss-opening.json.gz").read_bytes()))
    run = subprocess.run(
        [field_binary, "tick"], input=json.dumps(case["input"]).encode(), capture_output=True
    )
    assert run.returncode in (0, 2), run.stderr
    rows = [read_numbers(line) for line in run.stdout.splitlines()]
    expected = case["expectedPrefix"]
    assert len(rows) >= len(expected)
    for row, want in zip(rows[: len(expected)], expected, strict=True):
        assert (row["at"], row.get("seq")) == (want["at"], want.get("seq"))
        assert state_digest(row["state"]) == want["sha256"]


@pytest.mark.parametrize(
    "fixture", ["ordinary-tactician", "ordinary-deployment", "ordinary-first-tick"]
)
def test_native_boss_deployments(field_binary: Path, fixture: str) -> None:
    from scripts.v7.archive_rollout import read_numbers, state_digest

    case = V71.parent / "v73" / fixture
    payload = gzip.decompress((case / "input.json.gz").read_bytes())
    expected = json.loads((case / "boundaries.json").read_bytes())["boundaries"]
    run = subprocess.run([field_binary, "tick"], input=payload, capture_output=True)
    assert run.returncode in (0, 2), run.stderr
    rows = run.stdout.splitlines()
    assert len(rows) >= len(expected)
    for line, want in zip(rows[: len(expected)], expected, strict=True):
        row = read_numbers(line)
        assert (row["at"], row.get("seq")) == (want["at"], want["seq"])
        assert state_digest(row["state"]) == want["sha256"]


@pytest.mark.parametrize("case", ["ordinary-medics", "hidden-medics", "reserve-medics"])
def test_map_medic_band_spawn_from_initial_state(field_binary: Path, case: str) -> None:
    from scripts.v7.archive_rollout import read_numbers, state_digest

    data = V71.parent / "v73/map-medics"
    raw = gzip.decompress((data / (case + ".json.gz")).read_bytes())
    expected = json.loads((data / (case + ".json")).read_bytes())
    run = subprocess.run([field_binary, "tick"], input=raw, capture_output=True)
    rows = run.stdout.splitlines()
    assert len(rows) >= len(expected["boundaries"])
    for row, (stage, seq, digest) in zip(rows, expected["boundaries"], strict=False):
        actual = read_numbers(row)
        assert (actual["at"], actual.get("seq"), state_digest(actual["state"])) == (
            stage,
            seq,
            digest,
        )
        if stage == "start":
            assert [
                [u["defId"], u["mapAggro"]] for u in actual["state"]["units"] if "mapAggro" in u
            ] == expected["slots"]


def test_opening_callbacks_and_pack_refresh(field_binary: Path) -> None:
    from scripts.v7.archive_rollout import read_numbers, state_digest

    data = V71.parent / "v73/opening-callbacks"
    payload = gzip.decompress((data / "ordinary-input.json.gz").read_bytes())
    expected = json.loads((data / "ordinary.json").read_bytes())["boundaries"]
    run = subprocess.run([field_binary, "tick"], input=payload, capture_output=True)
    lines = run.stdout.splitlines()
    assert len(lines) >= len(expected), run.stderr
    for line, (stage, seq, digest) in zip(lines, expected, strict=False):
        row = read_numbers(line)
        assert (row["at"], row.get("seq"), state_digest(row["state"])) == (stage, seq, digest)

    case = json.loads(gzip.decompress((data / "pack-refresh.json.gz").read_bytes()))
    run = subprocess.run(
        [field_binary, "callback", str(case["seq"])],
        input=json.dumps(case["input"]).encode(),
        capture_output=True,
        check=True,
    )
    row = read_numbers(run.stdout)
    assert (row["at"], row["seq"], state_digest(row["state"])) == (
        "return",
        case["seq"],
        case["expectedDigest"],
    )


@pytest.mark.parametrize("name", ["ordinary-gun", "gun-mirror", "gun-charge-yak"])
def test_native_gun_opening_and_mechanics(field_binary: Path, name: str) -> None:
    from scripts.v7.archive_rollout import read_numbers, state_digest

    data = V71.parent / "v73/gun-rules"
    raw = gzip.decompress((data / (name + ".json.gz")).read_bytes())
    hashes = json.loads(gzip.decompress((data / (name + "-sha256.json.gz")).read_bytes()))
    opening = name == "ordinary-gun"
    mode = ["tick"] if opening else ["run", str(len(hashes))]
    run = subprocess.run([field_binary, *mode], input=raw, capture_output=True)
    lines = run.stdout.splitlines()
    if opening:
        assert len(lines) >= len(hashes), run.stderr
    else:
        assert run.returncode == 0 and len(lines) == len(hashes), (run.stderr or run.stdout)[-400:]
    for n, (line, expected) in enumerate(zip(lines, hashes, strict=False), 1):
        row = read_numbers(line)
        if opening:
            assert [row["at"], row.get("seq"), state_digest(row["state"])] == expected
        else:
            assert (row["at"], row["state"]["tick"], state_digest(row["state"])) == (
                "frame",
                n,
                expected,
            )


@pytest.mark.parametrize("scenario", ["lord-attack", "guarded-hit", "blaze-training"])
def test_attack_profile_and_hit_registration(field_binary: Path, scenario: str) -> None:
    from scripts.v7.archive_rollout import read_numbers, state_digest

    data = V71.parent / "v73" / scenario
    payload = gzip.decompress((data / "input.json.gz").read_bytes())
    hashes = json.loads(gzip.decompress((data / "frame-sha256.json.gz").read_bytes()))
    run = subprocess.run(
        [field_binary, "run", str(len(hashes))], input=payload, capture_output=True
    )
    assert run.returncode == 0, (run.stderr or run.stdout)[-500:]
    for line, digest in zip(run.stdout.splitlines(), hashes, strict=True):
        assert state_digest(read_numbers(line)["state"]) == digest


def test_ordinary_coupled_opening(field_binary: Path) -> None:
    from scripts.v7.archive_rollout import read_numbers, state_digest

    case = V71.parent / "v73/ordinary-coupled"
    hashes = json.loads((case / "sweep-sha256.json").read_bytes())
    payload = gzip.decompress((case / "input.json.gz").read_bytes())
    result = subprocess.run(
        [field_binary, "boss-run", str(len(hashes))], input=payload, capture_output=True, check=True
    )
    for tick, (line, expected) in enumerate(
        zip(result.stdout.splitlines(), hashes, strict=True), 1
    ):
        row = read_numbers(line)
        assert (row["at"], row["tick"], state_digest(row)) == ("sweep", tick, expected)


def test_native_ordinary_boss_opening_and_continuation(field_binary: Path) -> None:
    from scripts.v7.archive_rollout import read_numbers, state_digest

    case = V71.parent / "v73/ordinary-opening"
    payload = gzip.decompress((case / "input.json.gz").read_bytes())
    opening = subprocess.run([field_binary, "tick"], input=payload, capture_output=True, check=True)
    expected = json.loads(gzip.decompress((case / "opening-sha256.json.gz").read_bytes()))
    for raw, (stage, seq, digest) in zip(opening.stdout.splitlines(), expected, strict=True):
        row = read_numbers(raw)
        assert (row["at"], row.get("seq"), state_digest(row["state"])) == (stage, seq, digest)

    hashes = json.loads(gzip.decompress((case / "frame-sha256.json.gz").read_bytes()))
    with subprocess.Popen(
        [field_binary, "run", str(len(hashes))], stdin=subprocess.PIPE, stdout=subprocess.PIPE
    ) as run:
        assert run.stdin is not None and run.stdout is not None
        run.stdin.write(payload)
        run.stdin.close()
        for tick, (line, digest) in enumerate(zip(run.stdout, hashes, strict=True), 1):
            row = read_numbers(line)
            assert row["at"] == "frame" and row["state"]["tick"] == tick
            assert state_digest(row["state"]) == digest, tick
        assert run.wait() == 0


def test_extradition_on_due_callback_boundary(field_binary: Path) -> None:
    from scripts.v7.check_field import first_difference

    case = json.loads(gzip.decompress((V71.parent / "v72/boss-extradition.json.gz").read_bytes()))
    payload = json.dumps({"entry": "callback", "state": case["state"]}).encode()
    run = subprocess.run(
        [field_binary, "callback", str(case["seq"])], input=payload, capture_output=True
    )
    assert run.returncode == 0, (run.stderr or run.stdout)[-500:]
    row = json.loads(run.stdout)
    assert (row["at"], row["seq"]) == ("return", case["seq"])
    assert first_difference(case["expected"], row["state"]) is None
