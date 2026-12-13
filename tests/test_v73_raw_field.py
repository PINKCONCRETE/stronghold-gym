import gzip
import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest

pytest_plugins = ("test_v7_native_field",)

ROOT = Path(__file__).resolve().parents[1]
CASE = ROOT / "research/v7/raw/v73/raw-r1-ready"


def test_raw_first_difference_saves_replayable_native_tick(
    field_binary: Path, tmp_path: Path
) -> None:
    from scripts.v7.archive_rollout import read_numbers, state_digest
    from scripts.v7.check_raw_field import check

    case = tmp_path / "case"
    shutil.copytree(CASE, case)
    hashes = case / "frame-sha256.json.gz"
    frames = json.loads(gzip.decompress(hashes.read_bytes()))
    second = frames[1]
    frames[1] = "mismatch"
    hashes.write_bytes(gzip.compress(json.dumps(frames).encode()))
    with pytest.raises(ValueError, match="at Tick 2"):
        check(case, field_binary, False, repro=tmp_path)
    saved = gzip.decompress((tmp_path / "before-tick-2.json.gz").read_bytes())
    line = subprocess.check_output([field_binary, "run", "1"], input=saved)
    assert state_digest(read_numbers(line)["state"]) == second


def test_raw_ready_settlement_and_unmapped_roster(field_binary: Path) -> None:
    options = gzip.decompress((CASE / "initial.json.gz").read_bytes())
    expected = json.loads(gzip.decompress((CASE / "result.json.gz").read_bytes()))
    result = subprocess.check_output([field_binary, "raw-battle"], input=options)
    assert json.loads(result) == expected
    prepared = subprocess.run(
        [field_binary, "raw-battle"], input=b'{"entry":"tick","state":{}}', capture_output=True
    )
    assert prepared.returncode and b"unmapped Battle option" in prepared.stderr


def test_raw_purchased_defender_and_unsupported_loadout(field_binary: Path) -> None:
    case = CASE.with_name("raw-r1-yak")
    raw = gzip.decompress((case / "initial.json.gz").read_bytes())
    expect = json.loads(gzip.decompress((case / "result.json.gz").read_bytes()))
    result = subprocess.check_output([field_binary, "raw-battle"], input=raw)
    assert json.loads(result) == expect
    options = json.loads(raw)
    piece = options["players"][0]["units"][0]
    piece["items"] = ["chess_item_1_04_e_a"]
    blocked = subprocess.run(
        [field_binary, "construct"], input=json.dumps(options).encode(), capture_output=True
    )
    assert blocked.returncode and b"equipment or module" in blocked.stderr
    piece.update(items=[], uid=83, row=10, col=7, dir="LEFT", skillIndex=0, cultivate=0)
    initial = json.loads(
        subprocess.check_output([field_binary, "construct"], input=json.dumps(options).encode())
    )
    actor = initial["units"][0]
    assert actor["deployment"]["uid"] == 83
    assert actor["position"] == [7, 10] and actor["extras"]["dir"] == "LEFT"
    assert actor["skill"]["id"] == "skchr_yak_1"
    assert actor["cultivation"] == {"atk": 1.0, "def": 1.0, "hp": 1.0}


def test_pre_content_rosters_use_actual_regulation_loadouts(field_binary: Path) -> None:
    cases = json.loads(gzip.decompress((ROOT / "research/v6/raw/r13-fields.json.gz").read_bytes()))
    archive = ROOT / "research/v7/raw/v73/initial-rosters.json.gz"
    expected = json.loads(gzip.decompress(archive.read_bytes()))["fields"]
    batch = [case["initial"] for case in cases]
    result = subprocess.check_output([field_binary, "raw-roster"], input=json.dumps(batch).encode())
    assert json.loads(result) == expected
    assert sum(map(len, expected)) == 480


def test_r13_first_native_kit_installs_against_original_roster(field_binary: Path) -> None:
    cases = json.loads(gzip.decompress((ROOT / "research/v6/raw/r13-fields.json.gz").read_bytes()))
    field = cases[-1]["initial"]
    expected = json.loads(
        gzip.decompress((ROOT / "research/v7/raw/v73/r13-kjera-installed.json.gz").read_bytes())
    )
    registered = subprocess.check_output(
        [field_binary, "raw-register", "1"], input=json.dumps(field).encode()
    )
    assert json.loads(registered) == expected


def test_r13_all_initial_kits_install_with_their_actual_loadouts(field_binary: Path) -> None:
    field = json.loads(gzip.decompress((ROOT / "research/v6/raw/r13-fields.json.gz").read_bytes()))[
        -1
    ]["initial"]
    expect = json.loads(
        gzip.decompress((CASE.with_name("r13-roster-installed.json.gz")).read_bytes())
    )
    native = subprocess.check_output(
        [field_binary, "raw-register", str(len(field["players"][0]["units"]))],
        input=json.dumps(field).encode(),
    )
    assert json.loads(native) == expect


def test_estelle_and_yak_install_on_the_real_small_bc_board(field_binary: Path) -> None:
    panel = json.loads(gzip.decompress(CASE.with_name("policy-normal.json.gz").read_bytes()))
    spec = next(c for c in panel["cases"] if c["seed"] == 97330)["fields"][0]
    rows = json.loads(gzip.decompress(CASE.with_name("estell-registered.json.gz").read_bytes()))
    # Both selections were captured with capture_field.mjs --register-prefix=2.
    for row in rows:
        spec["players"][0]["units"][0].update(row["loadout"])
        actual = subprocess.check_output(
            [field_binary, "raw-register", "2"], input=json.dumps(spec).encode()
        )
        assert json.loads(actual) == row["registered"]


def test_teammates_map_medic_complete_first_tick(field_binary: Path) -> None:
    panel = json.loads(gzip.decompress(CASE.with_name("r1-map-medics.json.gz").read_bytes()))
    expected = panel["firstTick"]
    case = next(c for c in panel["cases"] if c["seed"] == expected["seed"])
    field = next(f for f in case["fields"] if f["fieldId"] == expected["fieldId"])
    receipt = subprocess.check_output(
        [field_binary, "raw-run", "1"], input=json.dumps(field).encode()
    )
    assert json.loads(receipt)["state"] == expected["state"]


def test_specter_registration_on_two_small_bc_boards(field_binary: Path) -> None:
    from scripts.v7.archive_rollout import read_numbers, state_digest

    for archive, seed, count, digest in [
        (
            "policy-normal.json.gz",
            439900,
            2,
            "867dcb13b128792a901b90dc7feef9096bf30bb62bf9502e6f352c71bc0a7011",
        ),
        (
            "r2-fields.json.gz",
            97330,
            4,
            "4c45847f91ba15552d7eeb55e8456a9eab4c5912393ce9be395c976ba76b4751",
        ),
    ]:
        panel = json.loads(gzip.decompress(CASE.with_name(archive).read_bytes()))
        field = next(c for c in panel["cases"] if c["seed"] == seed)["fields"][0]
        native = subprocess.check_output(
            [field_binary, "raw-register", str(count)], input=json.dumps(field).encode()
        )
        assert state_digest(read_numbers(native)) == digest


def test_small_bc_four_normal_fields_all_ticks_and_settlement(field_binary: Path) -> None:
    from scripts.v7.archive_rollout import read_numbers, state_digest

    panel = json.loads(gzip.decompress(CASE.with_name("policy-normal.json.gz").read_bytes()))
    case = next(c for c in panel["cases"] if c["seed"] == 97330)
    hashes = [
        json.loads(gzip.decompress(CASE.with_name("small-bc-97330-p0-frames.json.gz").read_bytes()))
    ]
    hashes.extend(
        json.loads(
            gzip.decompress(CASE.with_name("small-bc-97330-other-frames.json.gz").read_bytes())
        )
    )
    for field, expected, receipt in zip(case["fields"], hashes, case["receipts"], strict=True):
        spec = json.dumps(field).encode()
        with subprocess.Popen(
            [field_binary, "raw-run", str(len(expected))],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
        ) as sim:
            assert sim.stdin is not None and sim.stdout is not None
            sim.stdin.write(spec)
            sim.stdin.close()
            for tick, (digest, line) in enumerate(zip(expected, sim.stdout, strict=True), 1):
                assert state_digest(read_numbers(line)["state"]) == digest, (field["fieldId"], tick)
            assert sim.wait() == 0
        assert (
            json.loads(subprocess.check_output([field_binary, "raw-battle"], input=spec)) == receipt
        )


def test_prisoner_warning_and_release_follow_the_configured_attack_count(
    field_binary: Path,
) -> None:
    panel = json.loads(gzip.decompress(CASE.with_name("policy-normal.json.gz").read_bytes()))
    case = next(c for c in panel["cases"] if c["seed"] == 97330)
    spec = case["fields"][0]
    expected = json.loads(
        gzip.decompress(CASE.with_name("prisoner-form-frames.json.gz").read_bytes())
    )
    spec["enemyOverrides"]["enemy_1116_liprr"] = expected["override"]
    check_raw_frames(field_binary, spec, expected["frames"])


def check_raw_frames(
    field_binary: Path, spec: dict[str, Any], hashes: dict[int, str] | dict[str, str]
) -> None:
    from scripts.v7.archive_rollout import read_numbers, state_digest

    frames = {int(tick): digest for tick, digest in hashes.items()}
    with subprocess.Popen(
        [field_binary, "raw-run", str(max(frames))], stdin=subprocess.PIPE, stdout=subprocess.PIPE
    ) as sim:
        assert sim.stdin is not None and sim.stdout is not None
        sim.stdin.write(json.dumps(spec).encode())
        sim.stdin.close()
        for tick, line in enumerate(sim.stdout, 1):
            if tick in frames:
                assert state_digest(read_numbers(line)["state"]) == frames.pop(tick), tick
        assert sim.wait() == 0 and not frames


def test_varkis_barrier_absorption_and_decay(field_binary: Path) -> None:
    cases = json.loads(gzip.decompress(CASE.with_name("varkis-barrier.json.gz").read_bytes()))
    for case in cases:
        check_raw_frames(field_binary, case["input"], case["frames"])
        result = subprocess.check_output(
            [field_binary, "raw-battle"], input=json.dumps(case["input"]).encode()
        )
        assert json.loads(result) == case["receipt"]


def test_r2_deathrattle_and_reborn_creation_to_timeout(field_binary: Path) -> None:
    panel = json.loads(gzip.decompress(CASE.with_name("r2-fields.json.gz").read_bytes()))
    case = next(c for c in panel["cases"] if c["seed"] == 97330)
    hashes = json.loads(gzip.decompress(CASE.with_name("r2-97330-p0-frames.json.gz").read_bytes()))
    spec = case["fields"][0]
    check_raw_frames(field_binary, spec, dict(enumerate(hashes, 1)))
    receipt = json.loads(
        subprocess.check_output([field_binary, "raw-battle"], input=json.dumps(spec).encode())
    )
    assert receipt == case["receipts"][0]


def test_indom_bond_and_free_redeploys(field_binary: Path) -> None:
    panel = json.loads(gzip.decompress(CASE.with_name("r2-fields.json.gz").read_bytes()))
    case = next(c for c in panel["cases"] if c["seed"] == 97330)
    spec = case["fields"][1]
    normal, pressured = json.loads(
        gzip.decompress(CASE.with_name("indom-fields.json.gz").read_bytes())
    )
    assert normal["receipt"] == case["receipts"][1]
    for row in [normal, pressured]:
        if row is pressured:
            for wave in spec["spawns"]:
                wave["mods"]["atkMul"] = 12
        check_raw_frames(field_binary, spec, dict(enumerate(row["frames"], 1)))
        receipt = json.loads(
            subprocess.check_output([field_binary, "raw-battle"], input=json.dumps(spec).encode())
        )
        assert receipt == row["receipt"]


def test_elite_command_applies_to_deployed_golden_operators(field_binary: Path) -> None:
    from scripts.v7.archive_rollout import read_numbers, state_digest

    panel = json.loads(gzip.decompress(CASE.with_name("policy-normal.json.gz").read_bytes()))
    spec = next(c for c in panel["cases"] if c["seed"] == 97330)["fields"][3]
    # Repeat the fourth seat with golden Bison. The reference is the full first post-drain frame.
    spec["players"][0]["units"][0]["chessId"] = "chess_char_1_14_b"
    line = subprocess.check_output([field_binary, "raw-run", "1"], input=json.dumps(spec).encode())
    state = read_numbers(line)["state"]
    assert state_digest(state) == "33f70db6555ab2efd3292e7c53078351624332c440e23339bf453a1371fa474a"
    buffed = [
        u["defId"]
        for u in state["units"]
        if any(b["key"] == "band:band_ioleta" for b in u["buffs"])
    ]
    assert buffed == ["chess_char_1_14_b"]


def test_native_bond_domains_on_two_real_r13_fields(field_binary: Path) -> None:
    cases = json.loads(gzip.decompress((ROOT / "research/v6/raw/r13-fields.json.gz").read_bytes()))
    refs = json.loads(gzip.decompress(CASE.with_name("r13-bonds.json.gz").read_bytes()))
    for index, expected in refs.items():
        result = subprocess.check_output(
            [field_binary, "raw-bonds"], input=json.dumps(cases[int(index)]["initial"]).encode()
        )
        assert json.loads(result) == expected


def test_r13_from_original_arguments_reaches_identical_initial_state(field_binary: Path) -> None:
    cases = json.loads(gzip.decompress((ROOT / "research/v6/raw/r13-fields.json.gz").read_bytes()))
    for name in ("r13-from-zero", "r13-normal", "r13-unseen", "r13-variant"):
        directory = ROOT / "research/v7/raw/v72" / name
        manifest = json.loads((directory / "manifest.json").read_bytes())
        if (directory / "initial.json.gz").exists():
            raw = gzip.decompress((directory / "initial.json.gz").read_bytes())
        else:
            options = dict(cases[manifest["field"]]["initial"], seed=manifest["fieldSeed"])
            raw = json.dumps(options).encode()
        expected = json.loads(gzip.decompress((directory / "input.json.gz").read_bytes()))["state"]
        assert (
            json.loads(subprocess.check_output([field_binary, "construct"], input=raw)) == expected
        )
