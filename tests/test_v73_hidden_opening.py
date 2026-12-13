"""Require every hidden-field opening boundary and coupled sweep from a single frozen import."""

import gzip
import json
import subprocess
from pathlib import Path

import pytest
from scripts.v7.archive_rollout import read_numbers, state_digest

pytest_plugins = ("test_v7_native_field",)
ARCHIVE = (
    Path(__file__).resolve().parents[1]
    / "research/v7/raw/v73/hidden-coupled/field-openings.json.gz"
)


@pytest.mark.parametrize("field", ["b1", "b2"])
def test_hidden_opening_tick(field_binary: Path, field: str) -> None:
    with gzip.open(ARCHIVE, "rt", encoding="utf-8") as stream:
        record = json.load(stream)[field]
    proc = subprocess.run(
        [field_binary, "tick"],
        input=json.dumps(record["input"]).encode(),
        capture_output=True,
    )
    assert proc.returncode == 0, proc.stderr
    assert record["next"] is None and record["checkpoints"][-1][0] == "tickEnd"
    frames = proc.stdout.splitlines()
    assert len(frames) == record["matched"]
    for line, (phase, seq, digest) in zip(frames, record["checkpoints"], strict=True):
        actual = read_numbers(line)
        assert (actual["at"], actual.get("seq")) == (phase, seq)
        assert state_digest(actual) == digest, (phase, seq)


def test_joint_hidden_opening(field_binary: Path) -> None:
    directory = ARCHIVE.parent
    with (directory / "native-opening.jsonl").open(encoding="utf-8-sig") as stream:
        rounds = json.load(stream)["verifiedSweeps"]
    assert rounds >= 3
    with gzip.open(directory / "input.json.gz", "rb") as stream:
        result = subprocess.run(
            [field_binary, "boss-run", str(rounds)], input=stream.read(), capture_output=True
        )
    assert result.returncode == 0, result.stderr
    frames = result.stdout.splitlines()
    assert len(frames) == rounds
    for tick, data in enumerate(frames, start=1):
        with gzip.open(directory / f"sweep-{tick}.json.gz", "rb") as oracle:
            assert state_digest(read_numbers(data)) == state_digest(read_numbers(oracle.read())), (
                tick
            )
