"""Reproduce the hidden field's immediate split using only frozen inputs and the native binary."""
import gzip
import json
import subprocess
from pathlib import Path

from scripts.v7.archive_rollout import read_numbers, state_digest

pytest_plugins = ("test_v7_native_field",)
RAW = Path(__file__).resolve().parents[1] / "research/v7/raw/v73/hidden-split"


def test_two_fields_register_split_from_start(field_binary, tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts/v7"))
    from check_coupled_fields import check

    count = json.loads((RAW / "native.json").read_text(encoding="utf-8-sig"))["verifiedSweeps"]
    assert count >= 102
    result = check(RAW, field_binary, count, tmp_path, False)
    assert result["verifiedSweeps"] == count and result["jointImportMatches"]


def test_split_at_recorded_enemy_death(field_binary):
    expected = json.loads((RAW / "split-death-b1-after.json").read_text())
    initial = gzip.decompress((RAW / "split-death-b1-before.json.gz").read_bytes())
    before = read_numbers(initial)["state"]
    assert state_digest(before) == expected["before"]
    assert all(u["id"] <= before["entitySeq"] for u in before["units"])
    proc = subprocess.run([field_binary, "death-phase", str(expected["victim"]), str(expected["killer"])],
                          input=initial, capture_output=True, check=True)
    after = read_numbers(proc.stdout)
    children = [[u["id"], u["defId"], u["position"], u["hp"]] for u in after["units"] if u["id"] > before["entitySeq"]]
    assert len(children) == 2 and children == expected["children"]
    assert after["rng"] == expected["rng"]
    assert state_digest(after) == expected["after"]
