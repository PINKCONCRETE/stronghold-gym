"""A single native paired run through the hidden leader's first damage sweep."""
import gzip
import json
import subprocess
from pathlib import Path

from scripts.v7.archive_rollout import read_numbers, state_digest

pytest_plugins = ("test_v7_native_field",)
RAW = Path(__file__).resolve().parents[1] / "research/v7/raw/v73/hidden-coupled/first-pool-hit.json.gz"


def test_first_shared_damage(field_binary):
    with gzip.open(RAW, "rt", encoding="utf-8") as stream:
        fixture = json.load(stream)
    native = subprocess.run(
        [field_binary, "boss-audit-pool", str(fixture["start"])],
        input=json.dumps(fixture["input"]).encode(), capture_output=True,
    )
    assert native.returncode in (0, 2), native.stderr
    expected = [(index, b) for index, field in enumerate(fixture["fields"].values())
                for b in field["boundaries"]]
    actual = [x for x in map(read_numbers, native.stdout.splitlines()) if "boundary" in x]
    assert len(actual) >= len(expected)
    for (field, (phase, unit, digest, hp)), item in zip(expected, actual):
        row = item["boundary"]
        assert (item["field"], row["at"], row.get("seq")) == (field, phase, unit)
        assert row["state"]["lifecycle"]["settlement"]["bossHp"] == hp
        assert state_digest(row) == digest, (field, phase, unit)



def test_passenger_and_deferred_bond_damage(field_binary, tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts/v7"))
    from check_coupled_fields import check

    archive = RAW.parent.parent / "hidden-rider"
    receipt = json.loads((archive / "native.json").read_text(encoding="utf-8-sig"))
    # A single native group consumes the elemental hit, the snapshotted rider and its next-tick dispatch.
    count = receipt["verifiedSweeps"]
    # The same battle continues through Ensemble and the first Texas periodic strike.
    assert count >= 90
    result = check(archive, field_binary, count, tmp_path, False)
    assert result["jointImportMatches"] and result["verifiedSweeps"] == count
