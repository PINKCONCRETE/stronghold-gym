"""The release file check applies to tracked files, including ignored paths added by force."""

import pytest
from scripts.check_release_files import forbidden


@pytest.mark.parametrize(
    "name",
    [
        "data/private/rows.jsonl",
        "human_replays/one.jsonl",
        "runs/metrics.json",
        "crates/ash-sim/src/raw_field/catalog.json",
        "crates/ash-sim/src/opening_catalog.json",
        "docs/screenshots/menu.PNG",
        "scripts/.env.local",
        "research/v7/raw/trace.cpuprofile",
        "model.safetensors",
        "runs.zip",
        "archive.tar.gz",
        "local.dll",
    ],
)
def test_reject_local_material(name: str) -> None:
    assert forbidden(name)


def test_allow_source_and_oracle_fixtures() -> None:
    for name in (
        "src/ash_data/ir.py",
        "research/v7/raw/v72/r13/manifest.json",
        "research/v7/raw/v71/peak/frames.jsonl.gz",
        "third_party/stronghold-protocol",
    ):
        assert not forbidden(name)
