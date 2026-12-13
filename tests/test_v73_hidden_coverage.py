"""Real callback-entry checkpoints from the two hidden Boss fields."""

import gzip
import json
import shutil
import subprocess
from pathlib import Path

import pytest
from scripts.v7.archive_rollout import read_numbers, state_digest

ROOT = Path(__file__).resolve().parents[1]
CASES = ROOT / "research/v7/raw/v73/hidden-coverage"


@pytest.fixture(scope="module")
def deploy_probe() -> Path:
    if not shutil.which("cargo"):
        pytest.skip("requires Cargo")
    result = subprocess.check_output(
        [
            "cargo",
            "build",
            "--locked",
            "--offline",
            "-p",
            "ash-sim",
            "--example",
            "field_deploy_hook",
            "--message-format=json",
        ],
        cwd=ROOT,
    )
    for line in result.splitlines():
        record = json.loads(line)
        if record.get("target", {}).get("name") == "field_deploy_hook" and record.get("executable"):
            return Path(record["executable"])
    pytest.fail("missing deployment hook executable")


@pytest.mark.parametrize("case", sorted(json.loads((CASES / "manifest.json").read_bytes())))
def test_real_deployment_callback(deploy_probe: Path, case: str) -> None:
    row = json.loads((CASES / "manifest.json").read_bytes())[case]
    raw = gzip.decompress((CASES / (case + "-input.json.gz")).read_bytes())
    result = subprocess.check_output(
        [
            deploy_probe,
            str(row["hookIndex"]),
            str(row["target"]),
            str(row.get("initial", False)).lower(),
        ],
        input=raw,
    )
    assert state_digest(read_numbers(result)) == row["stateSha256"]
