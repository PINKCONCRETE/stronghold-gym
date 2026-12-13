import json
import subprocess
from pathlib import Path


def test_frozen_mixed_wave_duration() -> None:
    root = Path(__file__).resolve().parents[2]
    run = subprocess.run(
        ["node", "crates/ash-sim/oracle.mjs", "bench", "1", "1", "603"],
        cwd=root,
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(run.stdout)["ticks"] == 1784
