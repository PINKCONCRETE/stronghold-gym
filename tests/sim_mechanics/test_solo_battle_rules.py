"""Regressions for the solo referee. Keep the frozen S01 submodule separate."""

import shutil
import subprocess
from pathlib import Path

import pytest

from ash_sim.referees import installed_protocol


@pytest.mark.skipif(not shutil.which("node"), reason="Requires Node")
def test_solo_leaks_craftsman_and_wind_player() -> None:
    script = Path(__file__).with_name("solo_battle_rules.mjs")
    subprocess.run(["node", str(script), str(installed_protocol(True))], check=True)
