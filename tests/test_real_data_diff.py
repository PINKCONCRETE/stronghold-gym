"""Integration test verifying real Stronghold-Protocol data loading and version diff."""

from __future__ import annotations

from pathlib import Path

import pytest

from ash_data.diff import diff_ir, render_diff_markdown
from ash_data.stronghold_loader import load_stronghold_protocol_dir

SP_DATA_ROOT = Path(__file__).resolve().parents[1] / "third_party" / "stronghold-protocol" / "data"
V2_DIR = SP_DATA_ROOT
V3_DIR = SP_DATA_ROOT / "versions" / "act3autochess-v3_1"


@pytest.mark.skipif(
    not (V2_DIR / "config.json").exists() or not (V3_DIR / "config.json").exists(),
    reason="Stronghold-Protocol submodule data not present",
)
def test_real_covenant_to_regulation_ir_diff() -> None:
    ir_v2 = load_stronghold_protocol_dir(V2_DIR, game_version="act2autochess")
    ir_v3 = load_stronghold_protocol_dir(V3_DIR, game_version="act3autochess@V3_1")

    assert len(ir_v2.operators) > 200
    assert len(ir_v3.operators) > 250
    assert len(ir_v3.enemies) > 300
    assert len(ir_v3.equips) > 100
    assert len(ir_v3.bonds) >= 20

    report = diff_ir(ir_v2, ir_v3)
    assert report.old_version == "act2autochess"
    assert report.new_version == "act3autochess@V3_1"
    # Regulation Sequence I adds new operators and equipment over Covenant V2
    assert len(report.added_operators) > 0
    assert len(report.added_equips) > 0

    markdown = render_diff_markdown(report)
    assert "act3autochess@V3_1" in markdown
