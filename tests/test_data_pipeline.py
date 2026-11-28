"""Tests for the version-updatable data compiler and mechanic-coverage diff scanner."""

from __future__ import annotations

from pathlib import Path

from ash_data.diff import diff_ir, render_diff_markdown
from ash_data.ir import EquipSpec, GameDataIR, MechanicStatus, OperatorSpec
from ash_data.pipeline import compile_from_ir_sources, load_ir, save_ir


def test_ir_diff_and_unsupported_mechanic_scan(tmp_path: Path) -> None:
    op_v1 = OperatorSpec(
        operator_id="op_alpha",
        name="Alpha",
        tier=5,
        cost=5,
        profession="SNIPER",
        bonds=("laterano",),
        max_hp=1800,
        atk=620,
        defense=140,
        attack_interval_sec=1.0,
        can_hit_air=True,
        mechanic_tags=("anti_air", "stat_aspd_flat"),
    )
    op_v2 = op_v1.model_copy(update={"atk": 660})
    op_new = OperatorSpec(
        operator_id="op_beta",
        name="Beta",
        tier=6,
        cost=6,
        profession="CASTER",
        bonds=("leithanien",),
        max_hp=1600,
        atk=750,
        defense=110,
        attack_interval_sec=1.6,
        can_hit_air=True,
        mechanic_tags=("aoe_splash", "custom_summon_split_v2"),
    )
    eq_new = EquipSpec(
        equip_id="eq_steam",
        name="Steam Core",
        cost=4,
        upgrades_to="eq_steam_plus",
        mechanic_tags=("custom_overclock_stack",),
    )

    ir_v1 = GameDataIR(game_version="2026.10", operators={"op_alpha": op_v1})
    ir_v2 = GameDataIR(
        game_version="2026.11",
        operators={"op_alpha": op_v2, "op_beta": op_new},
        equips={"eq_steam": eq_new},
    )

    save_ir(ir_v1, tmp_path / "v1.json")
    assert load_ir(tmp_path / "v1.json") == ir_v1

    report = diff_ir(ir_v1, ir_v2)
    assert report.added_operators == ("op_beta",)
    assert report.modified_operators == ("op_alpha",)
    assert report.added_equips == ("eq_steam",)
    assert len(report.unsupported_mechanics) == 2
    assert all(item.status == MechanicStatus.NEEDS_HANDLER for item in report.unsupported_mechanics)

    markdown = render_diff_markdown(report)
    assert "custom_summon_split_v2" in markdown
    assert "custom_overclock_stack" in markdown


def test_compile_from_local_bundle(tmp_path: Path) -> None:
    bundle = GameDataIR(game_version="placeholder")
    (tmp_path / "stronghold_bundle.json").write_text(bundle.model_dump_json(), encoding="utf-8")
    compiled = compile_from_ir_sources(tmp_path, game_version="2026.11", source_commit="abc123")
    assert compiled.game_version == "2026.11"
    assert compiled.source_commit == "abc123"
