"""Version diff and mechanic-primitive coverage scanner for seamless patch updates."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from ash_data.ir import GameDataIR, MechanicStatus

DEFAULT_SUPPORTED_PRIMITIVES: frozenset[str] = frozenset(
    {
        "stat_atk_pct",
        "stat_aspd_flat",
        "stat_hp_pct",
        "stat_def_flat",
        "sp_on_attack",
        "sp_auto_regen",
        "anti_air",
        "block_plus_one",
        "aoe_splash",
        "true_damage",
        "economy_gold_on_round_end",
        "bond_stack_on_win",
    }
)


class MechanicAuditItem(BaseModel):
    """Single entity mechanic coverage check result."""

    model_config = ConfigDict(frozen=True)

    entity_kind: str
    entity_id: str
    tag: str
    status: MechanicStatus


class DiffReport(BaseModel):
    """Structured delta between two compiled game versions."""

    model_config = ConfigDict(frozen=True)

    old_version: str
    new_version: str
    added_operators: tuple[str, ...] = ()
    removed_operators: tuple[str, ...] = ()
    modified_operators: tuple[str, ...] = ()
    added_enemies: tuple[str, ...] = ()
    modified_enemies: tuple[str, ...] = ()
    added_equips: tuple[str, ...] = ()
    modified_equips: tuple[str, ...] = ()
    unsupported_mechanics: tuple[MechanicAuditItem, ...] = Field(default=())


def diff_ir(
    old_ir: GameDataIR,
    new_ir: GameDataIR,
    supported_primitives: frozenset[str] = DEFAULT_SUPPORTED_PRIMITIVES,
) -> DiffReport:
    """Compare two compiled IR versions and detect mechanics needing custom handlers."""
    old_op_keys = set(old_ir.operators)
    new_op_keys = set(new_ir.operators)
    added_ops = tuple(sorted(new_op_keys - old_op_keys))
    removed_ops = tuple(sorted(old_op_keys - new_op_keys))
    modified_ops = tuple(
        sorted(
            key
            for key in (old_op_keys & new_op_keys)
            if old_ir.operators[key] != new_ir.operators[key]
        )
    )

    old_en_keys = set(old_ir.enemies)
    new_en_keys = set(new_ir.enemies)
    added_en = tuple(sorted(new_en_keys - old_en_keys))
    modified_en = tuple(
        sorted(
            key for key in (old_en_keys & new_en_keys) if old_ir.enemies[key] != new_ir.enemies[key]
        )
    )

    old_eq_keys = set(old_ir.equips)
    new_eq_keys = set(new_ir.equips)
    added_eq = tuple(sorted(new_eq_keys - old_eq_keys))
    modified_eq = tuple(
        sorted(
            key for key in (old_eq_keys & new_eq_keys) if old_ir.equips[key] != new_ir.equips[key]
        )
    )

    unsupported: list[MechanicAuditItem] = []
    for op_id, op in sorted(new_ir.operators.items()):
        for tag in op.mechanic_tags:
            if tag not in supported_primitives:
                unsupported.append(
                    MechanicAuditItem(
                        entity_kind="operator",
                        entity_id=op_id,
                        tag=tag,
                        status=MechanicStatus.NEEDS_HANDLER,
                    )
                )
    for en_id, enemy in sorted(new_ir.enemies.items()):
        for tag in enemy.mechanic_tags:
            if tag not in supported_primitives:
                unsupported.append(
                    MechanicAuditItem(
                        entity_kind="enemy",
                        entity_id=en_id,
                        tag=tag,
                        status=MechanicStatus.NEEDS_HANDLER,
                    )
                )
    for eq_id, eq in sorted(new_ir.equips.items()):
        for tag in eq.mechanic_tags:
            if tag not in supported_primitives:
                unsupported.append(
                    MechanicAuditItem(
                        entity_kind="equip",
                        entity_id=eq_id,
                        tag=tag,
                        status=MechanicStatus.NEEDS_HANDLER,
                    )
                )

    return DiffReport(
        old_version=old_ir.game_version,
        new_version=new_ir.game_version,
        added_operators=added_ops,
        removed_operators=removed_ops,
        modified_operators=modified_ops,
        added_enemies=added_en,
        modified_enemies=modified_en,
        added_equips=added_eq,
        modified_equips=modified_eq,
        unsupported_mechanics=tuple(unsupported),
    )


def render_diff_markdown(report: DiffReport) -> str:
    """Format a DiffReport as human-readable Markdown for PR or patch review."""
    lines = [
        f"# Data Patch Diff: `{report.old_version}` -> `{report.new_version}`",
        "",
        f"- Added operators ({len(report.added_operators)}): "
        f"{', '.join(report.added_operators) or 'none'}",
        f"- Removed operators ({len(report.removed_operators)}): "
        f"{', '.join(report.removed_operators) or 'none'}",
        f"- Modified operators ({len(report.modified_operators)}): "
        f"{', '.join(report.modified_operators) or 'none'}",
        f"- Added enemies ({len(report.added_enemies)}): "
        f"{', '.join(report.added_enemies) or 'none'}",
        f"- Modified enemies ({len(report.modified_enemies)}): "
        f"{', '.join(report.modified_enemies) or 'none'}",
        f"- Added equips ({len(report.added_equips)}): {', '.join(report.added_equips) or 'none'}",
        f"- Modified equips ({len(report.modified_equips)}): "
        f"{', '.join(report.modified_equips) or 'none'}",
        "",
        f"## Mechanics Requiring Custom Handlers ({len(report.unsupported_mechanics)})",
    ]
    if not report.unsupported_mechanics:
        lines.append("- None. All tags are covered by generic primitives.")
    else:
        for item in report.unsupported_mechanics:
            lines.append(
                f"- `{item.status.value}` | `{item.entity_kind}` `{item.entity_id}` -> `{item.tag}`"
            )
    return "\n".join(lines) + "\n"
