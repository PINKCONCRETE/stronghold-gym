"""Data-driven update pipeline: compile ArknightsGameData into versioned IR and diff reports."""

from ash_data.diff import DiffReport, diff_ir, render_diff_markdown
from ash_data.ir import (
    BondSpec,
    EnemySpec,
    EquipSpec,
    GameDataIR,
    MapRouteSpec,
    MechanicStatus,
    OperatorSpec,
    ShopTierProb,
    WaveSpec,
)
from ash_data.pipeline import compile_from_ir_sources, load_ir, save_ir
from ash_data.stronghold_loader import load_stronghold_protocol_dir

__all__ = [
    "BondSpec",
    "DiffReport",
    "EnemySpec",
    "EquipSpec",
    "GameDataIR",
    "MapRouteSpec",
    "MechanicStatus",
    "OperatorSpec",
    "ShopTierProb",
    "WaveSpec",
    "compile_from_ir_sources",
    "diff_ir",
    "load_ir",
    "load_stronghold_protocol_dir",
    "render_diff_markdown",
    "save_ir",
]
