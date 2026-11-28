"""Core state, action, outcome, and parity schemas aligned with arknights-harness."""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field


class GamePhase(StrEnum):
    """High-level Stronghold Protocol phase."""

    LOBBY = "lobby"
    STRATEGY_SELECT = "strategy_select"
    PREP = "prep"
    ADAPTATION_DRAFT = "adaptation_draft"
    COMBAT = "combat"
    COOP_DEFENSE = "coop_defense"
    ROUND_RESULT = "round_result"
    MATCH_END = "match_end"
    UNKNOWN = "unknown"


class Direction(StrEnum):
    """Cardinal facing direction on the tactical grid."""

    UP = "up"
    DOWN = "down"
    LEFT = "left"
    RIGHT = "right"


class ActionKind(StrEnum):
    """Discrete high-level action categories."""

    NOOP = "noop"
    REFRESH_SHOP = "refresh_shop"
    UPGRADE_SHOP = "upgrade_shop"
    TOGGLE_FREEZE = "toggle_freeze"
    BUY_SLOT = "buy_slot"
    SELL_UNIT = "sell_unit"
    EQUIP_ITEM = "equip_item"
    DEPLOY_UNIT = "deploy_unit"
    RETREAT_UNIT = "retreat_unit"
    PICK_ADAPTATION = "pick_adaptation"
    START_BATTLE = "start_battle"


class ShopSlot(BaseModel):
    """Single slot in the supply shop."""

    model_config = ConfigDict(frozen=True)

    slot_index: int = Field(ge=0, le=4)
    entity_id: str | None = None
    is_equipment: bool = False
    cost: int = Field(default=0, ge=0)
    is_frozen: bool = False
    is_sold: bool = False


class OperatorState(BaseModel):
    """Operator entity on bench or battlefield."""

    model_config = ConfigDict(frozen=True)

    instance_id: str
    operator_id: str
    tier: int = Field(default=1, ge=1, le=6)
    is_deployed: bool = False
    tile_x: int | None = None
    tile_y: int | None = None
    direction: Direction | None = None
    equipment_ids: tuple[str, ...] = Field(default=(), max_length=2)


class TeammateState(BaseModel):
    """Public state summary of an allied seat in Alliance Simulation."""

    model_config = ConfigDict(frozen=True)

    seat_index: int = Field(ge=0, le=3)
    hp: int = Field(ge=0)
    primary_bond: str | None = None
    is_eliminated: bool = False


class StrongholdState(BaseModel):
    """Canonical structured state shared between offline simulation and live harness."""

    model_config = ConfigDict(frozen=True)

    round_index: int = Field(ge=1)
    regulation_level: int = Field(default=20, ge=0, le=20)
    is_ultimate: bool = True
    is_alliance: bool = True
    phase: GamePhase = GamePhase.PREP
    is_boss_round: bool = False
    gold: int = Field(ge=0)
    shop_level: int = Field(default=1, ge=1, le=6)
    upgrade_cost: int = Field(default=0, ge=0)
    hp: int = Field(ge=0)
    shield: int = Field(default=0, ge=0)
    team_hp_total: int = Field(default=0, ge=0)
    deploy_limit: int = Field(default=1, ge=1)
    remaining_seconds: float | None = Field(default=None, ge=0.0)
    shop_slots: tuple[ShopSlot, ...] = ()
    bench_units: tuple[OperatorState, ...] = ()
    board_units: tuple[OperatorState, ...] = ()
    item_inventory: tuple[str, ...] = ()
    active_bonds: dict[str, int] = Field(default_factory=dict)
    adaptation_choices: tuple[str, ...] = ()
    teammates: tuple[TeammateState, ...] = ()


class StrongholdAction(BaseModel):
    """Structured discrete action."""

    model_config = ConfigDict(frozen=True)

    kind: ActionKind
    slot_index: int | None = Field(default=None, ge=0, le=5)
    unit_index: int | None = Field(default=None, ge=0)
    item_index: int | None = Field(default=None, ge=0)
    tile_x: int | None = None
    tile_y: int | None = None
    direction: Direction | None = None


class RoundOutcome(BaseModel):
    """Post-combat outcome recorded per round."""

    model_config = ConfigDict(frozen=True)

    round_index: int = Field(ge=1)
    is_boss_round: bool = False
    won: bool
    hp_delta: int = Field(le=0)
    remaining_hp: int = Field(ge=0)
    triggered_coop_defense: bool = False
    duration_seconds: float = Field(default=0.0, ge=0.0)


class ParitySample(BaseModel):
    """Live snapshot paired with observed live combat outcome for Sim-to-Real validation."""

    model_config = ConfigDict(frozen=True)

    match_id: str
    game_version: str
    pre_battle_state: StrongholdState
    live_outcome: RoundOutcome
