"""Version-agnostic Intermediate Representation (IR) for Stronghold Protocol data."""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, JsonValue


class MechanicStatus(StrEnum):
    """Coverage status for operator/enemy/equipment mechanic primitives."""

    SUPPORTED = "supported"
    NEEDS_HANDLER = "needs_handler"


class OperatorSpec(BaseModel):
    """Compiled operator specification for Stronghold Protocol."""

    model_config = ConfigDict(frozen=True)

    operator_id: str
    char_id: str = ""
    name: str
    tier: int = Field(ge=1, le=6)
    cost: int = Field(ge=1)
    profession: str
    bonds: tuple[str, ...] = ()
    max_hp: int = Field(gt=0)
    atk: int = Field(ge=0)
    defense: int = Field(ge=0)
    res: float = Field(default=0.0, ge=0.0)
    block_count: int = Field(default=1, ge=0)
    attack_interval_sec: float = Field(gt=0.0)
    windup_frames_30fps: int = Field(default=10, ge=0)
    can_hit_air: bool = False
    mechanic_tags: tuple[str, ...] = ()
    garrison_descriptions: tuple[str, ...] = ()


class EnemySpec(BaseModel):
    """Compiled enemy or boss specification."""

    model_config = ConfigDict(frozen=True)

    enemy_id: str
    name: str
    is_boss: bool = False
    is_flying: bool = False
    is_invisible: bool = False
    max_hp: int = Field(gt=0)
    atk: int = Field(ge=0)
    defense: int = Field(ge=0)
    res: float = Field(default=0.0, ge=0.0)
    move_speed: float = Field(gt=0.0)
    weight: int = Field(default=0, ge=0)
    life_point_reduce: int = Field(default=1, ge=0)
    mechanic_tags: tuple[str, ...] = ()


class MapRouteSpec(BaseModel):
    """Enemy path route coordinates inside a Stronghold battlefield."""

    model_config = ConfigDict(frozen=True)

    route_id: str
    map_id: str
    waypoints: tuple[tuple[float, float], ...] = Field(min_length=2)


class ShopTierProb(BaseModel):
    """Shop tier roll distribution at a given command-center level."""

    model_config = ConfigDict(frozen=True)

    shop_level: int = Field(ge=1, le=6)
    upgrade_cost: int = Field(ge=0)
    tier_weights: dict[int, float] = Field(default_factory=dict)


class EquipSpec(BaseModel):
    """Equipment item and automatic 2-to-1 synthesis specification."""

    model_config = ConfigDict(frozen=True)

    equip_id: str
    name: str
    cost: int = Field(ge=0)
    upgrades_to: str | None = None
    mechanic_tags: tuple[str, ...] = ()
    params: dict[str, JsonValue] = Field(default_factory=dict)


class BondSpec(BaseModel):
    """Covenant/faction bond tiers and thresholds."""

    model_config = ConfigDict(frozen=True)

    bond_id: str
    name: str
    thresholds: tuple[int, ...] = Field(min_length=1)
    supports_stacking: bool = False
    effect_id: str = ""
    params: dict[str, JsonValue] = Field(default_factory=dict)


class BandSpec(BaseModel):
    """Selectable strategy and its version-specific effects."""

    model_config = ConfigDict(frozen=True)

    name: str
    initial_lp: int
    description: str
    params: dict[str, JsonValue] = Field(default_factory=dict)


class WaveSpec(BaseModel):
    """Scheduled enemy wave definition for one round."""

    model_config = ConfigDict(frozen=True)

    round_index: int = Field(ge=1)
    is_boss_round: bool = False
    spawns: tuple[tuple[float, str, str], ...] = ()  # (spawn_time_sec, enemy_id, route_id)


class GameDataIR(BaseModel):
    """Complete compiled dataset for one game version."""

    model_config = ConfigDict(frozen=True)

    game_version: str
    source_commit: str = "local"
    operators: dict[str, OperatorSpec] = Field(default_factory=dict)
    diy_operators: dict[str, str] = Field(default_factory=dict)  # selectable charId -> name
    enemies: dict[str, EnemySpec] = Field(default_factory=dict)
    routes: dict[str, MapRouteSpec] = Field(default_factory=dict)
    shop_tiers: tuple[ShopTierProb, ...] = ()
    equips: dict[str, EquipSpec] = Field(default_factory=dict)
    bonds: dict[str, BondSpec] = Field(default_factory=dict)
    bands: dict[str, BandSpec] = Field(default_factory=dict)
    waves: tuple[WaveSpec, ...] = ()
