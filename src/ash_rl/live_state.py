"""Live HTTP input schema and read-only V3_1 entity vocabulary."""

from __future__ import annotations

import json
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from ash_core.actions import ENTITY_VOCAB_SIZE
from ash_data.stronghold_loader import load_stronghold_protocol_dir

Nonnegative = Annotated[int, Field(ge=0)]
Phase = Literal[
    "lobby",
    "strategy_select",
    "prep",
    "adaptation_draft",
    "combat",
    "coop_defense",
    "round_result",
    "match_end",
    "unknown",
]
Direction = Literal["right", "up", "down", "left"]


class _WireModel(BaseModel):
    model_config = ConfigDict(strict=True, extra="ignore", allow_inf_nan=False)


class ShopSlot(_WireModel):
    slot_index: int = Field(ge=0, le=4)
    entity_id: str | None = None
    is_equipment: bool = False
    cost: Nonnegative = 0
    is_frozen: bool = False
    is_sold: bool = False


class Unit(_WireModel):
    instance_id: str
    operator_id: str
    tier: int = Field(default=1, ge=1, le=6)
    is_deployed: bool = False
    tile_x: int | None = None
    tile_y: int | None = None
    direction: Direction | None = None
    equipment_ids: list[str] = Field(default_factory=list, max_length=4)
    is_golden: bool = False
    hp_ratio: float | None = Field(default=None, ge=0, le=1)

    @property
    def tile(self) -> int | None:
        x, y = self.tile_x, self.tile_y
        return y * 9 + x if x is not None and y is not None and 0 <= x < 9 and 0 <= y < 4 else None


class Teammate(_WireModel):
    seat_index: int = Field(ge=0, le=3)
    hp: Nonnegative
    primary_bond: str | None = None
    is_eliminated: bool = False


class StrongholdState(_WireModel):
    round_index: int = Field(ge=1)
    regulation_level: int = Field(default=0, ge=0, le=20)
    is_ultimate: bool = True
    is_alliance: bool = True
    phase: Phase = "prep"
    is_boss_round: bool = False
    gold: Nonnegative
    shop_level: int = Field(default=1, ge=1, le=6)
    upgrade_cost: Nonnegative = 0
    hp: Nonnegative
    shield: Nonnegative = 0
    team_hp_total: Nonnegative = 0
    deploy_limit: int = Field(default=1, ge=1)
    remaining_seconds: float | None = Field(default=None, ge=0)
    shop_slots: list[ShopSlot] = Field(default_factory=list)
    bench_units: list[Unit] = Field(default_factory=list)
    board_units: list[Unit] = Field(default_factory=list)
    item_inventory: list[str] = Field(default_factory=list)
    active_bonds: dict[str, int] = Field(default_factory=dict)
    adaptation_choices: list[str] = Field(default_factory=list)
    teammates: list[Teammate] = Field(default_factory=list)
    band_id: str | None = None
    stage_id: str | None = None
    deploy_count: Nonnegative = 0
    overflow_stash_count: Nonnegative = 0
    enemy_wave_hint: list[str] = Field(default_factory=list)
    active_bond_layers: dict[str, int] = Field(default_factory=dict)
    has_popup: bool = False
    shop_expanded: bool | None = None

    @property
    def deployed(self) -> int:
        return max(self.deploy_count, len(self.board_units))


class SelectRequest(_WireModel):
    state: StrongholdState
    action_mask: dict[str, bool]


def hash_entity_id(entity_id: str | None) -> int:
    """Match entityIdBucket in both Node encoders (FNV-1a over JS UTF-16 code units)."""
    if not entity_id:
        return 0
    raw = entity_id.encode("utf-16-le", errors="surrogatepass")
    h = 2166136261
    for i in range(0, len(raw), 2):
        h = ((h ^ (raw[i] | raw[i + 1] << 8)) * 16777619) & 0xFFFFFFFF
    return 2 + h % (ENTITY_VOCAB_SIZE - 2)


def _name_key(name: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKC", name).casefold() if c.isalnum())


@dataclass(frozen=True)
class LiveEntity:
    canonical_id: str
    kind: str
    tier: int
    cost: int
    vocab_id: int
    record: dict[str, Any] = field(repr=False, compare=False, default_factory=dict)


_UNKNOWN = LiveEntity("", "unknown", 0, 0, 1)
_EMPTY = LiveEntity("", "empty", 0, 0, 0)
_DATA = Path(__file__).resolve().parents[2] / "third_party" / "stronghold-protocol" / "data"
_VERSION = Path("versions/act3autochess-v3_1")


def _table(path: Path) -> dict[str, Any]:
    result: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return result


class LiveNameCatalog:
    """Resolve OCR and wire aliases to the same embedding rows used during training."""

    def __init__(self, data_root: Path | None = None) -> None:
        root = Path(data_root) if data_root is not None else _DATA
        if (root / "data" / _VERSION).is_dir():
            root = root / "data"
        directory = root / _VERSION if (root / _VERSION).is_dir() else root
        self.ir = load_stronghold_protocol_dir(directory)
        config = _table(directory / "config.json")
        self.modes = config["modes"]
        self.lp_cap = max(1, int(config["lpCapPerRound"]))
        self._aliases: dict[tuple[str, str], LiveEntity] = {}
        en_file = next(
            (
                p / "i18n/en.json"
                for p in (directory, directory.parent.parent, root)
                if (p / "i18n/en.json").is_file()
            ),
            None,
        )
        english = _table(en_file) if en_file else {}
        translations = dict(english.get("names", {}))
        # The shared translation pack is for V2. Join it through the V2 Chinese
        # name: some chess IDs were reassigned to different operators in V3_1.
        if en_file:
            for table, overlay in english.get("files", {}).items():
                base = en_file.parent.parent / (table + ".json")
                if (
                    table not in {"chess", "items", "bands", "bonds", "enemies"}
                    or not base.is_file()
                ):
                    continue
                for key, rec in _table(base).items():
                    name = overlay.get(key, {}).get("name")
                    if name and rec.get("name"):
                        translations.setdefault(rec["name"], name)
        for table, kind in (
            ("chess", "operator"),
            ("items", "equipment"),
            ("bonds", "bond"),
            ("bands", "band"),
            ("enemies", "enemy"),
            ("stages", "stage"),
            ("choices", "choice"),
        ):
            rows = _table(directory / (table + ".json"))
            if kind == "choice":
                rows = {
                    card["effectId"]: card
                    for cards in rows["cards"].values()
                    for card in cards
                    if card.get("effectId")
                }
            # Resolve shared names to the normal shop form before golden/hidden variants.
            for key, rec in sorted(
                rows.items(),
                key=lambda pair: (
                    bool(pair[1].get("isGolden")),
                    bool(pair[1].get("isHidden")),
                    bool(pair[1].get("isDiy")),
                ),
            ):
                model_id = (rec.get("baseId") or key) if kind == "operator" else key
                ent = LiveEntity(
                    key,
                    kind,
                    rec.get("tier") or 1,
                    rec.get("price") or 0,
                    hash_entity_id(model_id),
                    rec,
                )
                name = rec.get("name", "")
                en = translations.get(name, "")
                char = rec.get("charId") or ""
                aliases = [key, name, en, rec.get("appellation"), char, char.split("_")[-1]]
                if kind == "equipment":
                    aliases += [rec.get("trapId"), "equip_" + key.removeprefix("chess_item_")]
                    if en:
                        aliases.append("equip_" + en)
                if kind == "bond":
                    stem = key.removesuffix("Ship")
                    aliases += [stem, "bond_" + stem, "bond_" + (en or name)]
                if key == "band_sarkazb":
                    aliases += ["萨卡兹", "Sarkaz"]
                for alias in filter(None, aliases):
                    norm = _name_key(alias)
                    self._aliases.setdefault((kind, norm), ent)
                    self._aliases.setdefault(("", norm), ent)
        self.bonds = sorted(
            (self.resolve(k, "bond") for k in self.ir.bonds),
            key=lambda b: (b.record["identifier"], b.canonical_id),
        )

    def resolve(self, name: str | None, kind: str = "") -> LiveEntity:
        if not name or not name.strip():
            return _EMPTY
        return self._aliases.get((kind, _name_key(name)), _UNKNOWN)

    def shop_entity(self, slot: ShopSlot) -> LiveEntity:
        if slot.is_equipment:
            return self.resolve(slot.entity_id, "equipment")
        operator = self.resolve(slot.entity_id, "operator")
        return operator if operator.canonical_id else self.resolve(slot.entity_id, "equipment")
