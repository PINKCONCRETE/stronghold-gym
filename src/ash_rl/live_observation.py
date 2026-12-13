"""Translate visible live state into the two v4 training layouts and pointer spaces."""

from __future__ import annotations

import json
import math
from collections import Counter
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, replace
from itertools import combinations, zip_longest
from pathlib import Path
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray

from ash_core import surrogate_schema as sur
from ash_core import tactical_schema as tac
from ash_rl.live_state import LiveEntity, LiveNameCatalog, StrongholdState, Unit, hash_entity_id

VISIBILITY = json.loads(
    (Path(tac.__file__).with_name("tactical_visibility.json")).read_text(encoding="utf-8")
)


def missing_wire_fields(state: StrongholdState) -> list[str]:
    return sorted(
        name
        for name in VISIBILITY["fields"]
        if name in StrongholdState.model_fields
        and (name not in state.model_fields_set or getattr(state, name) is None)
        and (name != "boss_side" or state.is_boss_round or state.round_index >= 14)
    )


Frame = dict[str, NDArray[Any]]
_PROFESSIONS = ("", "PIONEER", "WARRIOR", "TANK", "SNIPER", "CASTER", "MEDIC", "SUPPORT", "SPECIAL")


@dataclass(frozen=True)
class Action:
    kind: str
    slot_index: int | None = None
    unit_index: int | None = None
    item_index: int | None = None
    target_unit_index: int | None = None
    tile_x: int | None = None
    tile_y: int | None = None
    direction: str | None = None


@dataclass(frozen=True)
class Move:
    action: Action
    slots: tuple[int, ...] = ()


@dataclass(frozen=True)
class Counterfactual:
    action: Action
    description: str
    state: StrongholdState


class LivePosition:
    """One request's catalog lookups and model-slot to physical-slot correspondence."""

    def __init__(self, state: StrongholdState, catalog: LiveNameCatalog) -> None:
        self.state = state
        self.catalog = catalog
        self.board = [
            (u, catalog.resolve(u.operator_id, "operator"))
            for u in state.board_units[: sur.SURROGATE_NUM_UNITS]
        ]
        bench = state.bench_slots()
        self.units = {i: (u, catalog.resolve(u.operator_id, "operator")) for i, u in bench.items()}
        self.units.update(enumerate(self.board[: tac.TACTICAL_NUM_BOARD], tac.TACTICAL_NUM_BENCH))
        self.addresses = {i: i for i in bench}
        self.addresses.update(
            {
                i: tac.TACTICAL_NUM_BENCH + u.tile
                for i, (u, _) in self.units.items()
                if i >= tac.TACTICAL_NUM_BENCH and u.tile is not None
            }
        )
        self.copies = Counter(
            e.canonical_id for u, e in self.units.values() if not u.is_golden and e.canonical_id
        )
        self.shop = {
            s.slot_index: (s, catalog.shop_entity(s))
            for s in state.shop_slots
            if s.entity_id and not s.is_sold
        }
        self.items = [
            catalog.resolve(name, "equipment")
            for name in state.item_inventory[: tac.TACTICAL_NUM_EQUIP]
        ]
        self.bond_counts = {
            catalog.resolve(k, "bond").canonical_id: max(0, v)
            for k, v in state.active_bonds.items()
        }
        self.layers = {
            catalog.resolve(k, "bond").canonical_id: max(0, v)
            for k, v in state.active_bond_layers.items()
        }
        self.stage = catalog.resolve(state.stage_id, "stage")
        self.band = catalog.resolve(state.band_id, "band")
        self.devices = {
            tuple(d["pos"]): d
            for d in self.stage.record.get("devices", [])
            if d.get("pos") and d.get("active", not d.get("hidden"))
        }

    @property
    def boss_round(self) -> bool:
        rd = self.catalog.modes["mode_multi_abyss"]["bossRound"]
        return self.state.is_boss_round or self.state.round_index >= int(rd)

    def terrain(self, tile: int) -> dict[str, Any] | None:
        if not self.stage.record or (self.boss_round and self.state.boss_side is None):
            return None
        row, col = divmod(tile, 9)
        row, col = row + 9, col + 2
        if self.boss_round:
            row += int(VISIBILITY["boss_row_shift"])
            if self.state.boss_side == "R":
                col = int(VISIBILITY["mirror_column"]) - col
        stage = self.stage.record
        glyph = stage["rows"][row][col]
        terrain: dict[str, Any] = stage["tiles"][glyph]
        role = self.devices.get((row, col), {}).get("role")
        return terrain | {"device": role} if role else terrain

    def legal_moves(self, mask: dict[str, bool]) -> dict[int, Move]:
        s = self.state
        moves: dict[int, Move] = {}

        def add(primary: int, action: Action, slots: tuple[int, ...] = ()) -> None:
            if not mask or mask.get(action.kind, False):
                moves[primary] = Move(action, slots)

        if s.has_popup:
            return moves
        choice_kind = {
            "strategy_select": "pick_band",
            "adaptation_draft": "pick_adaptation",
            "round_result": "pick_reward",
        }.get(s.phase)
        if choice_kind:
            # Live band/reward dialogs can be recognized before card text is available.
            for i in range(min(tac.TACTICAL_NUM_CHOICES, len(s.adaptation_choices) or 1)):
                add(tac.TACTICAL_PICK_OPTION_BASE + i, Action(choice_kind, slot_index=i))
        if s.phase != "prep":
            return moves

        for i, (slot, entity) in self.shop.items():
            equipment = slot.is_equipment or entity.kind == "equipment"
            capacity = (
                sum(bool(name) for name in s.item_inventory) < tac.TACTICAL_NUM_EQUIP
                if equipment
                else len(s.bench_units) < tac.TACTICAL_NUM_BENCH
            )
            if slot.cost <= s.gold and capacity and s.shop_expanded is not False:
                primary = tac.TACTICAL_EXTRA_SHOP if i == tac.TACTICAL_NUM_SHOP else i
                add(primary, Action("buy_slot", slot_index=i))
        if s.gold >= 1:
            add(tac.TACTICAL_REFRESH, Action("refresh_shop"))
        if s.shop_level < 6 and s.gold >= s.upgrade_cost:
            add(tac.TACTICAL_UPGRADE, Action("upgrade_shop"))
        if self.shop and s.shop_expanded is not False:
            add(tac.TACTICAL_FREEZE, Action("toggle_freeze"))
        if mask.get("use_command"):
            add(tac.TACTICAL_USE_COMMAND, Action("use_command"))
        add(tac.TACTICAL_READY, Action("start_battle"))

        occupied = {unit.tile for unit, _ in self.board if unit.tile is not None}
        terrain = [self.terrain(i) for i in range(tac.TACTICAL_NUM_TILES)]
        for i, address in self.addresses.items():
            _, entity = self.units[i]
            add(tac.TACTICAL_SELL_BENCH_BASE + i, Action("sell_unit", unit_index=address))
            on_board = i >= tac.TACTICAL_NUM_BENCH
            if on_board and len(s.bench_units) < tac.TACTICAL_NUM_BENCH:
                add(
                    tac.TACTICAL_RETREAT_BASE + i - tac.TACTICAL_NUM_BENCH,
                    Action(
                        "retreat_unit",
                        unit_index=address,
                        slot_index=next(
                            j for j in range(tac.TACTICAL_NUM_BENCH) if j not in self.units
                        ),
                    ),
                )
            slots = tuple(
                t
                for t, tile in enumerate(terrain)
                if (on_board or s.deployed < s.deploy_limit or t in occupied)
                and (not self.boss_round or tile is not None or self.units[i][0].tile == t)
                and _placeable(tile, entity)
            )
            if slots:
                add(tac.TACTICAL_PLACE_BASE + i, Action("deploy_unit", unit_index=address), slots)
        for i, item in enumerate(self.items):
            if item.kind == "empty":
                continue
            add(tac.TACTICAL_DESTROY_EQUIP_BASE + i, Action("destroy_equip", item_index=i))
            targets = tuple(u for u in self.addresses if self._can_equip(item, u))
            if targets:
                add(tac.TACTICAL_EQUIP_BASE + i, Action("equip_item", item_index=i), targets)
        return moves

    def _can_equip(self, item: LiveEntity, slot: int) -> bool:
        unit, entity = self.units[slot]
        rec = item.record
        if rec.get("itemType") != "EQUIP" or entity.kind != "operator":
            return False
        if rec.get("noDiy") and entity.record.get("isDiy"):
            return False
        if not str(rec.get("kind")).startswith("consume_on_equip"):
            return True
        golden = unit.is_golden or entity.record.get("isGolden", False)
        return bool(rec.get("buffs")) and all(
            buff["key"] in VISIBILITY["equip_consumes"]
            or (
                buff["key"] in {"use_equip_upgrade_char", "equip_round_start_upgrade_char"}
                and not golden
            )
            for buff in rec["buffs"]
        )

    def action(self, move: Move, slot: int, direction: int = 0) -> Action:
        if move.action.kind == "deploy_unit":
            return replace(
                move.action,
                tile_x=slot % 9,
                tile_y=slot // 9,
                direction=tac.TACTICAL_DIRS[direction].lower(),
            )
        if move.action.kind == "equip_item":
            return replace(move.action, target_unit_index=self.addresses[slot])
        return move.action


def reposition_candidates(pos: LivePosition) -> Iterator[Counterfactual]:
    """Interleave move families so a capped search still considers swaps and equipment."""
    s = pos.state
    if s.phase != "prep" or s.has_popup:
        return
    board = {10 + u.tile: u for u in s.board_units if u.tile is not None}
    bench = s.bench_slots()
    units = board | bench
    entities = {i: pos.catalog.resolve(u.operator_id, "operator") for i, u in units.items()}
    terrain = [pos.terrain(t) for t in range(tac.TACTICAL_NUM_TILES)]
    empty = sorted(
        (t for t in range(len(terrain)) if 10 + t not in board),
        key=lambda t: (abs(4 - t % 9) + abs(1.5 - t // 9), -(t % 9), t),
    )
    if pos.boss_round and not any(terrain):
        empty = []
    elif not any(terrain):
        empty = [t for t in empty if t not in (27, 35, 8)] or empty
    directions = tuple(d.lower() for d in tac.TACTICAL_DIRS)

    def placement(src: int, tile: int, facing: str) -> Counterfactual:
        unit = units[src]
        x, y = tile % 9, tile // 9
        placed = unit.model_copy(
            update=dict(is_deployed=True, tile_x=x, tile_y=y, direction=facing)
        )
        occupant = board.get(10 + tile)
        changes: dict[str, Any] = {}
        if src in bench:
            verb, origin = "Deploy", f"bench {src}"
            changes["bench_units"] = [u for u in s.bench_units if u is not unit]
            changes["board_units"] = [*s.board_units, placed]
            changes["deploy_count"] = s.deployed + 1
        else:
            verb = "Rotate" if occupant is unit else "Swap" if occupant else "Move"
            origin = f"board {unit.tile_x}, {unit.tile_y}"
            replacements = {id(unit): placed}
            if occupant is not None and occupant is not unit:
                replacements[id(occupant)] = occupant.model_copy(
                    update=dict(tile_x=unit.tile_x, tile_y=unit.tile_y)
                )
            changes["board_units"] = [replacements.get(id(u), u) for u in s.board_units]
        return Counterfactual(
            Action("deploy_unit", unit_index=src, tile_x=x, tile_y=y, direction=facing),
            f"{verb} {unit.operator_id} ({origin}) -> ({x}, {y}) {facing}",
            s.model_copy(update=changes),
        )

    def equipment() -> Iterator[Counterfactual]:
        for item, name in enumerate(s.item_inventory[: tac.TACTICAL_NUM_EQUIP]):
            rec = pos.items[item].record
            consume = str(rec.get("kind")).startswith("consume_on_equip")
            if rec.get("itemType") != "EQUIP" or consume:
                continue
            for target, unit in units.items():
                if len(unit.equipment_ids) >= _unit_record(unit, entities[target], pos.catalog).get(
                    "equipSlotNum", 2
                ):
                    continue
                equipped = unit.model_copy(update={"equipment_ids": [*unit.equipment_ids, name]})
                field = "board_units" if target in board else "bench_units"
                roster = s.board_units if target in board else s.bench_units
                yield Counterfactual(
                    Action("equip_item", item_index=item, target_unit_index=target),
                    f"Equip {name} -> {unit.operator_id} (unit {target})",
                    s.model_copy(
                        update={
                            field: [equipped if u is unit else u for u in roster],
                            "item_inventory": s.item_inventory[:item]
                            + s.item_inventory[item + 1 :],
                        }
                    ),
                )

    rotations = (
        placement(src, src - 10, d)
        for d in directions
        for src, u in board.items()
        if d != (u.direction or "right")
    )
    swaps = (
        placement(src, dst - 10, board[src].direction or "right")
        for src, dst in combinations(board, 2)
        if (not pos.boss_round or terrain[dst - 10] is not None)
        and _placeable(terrain[dst - 10], entities[src])
        and _placeable(terrain[src - 10], entities[dst])
    )
    sources = (bench | board) if s.deployed < s.deploy_limit else board
    placements = (
        placement(src, tile, d)
        for tile in empty
        for d in directions
        for src in sources
        if _placeable(terrain[tile], entities[src])
    )
    for group in zip_longest(placements, rotations, swaps, equipment()):
        yield from (candidate for candidate in group if candidate is not None)


def _unit_record(unit: Unit, entity: LiveEntity, catalog: LiveNameCatalog) -> dict[str, Any]:
    rec = entity.record
    if unit.is_golden and rec.get("goldenId"):
        return catalog.resolve(rec["goldenId"], "operator").record or rec
    return rec


def _high_ground(rec: dict[str, Any]) -> bool:
    return (
        rec.get("position") in ("RANGED", "ALL")
        or bool(rec.get("placeOnRanged"))
        or "可以放置于远程位" in (rec.get("trait") or {}).get("desc", "")
    )


def _tile_class(tile: dict[str, Any]) -> str:
    if tile.get("device") in ("crate", "mound"):
        return "forbidden"
    if tile.get("device") == "platform":
        return "ranged"
    if tile.get("device") == "waterPlatform":
        return "melee"
    build = tile.get("buildable")
    if tile.get("height") == "LOW" and build in ("ALL", "MELEE"):
        return "melee"
    if build == "RANGED" or (tile.get("height") == "HIGH" and build == "ALL"):
        return "ranged"
    return "forbidden"


def _placeable(tile: dict[str, Any] | None, entity: LiveEntity) -> bool:
    if not tile:
        return True
    cls = _tile_class(tile)
    return cls == "melee" or (cls == "ranged" and _high_ground(entity.record))


def _scaled(value: int, divisor: int, cap: float) -> float:
    return min(value, divisor * cap) / divisor


def _combat_stats(rec: dict[str, Any]) -> list[float]:
    stats = rec.get("stats") or {}
    prof = rec.get("profession", "")
    ranged = rec.get("position") == "RANGED"
    return [
        (_PROFESSIONS.index(prof) / 8 if prof in _PROFESSIONS else 0),
        ranged,
        ranged or bool(rec.get("canHitFly")),
        rec.get("dmgType") == "arts",
        rec.get("dmgType") == "heal" or prof == "MEDIC",
        min(3, stats.get("maxHp", 0) / 5000),
        min(3, stats.get("atk", 0) / 1500),
        min(2, stats.get("def", 0) / 1000),
        min(1, stats.get("res", 0) / 100),
        min(1, stats.get("blockCnt", 0) / 4),
        min(2, (stats.get("bat") or 1) / 2),
    ]


def _units(frame: Frame, pos: LivePosition, tactical: bool) -> None:
    family = "unit" if tactical else "board"
    units = pos.units if tactical else dict(enumerate(pos.board))
    for i, (u, e) in units.items():
        board = not tactical or i >= tac.TACTICAL_NUM_BENCH
        tile = u.tile if board else None
        rec = _unit_record(u, e, pos.catalog)
        golden = u.is_golden or bool(rec.get("isGolden"))
        items = [pos.catalog.resolve(k, "equipment") for k in u.equipment_ids]
        cap = rec.get("equipSlotNum", 2)
        tier = u.tier if "tier" in u.model_fields_set else e.tier or 1
        row, col = divmod(tile or 0, 9)
        facing = u.direction.upper() if u.direction else None
        common = [
            tier / 6,
            golden,
            min(1, len(items) / cap),
            cap / 4,
            row / 3,
            col / 8,
            *(board and facing == d for d in tac.TACTICAL_DIRS),
            *_combat_stats(rec),
        ]
        token = frame[family + "_tokens"][i]
        if tactical:
            token[:26] = [1, not board, board, 0, 1, *common]
            token[33] = min(1, pos.copies[e.canonical_id] / 3)
        else:
            token[:24] = [1, 1, 0, *common]
            stats = rec.get("stats") or {}
            token[24:26] = [
                min(1, stats.get("cost", 0) / 35),
                min(1, stats.get("respawnTime", 0) / 80),
            ]
        grid = rec.get("rangeGrid") or ([[0, 0]] if rec else [])
        if grid:
            token[26:31] = [
                min(2, len(grid) / 20),
                min(1.5, max(0, *(c for r, c in grid)) / 5),
                min(1.5, max(0, *(-c for r, c in grid)) / 3),
                min(1.5, max(abs(r) for r, c in grid) / 3),
                grid == [[0, 0]],
            ]
        token[31] = _high_ground(rec)
        hits = sum(pos.bond_counts.get(b, 0) for b in rec.get("bonds", []))
        token[32] = _scaled(hits, 10, 1)
        token[38] = any(it.record.get("giveBondId") or it.record.get("canGiveBond") for it in items)
        frame[family + "_ids"][i] = e.vocab_id
        embedded = items[: sur.SURROGATE_MAX_UNIT_ITEMS]
        frame[family + "_item_ids"][i, : len(embedded)] = [it.vocab_id for it in embedded]
        frame[family + "_mask"][i] = 1
        if tile is not None:
            t = frame["tile_tokens"][tile]
            stats = rec.get("stats") or {}
            healer = rec.get("dmgType") == "heal" or rec.get("profession") == "MEDIC"
            t[21:25] = [
                1,
                rec.get("position") != "RANGED" and stats.get("blockCnt", 0) > 0,
                healer,
                golden,
            ]
            token[39:43] = t[5:9]
            dps = stats.get("atk", 0) / max(0.2, stats.get("bat") or 1) / 1000
            for dr, dc in grid:
                if facing is None and (dr or dc):
                    continue
                if facing == "UP":
                    dr, dc = dc, -dr
                elif facing == "DOWN":
                    dr, dc = -dc, dr
                elif facing == "LEFT":
                    dr, dc = -dr, -dc
                y, x = row + dr, col + dc
                if 0 <= y < 4 and 0 <= x < 9:
                    cover = frame["tile_tokens"][9 * y + x]
                    if healer:
                        cover[27] = min(1, cover[27] + 1 / 3)
                    else:
                        cover[25] = min(5, cover[25] + dps)
                        if rec.get("canHitFly") or rec.get("position") == "RANGED":
                            cover[26] = min(5, cover[26] + dps)


def _shared(frame: Frame, pos: LivePosition, tactical: bool) -> None:
    s = pos.state
    for i, t in enumerate(frame["tile_tokens"]):
        row, col = divmod(i, 9)
        t[:2] = [row / 3, col / 8]
        tile = pos.terrain(i)
        if tile is None:
            frame["tile_ids"][i] = VISIBILITY["unknown_entity_id"]
        else:
            cls = _tile_class(tile)
            key = tile["tileKey"]
            t[2:12] = [
                cls == "melee",
                cls == "ranged",
                cls == "forbidden",
                key == "tile_infection",
                key == "tile_mire",
                key == "tile_duel_grassland",
                key == "tile_speedup",
                key == "tile_fence_bound",
                tile.get("device") in ("crate", "mound"),
                tile.get("device") in ("platform", "waterPlatform"),
            ]
            frame["tile_ids"][i] = hash_entity_id(key)
    _units(frame, pos, tactical)
    for i, e in enumerate(pos.catalog.bonds[: sur.SURROGATE_NUM_BONDS]):
        k = e.canonical_id
        count, layers = pos.bond_counts.get(k, 0), pos.layers.get(k, 0)
        thresholds = pos.catalog.ir.bonds[k].thresholds
        tier = sum(count >= v for v in thresholds)
        threshold = next((v for v in thresholds if v > count), 0)
        frame["bond_tokens"][i, :13] = [
            1,
            _scaled(count, 10, 1),
            tier / 4,
            _scaled(layers, 60, 2),
            threshold / 10,
            max(0, threshold - count) / 10,
            count >= thresholds[-1],
            0,
            bool(e.record.get("isCore")),
            bool(e.record.get("isFaction")),
            tier > 0,
            count > 0,
            min(1, len(thresholds) / 4),
        ]
        frame["bond_ids"][i], frame["bond_mask"][i] = e.vocab_id, 1

    # Scale enemies only when the wire flags identify the training mode unambiguously.
    mode = pos.catalog.modes["mode_multi_abyss"] if s.is_ultimate and s.is_alliance else {}
    if not s.is_alliance and s.regulation_level:
        mode = pos.catalog.modes.get(f"mode_single_{s.regulation_level}", {})
    scale = mode.get("enemyScale", {}).get(str(s.round_index), {})
    hp_mul, atk_mul, speed = scale.get("hp", 1), scale.get("atk", 1), scale.get("speed", 1)
    enemies = Counter(pos.catalog.resolve(k, "enemy") for k in s.enemy_wave_hint if k)

    def priority(entry: tuple[LiveEntity, int]) -> tuple[bool, float]:
        enemy, n = entry
        return enemy.record.get("rank") == "BOSS", (enemy.record.get("stats") or {}).get(
            "maxHp", 0
        ) * n

    fly = elite = boss = 0
    for i, (enemy, n) in enumerate(sorted(enemies.items(), key=priority, reverse=True)):
        rec = enemy.record
        stats = rec.get("stats") or {}
        flying, rank = bool(rec.get("isFlyEnemy")), rec.get("rank")
        fly += n * flying
        elite += n * (rank == "ELITE")
        boss += n * (rank == "BOSS")
        if i < sur.SURROGATE_NUM_WAVES:
            frame["wave_mask"][i], frame["wave_ids"][i] = 1, enemy.vocab_id
            frame["wave_tokens"][i, :12] = [
                1,
                min(2, n / 20),
                math.log1p(stats.get("maxHp", 0) * hp_mul) / 14,
                min(3, stats.get("atk", 0) * atk_mul / 3000),
                min(2, stats.get("def", 0) / 2000),
                min(1, stats.get("res", 0) / 100),
                min(2, stats.get("moveSpeed", 0) * speed / 2),
                flying,
                rank == "ELITE",
                rank == "BOSS",
                0,
                min(1, stats.get("lpr", 0) / 10),
            ]
    g = frame["global_vec"]
    g[:4] = [_scaled(s.round_index, 15, 100), pos.boss_round, s.is_ultimate, s.is_alliance]
    frame["global_ids"][:3] = [pos.stage.vocab_id, 0, pos.band.vocab_id]
    alive = min(1, (int(s.hp > 0) + sum(not tm.is_eliminated for tm in s.teammates)) / 4)
    hp = _scaled(s.hp, 45, 2)
    team_hp = _scaled(s.team_hp_total, 180, 2)
    layers = sum(pos.layers.values())
    scaling = [min(3, hp_mul / 5), min(3, atk_mul / 3), min(2, speed / 1.5)]
    n_wave = enemies.total()
    wave = [min(2, n_wave / 40), fly / max(1, n_wave), elite / max(1, n_wave)]
    tiles = frame["tile_tokens"]
    devices = {d.get("role") for d in pos.devices.values()}
    hazards = [
        "blower" in devices,
        any("cnnon" in d["key"] or "cannon" in d["key"] for d in pos.devices.values()),
        "coldWind" in devices,
        "mireController" in devices or tiles[:, 6].any(),
        tiles[:, 7].any(),
        tiles[:, 8].any(),
        tiles[:, 5].any(),
    ]
    if tactical:
        g[4:7] = [s.phase == "strategy_select", s.phase == "adaptation_draft", s.phase == "prep"]
        g[7] = (
            VISIBILITY["unknown_boss_side"]
            if pos.boss_round and s.boss_side is None
            else float(s.boss_side == "R")
        )
        g[8] = alive
        g[10:15] = [
            _scaled(s.gold, 50, 2),
            s.shop_level / 6,
            _scaled(s.upgrade_cost, 15, 2),
            0.2,
            any(slot.is_frozen for slot, _ in pos.shop.values()),
        ]
        g[15:18] = [pos.band.canonical_id == "band_cannot", hp, team_hp]
        g[19:28] = [
            _scaled(s.deployed, 8, 1.5),
            _scaled(s.deploy_limit, 8, 1.5),
            min(1, len(s.bench_units) / 10),
            sum(item.kind != "empty" for item in pos.items) / 5,
            _scaled(s.overflow_stash_count, 5, 1),
            _scaled(s.round_index, 14, 1),
            *scaling,
        ]
        bonds = frame["bond_tokens"]
        g[32:35] = [min(1, sum(bonds[:, 10]) / 10), bonds[:, 2].max(), _scaled(layers, 100, 2)]
        g[44:47] = wave
        g[47:54] = hazards
    else:
        frame["global_ids"][3] = hash_entity_id(f"r{s.round_index}")
        limit = mode.get("rounds", {}).get(str(s.round_index), {}).get("combatTimeLimit", 120)
        g[5:20] = [
            alive,
            hp,
            team_hp,
            s.shop_level / 6,
            _scaled(s.deployed, 8, 1.5),
            _scaled(s.deploy_limit, 8, 1.5),
            _scaled(layers, 100, 3),
            *scaling,
            min(2, limit / 120),
            *wave,
            boss / max(1, n_wave),
        ]
        g[21:28] = hazards


def _frame(tactical: bool) -> Frame:
    # Let the training schema own every shape, dtype and padding convention.
    size = tac.TACTICAL_BIN_BYTES if tactical else sur.SURROGATE_BIN_BYTES
    unpack = tac.unpack_tactical_binary_batch if tactical else sur.unpack_surrogate_binary_batch
    batch = unpack(np.zeros((1, size), dtype=np.uint8), torch.device("cpu"))
    return {k: t[0].numpy() for k, t in batch.items()}


def _batch(frame: Frame, device: torch.device) -> dict[str, torch.Tensor]:
    return {k: torch.from_numpy(a).unsqueeze(0).to(device) for k, a in frame.items()}


def encode_surrogate(pos: LivePosition, device: torch.device) -> dict[str, torch.Tensor]:
    return encode_surrogate_batch([pos], device)


def encode_surrogate_batch(
    positions: Sequence[LivePosition], device: torch.device
) -> dict[str, torch.Tensor]:
    raw = np.zeros((len(positions), sur.SURROGATE_BIN_BYTES), dtype=np.uint8)
    tensors = sur.unpack_surrogate_binary_batch(raw, torch.device("cpu"))
    arrays = {k: v.numpy() for k, v in tensors.items()}
    for i, pos in enumerate(positions):
        _shared({k: a[i] for k, a in arrays.items()}, pos, False)
    return {k: v.to(device) for k, v in tensors.items()}


def encode_tactical(
    pos: LivePosition,
    moves: dict[int, Move],
    device: torch.device,
) -> dict[str, torch.Tensor]:
    frame = _frame(True)
    _shared(frame, pos, True)
    s = pos.state
    for p, move in moves.items():
        frame["primary_mask"][p] = 1
        if tac.is_place_primary(p):
            frame["place_tile_mask"][p - tac.TACTICAL_PLACE_BASE, list(move.slots)] = 1
        elif tac.is_equip_primary(p):
            frame["equip_target_mask"][p - tac.TACTICAL_EQUIP_BASE, list(move.slots)] = 1
    for i, (slot, entity) in pos.shop.items():
        if i == tac.TACTICAL_NUM_SHOP:
            if s.phase == "prep" and not s.has_popup:
                frame["choice_ids"][-1], frame["choice_mask"][-1] = entity.vocab_id, 1
                frame["choice_tokens"][-1, [0, 10, 11, 18]] = [
                    1,
                    slot.cost / 10,
                    (entity.tier or 1) / 6,
                    tac.TACTICAL_EXTRA_SHOP in moves,
                ]
            continue
        equip = slot.is_equipment or entity.kind == "equipment"
        token = frame["shop_tokens"][i]
        token[:7] = [
            1,
            not equip,
            equip,
            _scaled(slot.cost, 10, 100),
            (entity.tier or 1) / 6,
            slot.is_frozen,
            slot.cost <= s.gold,
        ]
        token[7:18] = _combat_stats(entity.record)
        token[12:14] = np.minimum(2, token[12:14])
        copies = pos.copies[entity.canonical_id]
        bonds = entity.record.get("bonds", [])
        token[18:21] = [
            min(1, copies / 3),
            copies == 2,
            _scaled(sum(pos.bond_counts.get(b, 0) for b in bonds), 10, 1),
        ]
        token[22], token[24], token[26] = (
            len(bonds) / 4,
            bool(entity.record.get("giveBondId")),
            i in moves,
        )
        frame["shop_mask"][i], frame["shop_ids"][i] = 1, entity.vocab_id
    for i, item in enumerate(pos.items, tac.TACTICAL_NUM_PLACE_UNITS):
        if item.kind == "empty":
            continue
        frame["unit_ids"][i], frame["unit_mask"][i] = item.vocab_id, 1
        frame["unit_tokens"][i, [0, 3, 5, 8, 25]] = [1, 1, 1 / 6, 0.5, 0.5]
    for i, name in enumerate(s.adaptation_choices[: tac.TACTICAL_NUM_CHOICES]):
        category = {"strategy_select": "band", "adaptation_draft": "choice"}.get(s.phase, "")
        entity = pos.catalog.resolve(name, category)
        frame["choice_ids"][i], frame["choice_mask"][i] = entity.vocab_id, 1
        token = frame["choice_tokens"][i]
        token[:4] = [
            1,
            s.phase == "strategy_select",
            s.phase == "adaptation_draft",
            s.phase == "round_result",
        ]
        token[11:13] = [(entity.tier or 1) / 6, 0.5]
        token[18] = tac.TACTICAL_PICK_OPTION_BASE + i in moves
    for i, tm in enumerate(s.teammates[: tac.TACTICAL_NUM_TEAMMATES]):
        frame["teammate_ids"][i] = pos.catalog.resolve(tm.primary_bond, "bond").vocab_id
        frame["teammate_mask"][i] = 1
        frame["teammate_tokens"][i, :3] = [1, not tm.is_eliminated, _scaled(tm.hp, 45, 2)]
    frame["global_vec"][29:32] = [
        tac.TACTICAL_USE_COMMAND in moves,
        bool(s.adaptation_choices),
        s.phase == "round_result",
    ]
    for name, columns in VISIBILITY["hidden_columns"].items():
        frame[name][..., columns] = 0
    return _batch(frame, device)
