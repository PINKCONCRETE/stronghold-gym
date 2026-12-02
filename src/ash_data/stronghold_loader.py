"""Loader compiling Stronghold-Protocol official-derived JSON tables into GameDataIR."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ash_data.ir import (
    BandSpec,
    BondSpec,
    EnemySpec,
    EquipSpec,
    GameDataIR,
    OperatorSpec,
    ShopTierProb,
)


def _read_json(path: Path) -> dict[str, Any]:
    data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return data


def load_stronghold_protocol_dir(
    data_dir: Path,
    game_version: str | None = None,
    source_commit: str = "submodule",
) -> GameDataIR:
    """Parse a Stronghold-Protocol compiled data directory into validated GameDataIR."""
    config_raw = _read_json(data_dir / "config.json")
    chess_raw = _read_json(data_dir / "chess.json")
    enemies_raw = _read_json(data_dir / "enemies.json")
    items_raw = _read_json(data_dir / "items.json")
    bonds_raw = _read_json(data_dir / "bonds.json")

    def optional_table(name: str) -> dict[str, Any]:
        path = data_dir / (name + ".json")
        return _read_json(path) if path.is_file() else {}

    garrisons = optional_table("garrisons")
    diy = optional_table("backups").get("diy") or {}
    selectable = set(diy.get("ownedPool", ())).union(*diy.get("prototypes", {}).values())

    resolved_version = game_version or str(
        config_raw.get("version", {}).get("id", config_raw.get("season", "unknown"))
    )

    operators: dict[str, OperatorSpec] = {}
    for chess_id, rec in chess_raw.items():
        if not isinstance(rec, dict) or rec.get("isDiy") or not rec.get("charId"):
            continue
        stats = rec.get("stats") or {}
        bat = float(stats.get("bat", 1.0) or 1.0)
        tier = int(rec.get("tier", 1) or 1)
        tags: list[str] = []
        if rec.get("canHitFly"):
            tags.append("anti_air")
        for g_id in rec.get("garrisonIds") or ():
            tags.append(str(g_id))
        operators[chess_id] = OperatorSpec(
            operator_id=chess_id,
            char_id=rec["charId"],
            name=str(rec.get("name") or chess_id),
            tier=max(1, min(6, tier)),
            cost=max(1, int(rec.get("price", 1) or 1)),
            profession=str(rec.get("profession") or "UNKNOWN"),
            bonds=tuple(str(b) for b in (rec.get("bonds") or ())),
            max_hp=max(1, int(stats.get("maxHp", 1000) or 1000)),
            atk=max(0, int(stats.get("atk", 0) or 0)),
            defense=max(0, int(stats.get("def", 0) or 0)),
            res=max(0.0, float(stats.get("res", 0.0) or 0.0)),
            block_count=max(0, int(stats.get("blockCnt", 1) or 0)),
            attack_interval_sec=max(0.1, bat),
            can_hit_air=bool(rec.get("canHitFly", False)),
            mechanic_tags=tuple(tags),
            garrison_descriptions=tuple(
                garrisons.get(g, {}).get("desc") or "" for g in rec.get("garrisonIds") or ()
            ),
        )

    enemies: dict[str, EnemySpec] = {}
    for enemy_key, rec in enemies_raw.items():
        if not isinstance(rec, dict):
            continue
        stats = rec.get("stats") or {}
        rank = str(rec.get("rank") or "").upper()
        tags = [str(t) for t in (rec.get("tags") or ())]
        enemies[enemy_key] = EnemySpec(
            enemy_id=enemy_key,
            name=str(rec.get("name") or enemy_key),
            is_boss=(rank == "BOSS"),
            is_flying=bool(rec.get("isFlyEnemy", False)),
            max_hp=max(1, int(stats.get("maxHp", 1000) or 1000)),
            atk=max(0, int(stats.get("atk", 0) or 0)),
            defense=max(0, int(stats.get("def", 0) or 0)),
            res=max(0.0, float(stats.get("res", 0.0) or 0.0)),
            move_speed=max(0.05, float(stats.get("moveSpeed", 1.0) or 1.0)),
            weight=max(0, int(stats.get("massLevel", 0) or 0)),
            life_point_reduce=max(0, int(stats.get("lifePointReduce", 1) or 0)),
            mechanic_tags=tuple(tags),
        )

    equips: dict[str, EquipSpec] = {}
    for item_id, rec in items_raw.items():
        if not isinstance(rec, dict):
            continue
        item_tags = [str(t) for t in (rec.get("kind"), rec.get("effectId")) if t]
        equips[item_id] = EquipSpec(
            equip_id=item_id,
            name=str(rec.get("name") or item_id),
            cost=max(0, int(rec.get("price", 0) or 0)),
            upgrades_to=str(rec["upgradeChessId"]) if rec.get("upgradeChessId") else None,
            mechanic_tags=tuple(item_tags),
            params=rec.get("params") or {},
        )

    bonds: dict[str, BondSpec] = {}
    for bond_id, rec in bonds_raw.items():
        if not isinstance(rec, dict):
            continue
        raw_thresholds = [int(x) for x in (rec.get("thresholds") or ()) if int(x) > 0]
        if not raw_thresholds:
            raw_thresholds = [max(1, int(rec.get("activeCount", 1) or 1))]
        bonds[bond_id] = BondSpec(
            bond_id=bond_id,
            name=str(rec.get("name") or bond_id),
            thresholds=tuple(raw_thresholds),
            supports_stacking=not bool(rec.get("noStack", False)),
            effect_id=rec.get("effectId") or "",
            params=rec.get("bb") or {},
        )

    shop_tiers: list[ShopTierProb] = []
    modes: dict[str, Any] = config_raw.get("modes") or {}
    ref_mode: dict[str, Any] = modes.get("mode_multi_abyss") or next(iter(modes.values()), {})
    upgrade_prices = list(ref_mode.get("upgradePrices") or [5, 8, 11, 12, 13])
    for lvl in range(1, 7):
        up_cost = int(upgrade_prices[lvl - 1]) if lvl - 1 < len(upgrade_prices) else 0
        shop_tiers.append(ShopTierProb(shop_level=lvl, upgrade_cost=max(0, up_cost)))

    return GameDataIR(
        game_version=resolved_version,
        source_commit=source_commit,
        operators=operators,
        diy_operators={
            k: rec["name"] for k, rec in diy.get("operators", {}).items() if k in selectable
        },
        enemies=enemies,
        shop_tiers=tuple(shop_tiers),
        equips=equips,
        bonds=bonds,
        bands={
            k: BandSpec(
                name=rec["name"],
                initial_lp=rec.get("totalHp") or 0,
                description=rec.get("desc") or "",
                params=rec.get("params") or {},
            )
            for k, rec in optional_table("bands").items()
        },
    )
