"""Meta skill/module loadouts and 12-slot DIY outer-aid presets for Regulation.

References:
  - Official Stronghold-Protocol: Regulation (`act3autochess@V3_1`) `backups.json` DIY slots
    and `shared/protocol.js` `loadoutOptions` / `shared/diy.js` `validateDiyPicks`.
  - Community frame-accurate DPS analysis (`pride7/weishu`, PRTS Wiki).
"""

from __future__ import annotations

from typing import Any

# High-impact Regulation skill/module overrides (baseChessId -> {skill: 0-based idx, module: id}).
META_V3_1_LOADOUT: dict[str, dict[str, Any]] = {
    # 蓝毒: S1 二重射击·自动 (伊比利亚平方成长核心)
    "chess_char_2_02_a": {"skill": 0, "module": "uniequip_002_bluep"},
    # 棘刺: S3 至高之术
    "chess_char_5_04_a": {"skill": 2, "module": "uniequip_002_thorns"},
    # 佩佩: S3 时光震荡
    "chess_char_5_06_a": {"skill": 2, "module": "uniequip_002_pepe"},
    # 圣聆初雪: S2 霜涛覆岭 (永续群法+寒冷, 长战稳定输出不罚站)
    "chess_char_5_07_a": {"skill": 1, "module": "uniequip_002_sbell2"},
    # 乌尔比安: S3 必须开辟的通路
    "chess_char_5_10_a": {"skill": 2, "module": "uniequip_002_ulpia"},
    # 老鲤: S2 驱凶辟邪 (大炎双倍层数吃满)
    "chess_char_5_19_a": {"skill": 1, "module": "uniequip_002_lmlee"},
    # 烛煌: S2 沸血燎原 (可自主点火触发420%灼燃爆发天赋)
    "chess_char_6_02_a": {"skill": 1, "module": "uniequip_002_blaze2"},
    # 酒神: S3 空剧场
    "chess_char_6_07_a": {"skill": 2, "module": "uniequip_002_phatm2"},
    # 逻各斯: S3 延异视阈
    "chess_char_6_08_a": {"skill": 2, "module": "uniequip_002_logos"},
    # 真言: S3 无言为真
    "chess_char_6_09_a": {"skill": 2, "module": "uniequip_002_mantra"},
    # 史尔特尔: S3 黄昏
    "chess_char_6_13_a": {"skill": 2, "module": "uniequip_002_surtr"},
    # 锏: S3 归于宁静
    "chess_char_6_14_a": {"skill": 2, "module": "uniequip_002_blkkgt"},
    # 夕: S2 泼墨淋漓
    "chess_char_6_17_a": {"skill": 1, "module": "uniequip_002_dusk"},
}

# 12-slot Regulation outer-aid DIY roster (6x Tier-5 + 6x Tier-6, all distinct owned 6★ kitted ops).
# During CUSTOM_CHECK, the RL policy dynamically chooses 0-2 Tier-5 and 0-2 Tier-6 picks to bring
# into the shop based on the match's unbanned core bonds and selected strategy.
META_V3_1_DIY_PICKS: dict[str, dict[str, Any]] = {
    # ---- Tier 6 DIY slots (Shop Level 6 Boss-killer carries) ----
    # 维什戴尔 (S3 爆裂黎明, BOM-X — 泛用/配合变形同构体转奥术核)
    "chess_char_6_diy1_a": {
        "charId": "char_1035_wisdel",
        "skillIndex": 2,
        "uniEquipId": "uniequip_002_wisdel",
    },
    # 赤刃明霄陈 (S3 赤霄·天喟, AFT-X — 大炎顶级爆发核)
    "chess_char_6_diy2_a": {
        "charId": "char_1050_chen3",
        "skillIndex": 2,
        "uniEquipId": "uniequip_002_chen3",
    },
    # 新约能天使 (S3 使命必达！, GEE-X — 大炎高频物理核)
    "chess_char_6_diy3_a": {
        "charId": "char_1041_angel2",
        "skillIndex": 2,
        "uniEquipId": "uniequip_002_angel2",
    },
    # 望 (S3 天下劫, TRP-X — 大炎多目标爆发)
    "chess_char_6_diy4_a": {
        "charId": "char_2027_wang",
        "skillIndex": 2,
        "uniEquipId": "uniequip_002_wang",
    },
    # 焰影苇草 (S3 生命火种, INC-X — 维多利亚群法+治疗)
    "chess_char_6_diy5_a": {
        "charId": "char_1020_reed2",
        "skillIndex": 2,
        "uniEquipId": "uniequip_002_reed2",
    },
    # 银灰 (S3 真银斩, LOR-X — 谢拉格反隐群体物理)
    "chess_char_6_diy6_a": {
        "charId": "char_172_svrash",
        "skillIndex": 2,
        "uniEquipId": "uniequip_002_svrash",
    },
    # ---- Tier 5 DIY slots (Shop Level 5 carries / elemental / anti-armor) ----
    # 塑心 (S3 自由的探戈, RIT-X — 凋亡损伤爆发)
    "chess_char_5_diy1_a": {
        "charId": "char_245_cello",
        "skillIndex": 2,
        "uniEquipId": "uniequip_002_cello",
    },
    # 提丰 (S3 永恒狩猎, SIE-X — 锁定领袖无视防御)
    "chess_char_5_diy2_a": {
        "charId": "char_2012_typhon",
        "skillIndex": 2,
        "uniEquipId": "uniequip_002_typhon",
    },
    # 莱伊 (S3 得见光芒, HUN-X — 超高DPH单发破甲)
    "chess_char_5_diy3_a": {
        "charId": "char_4117_ray",
        "skillIndex": 2,
        "uniEquipId": "uniequip_002_ray",
    },
    # 司霆惊蛰 (S3 天地通明, LIB-X — 大炎群体法伤)
    "chess_char_5_diy4_a": {
        "charId": "char_1043_leizi2",
        "skillIndex": 2,
        "uniEquipId": "uniequip_002_leizi2",
    },
    # 号角 (S3 终极防线, FOR-X — 维多利亚超远群体物理)
    "chess_char_5_diy5_a": {
        "charId": "char_4039_horn",
        "skillIndex": 2,
        "uniEquipId": "uniequip_002_horn",
    },
    # 阿斯卡纶 (S2 恩赐, AMB-X — 群体减速+持续法伤)
    "chess_char_5_diy6_a": {
        "charId": "char_4132_ascln",
        "skillIndex": 1,
        "uniEquipId": "uniequip_002_ascln",
    },
}

LOADOUT_PRESETS: dict[str, dict[str, dict[str, Any]]] = {
    "default": {},
    "meta_v3_1": META_V3_1_LOADOUT,
    "meta_v3_1_1": {
        **META_V3_1_LOADOUT,
        "chess_char_1_20_a": {"skill": 1, "module": "uniequip_002_caledo"},  # 镜匠
        "chess_char_2_24_a": {"skill": 1, "module": "uniequip_002_bdhkgt"},  # 截云
        "chess_char_3_27_a": {"skill": 1, "module": "uniequip_002_swire"},  # 诗怀雅
    },
}

DIY_PRESETS: dict[str, dict[str, dict[str, Any]]] = {
    "none": {},
    "meta_v3_1": META_V3_1_DIY_PICKS,
    "meta_v3_1_1": {
        **META_V3_1_DIY_PICKS,
        "chess_char_6_diy5_a": {
            "charId": "char_4152_morphs",  # 莫菲丝 and her summon 卡尔顿
            "skillIndex": 2,
            "uniEquipId": "uniequip_002_morphs",
        },
    },
}


def _version_preset(preset: str, game_version: str | None, empty: str) -> str:
    if game_version is None or preset not in {"meta_v3_1", "meta_v3_1_1"}:
        return preset
    return {"act3autochess@V3_1": "meta_v3_1", "act3autochess@V3_1_1": "meta_v3_1_1"}.get(
        game_version, empty
    )


def resolve_loadout_config(
    preset: str = "default",
    overrides: dict[str, dict[str, Any]] | None = None,
    game_version: str | None = None,
) -> dict[str, dict[str, Any]]:
    """Resolve named loadout preset merged with optional per-operator overrides."""
    preset = _version_preset(preset, game_version, "default")
    if preset not in LOADOUT_PRESETS:
        msg = f"Unknown loadout_preset '{preset}'. Choose from {sorted(LOADOUT_PRESETS)}."
        raise ValueError(msg)
    merged = {k: dict(v) for k, v in LOADOUT_PRESETS[preset].items()}
    if overrides:
        for k, v in overrides.items():
            merged[k] = dict(v)
    return merged


def resolve_diy_config(
    preset: str = "none",
    overrides: dict[str, dict[str, Any]] | None = None,
    game_version: str | None = None,
) -> dict[str, dict[str, Any]]:
    """Resolve named DIY outer-aid preset merged with optional per-slot overrides."""
    preset = _version_preset(preset, game_version, "none")
    if preset not in DIY_PRESETS:
        msg = f"Unknown diy_preset '{preset}'. Choose from {sorted(DIY_PRESETS)}."
        raise ValueError(msg)
    merged = {k: dict(v) for k, v in DIY_PRESETS[preset].items()}
    if overrides:
        for k, v in overrides.items():
            merged[k] = dict(v)
    return merged
