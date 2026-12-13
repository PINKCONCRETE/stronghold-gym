"""Regulation rotation, upstream preset validation, and real two-version IPC regressions."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from ash_core import surrogate_schema as sur
from ash_core import tactical_schema as tac
from ash_core.config import MatchFormat, ModeConfig
from ash_core.loadouts import DIY_PRESETS, LOADOUT_PRESETS
from ash_core.shard_metadata import CONTENT_IDS, TACTICAL_ENCODING, check_shard_encoding
from ash_data.diff import diff_ir
from ash_data.stronghold_loader import load_stronghold_protocol_dir
from ash_data.version_workflow import resolve_sp_version_dir
from ash_rl.live_observation import LivePosition, encode_surrogate, encode_tactical
from ash_rl.live_state import LiveNameCatalog, StrongholdState, hash_entity_id
from ash_rl.serve_live_bridge import LiveBridgeEngine
from ash_sim.backend import NodeIpcBackend
from ash_sim.tactical_env import StrongholdTacticalEnv

SP = Path(__file__).resolve().parents[1] / "third_party" / "stronghold-protocol"
OLD = "act3autochess@V3_1"
LIVE = "act3autochess@V3_1_1"
CPU = torch.device("cpu")


def test_regulation_rotation_and_effects() -> None:
    old, new = (load_stronghold_protocol_dir(resolve_sp_version_dir(SP, v)) for v in (OLD, LIVE))
    diff = diff_ir(old, new)
    assert (diff.old_version, diff.new_version) == (OLD, LIVE)
    assert {op.name for op in new.operators.values() if op.char_id in diff.added_characters} == {
        "镜匠",
        "截云",
        "诗怀雅",
    }
    assert {op.name for op in old.operators.values() if op.char_id in diff.removed_characters} == {
        "矩",
        "乌有",
    }
    assert diff.added_diy_operators == ("char_4152_morphs",)
    assert new.diy_operators[diff.added_diy_operators[0]] == "莫菲丝"
    for bond, band in (("kjerag", "band_kjerag2"), ("siracusa", "band_siracusa")):
        key = bond + "Ship"
        effect = "bondeffect_" + bond
        assert key in diff.modified_bonds and band in diff.modified_bands
        assert old.bonds[key].effect_id == new.bands[band].params[effect] == effect + "_2"
        assert new.bonds[key].effect_id == effect
        assert new.bonds[key].thresholds == (3, 6)
    assert "不眠雪山" in new.bands["band_kjerag2"].description
    assert new.bands["band_kjerag2"].params["chess"] == "chess_char_3_08_a"
    assert new.bands["band_bonus"].initial_lp == 18
    assert old.bands["band_pith"].params["chess"] == "chess_char_3_23_a"
    assert new.bands["band_pith"].params["chess"] == "chess_char_3_22_a"
    assert "chess_item_3_15_e_a" in diff.modified_equips
    assert "enemy_1111_ucommd_2" in diff.added_enemies


@pytest.mark.parametrize(("version", "preset"), [(OLD, "meta_v3_1"), (LIVE, "meta_v3_1_1")])
def test_presets_pass_upstream_validation(version: str, preset: str) -> None:
    for requested in ("meta_v3_1", "meta_v3_1_1"):
        mode = ModeConfig(game_version=version, loadout_preset=requested, diy_preset=requested)
        assert mode.resolved_loadout() == LOADOUT_PRESETS[preset]
        assert mode.resolved_diy() == DIY_PRESETS[preset]
    script = """
        import assert from 'node:assert/strict';
        import {readFileSync} from 'node:fs';
        import {getVersionData, setData} from './server/data.js';
        import {checkLoadout} from './shared/protocol.js';
        import {validateDiyPicks} from './shared/diy.js';
        const [version, loadout, diy] = JSON.parse(readFileSync(0, 'utf8'));
        const data = getVersionData(version, {log:{}});
        setData(data);
        const checked = checkLoadout(loadout, id => data.chess[id]);
        assert.ok(checked.ok, checked.detail);
        const roster = validateDiyPicks(diy, {data});
        assert.ok(roster.ok, roster.detail);
        assert.equal(Object.keys(roster.picks).length, 12);
        for (const id of Object.keys(loadout)) {
            for (const bond of data.chess[id].bonds) assert.ok(data.bonds[bond], bond);
        }
        assert.ok(Object.values(data.bands).every(b => b.bondIds.every(id => data.bonds[id])));
    """
    subprocess.run(
        ["node", "--input-type=module", "-e", script],
        cwd=SP,
        check=True,
        input=json.dumps([version, LOADOUT_PRESETS[preset], DIY_PRESETS[preset]]),
        encoding="utf-8",
    )


def test_live_rotation_and_fixed_layout() -> None:
    engine = LiveBridgeEngine(device=CPU)
    catalog = engine.catalog
    assert catalog.ir.game_version == ModeConfig().game_version == LIVE
    for name, kind, key in [
        ("镜匠", "operator", "chess_char_1_20_a"),
        ("截云", "operator", "chess_char_2_24_a"),
        ("诗怀雅", "operator", "chess_char_3_27_a"),
        ("莫菲丝", "operator", "char_4152_morphs"),
        ("烈夏", "operator", "chess_char_1_16_a"),
        ("源石溶剂", "equipment", "chess_item_1_05_e_a"),
        ("定期存折", "equipment", "chess_item_3_15_e_a"),
        ("乌萨斯突击者队长", "enemy", "enemy_1111_ucommd_2"),
    ]:
        ent = catalog.resolve(name, kind)
        assert ent.canonical_id == key and ent.vocab_id == hash_entity_id(key)
    for name in ("矩", "乌有"):
        assert catalog.resolve(name, "operator").record["name"] == name
    assert LiveNameCatalog(resolve_sp_version_dir(SP, OLD)).ir.game_version == OLD
    state = StrongholdState.model_validate(
        {
            "round_index": 11,
            "hp": 10,
            "gold": 8,
            "board_units": [
                {"instance_id": str(i), "operator_id": name, "tile_y": 1, "tile_x": i}
                for i, name in enumerate(("镜匠", "截云", "莫菲丝"))
            ]
            + [
                {
                    "instance_id": "ironhide",
                    "operator_id": "chess_char_5_22_b",
                    "tile_y": 1,
                    "tile_x": 3,
                    "equipment_ids": ["源石溶剂"] * 6,
                }
            ],
            "shop_slots": [
                {"slot_index": 5, "entity_id": "定期存折", "is_equipment": True, "cost": 2}
            ],
        }
    )
    pos = LivePosition(state, catalog)
    moves = pos.legal_moves({"buy_slot": True})
    obs = encode_tactical(pos, moves, CPU)
    assert obs["choice_ids"][0, -1].item() == hash_entity_id("chess_item_3_15_e_a")
    assert moves[tac.TACTICAL_EXTRA_SHOP].action.slot_index == 5
    assert engine.select_action(state, {"buy_slot": True})["action"]["slot_index"] == 5
    assert 0 <= engine.predict_winrate(state)["perfect_prob"] <= 1
    assert len(catalog.bonds) == 26 and obs["choice_ids"].shape == (1, 64)
    assert obs["shop_ids"].shape == (1, 5) and obs["tile_ids"].shape == (1, 36)
    board = encode_surrogate(pos, CPU)
    assert board["board_item_ids"].shape == (1, 12, 4)
    assert board["board_tokens"][0, 3, 5:7].tolist() == [1, 1.5]
    assert (tac.TACTICAL_BIN_BYTES, sur.SURROGATE_BIN_BYTES) == (20303, 9790)


def _mode(version: str, seats: int) -> ModeConfig:
    return ModeConfig(
        game_version=version,
        num_seats=seats,
        match_format=MatchFormat.ALLIANCE if seats > 1 else MatchFormat.SOLO_STANDARD,
        loadout_preset="meta_v3_1_1",
        diy_preset="meta_v3_1_1",
    )


@pytest.mark.parametrize("version", [OLD, LIVE])
@pytest.mark.parametrize(("seats", "start"), [(1, 1), (2, 1), (4, 1), (2, 11), (4, 12)])
def test_real_tactical_episode(version: str, seats: int, start: int) -> None:
    env = StrongholdTacticalEnv(
        mode=_mode(version, seats),
        controlled_seats=tuple(range(seats)),
        wait_full_match=True,
        endgame_sandbox=start > 1,
        start_round=None if start == 11 else start,
    )
    try:
        raw, _, info = env.reset(seed=101)
        assert info["game_version"] == version and info["start_round"] == start
        if start > 1:
            assert (info["round"], info["decision_kind"]) == (start, "prep")
        for _ in range(200):
            obs = tac.unpack_tactical_binary_batch(raw[None], CPU)
            mask = obs["primary_mask"][0].numpy()
            action = (
                tac.TACTICAL_READY if mask[tac.TACTICAL_READY] else int(np.flatnonzero(mask)[0])
            )
            raw, _, _, done, info = env.step(action)
            if done:
                break
        assert done and info["has_full_summary"]
        assert info["sim_errors"] == info["match_errors"] == 0
    finally:
        env.close()


def test_paired_surrogate_battles_and_worker_version_switch() -> None:
    backend = NodeIpcBackend()
    try:
        for version in (OLD, LIVE, "act2autochess"):
            mode = _mode(version, 1)
            result: dict[str, Any] = backend.rpc_raw(
                {
                    "cmd": "collect_surrogate_episode",
                    "mode": mode.model_dump(),
                    "seed": 101,
                    "loadout": mode.resolved_loadout(),
                    "diy": mode.resolved_diy(),
                    "bot_rehearsal": 0,
                    "perturb_per_round": 2,
                    "max_samples_per_episode": 220,
                }
            )
            assert result["match_errors"] == result["sim_errors"] == 0
            assert len(result["obs_bin"]) == result["total_samples"] * sur.SURROGATE_BIN_BYTES
            meta = np.asarray(result["meta"]).reshape(-1, sur.SURROGATE_META_DIM)
            clean = set(meta[meta[:, 0] == 0, 3])
            perturbed = meta[meta[:, 0] > 0]
            assert len(perturbed) and set(perturbed[:, 3]) <= clean
            if version != "act2autochess":
                assert np.any(perturbed[:, 2] == 1)  # actual SharedBossPool counterfactual
    finally:
        backend.close()


def test_release_fingerprints() -> None:
    script = """
        import {VERSIONS} from './shared/versions.js';
        import {buildContentSet} from './server/plugins/contentSet.js';
        const registry = {};
        console.log(JSON.stringify(Object.fromEntries(VERSIONS.map(({id}) =>
            [id, buildContentSet({registry, version:id}).cs]))));
    """
    assert (
        json.loads(subprocess.check_output(["node", "--input-type=module", "-e", script], cwd=SP))
        == CONTENT_IDS
    )


@pytest.mark.parametrize("recorded", [None, "obsolete", CONTENT_IDS[LIVE]])
def test_shard_rules_separate_from_layout(tmp_path: Path, recorded: str | None) -> None:
    meta: dict[str, Any] = {"schema_version": TACTICAL_ENCODING}
    if recorded is not None:
        meta["content_ids"] = [[LIVE, recorded]]
    (tmp_path / "meta.json").write_text(json.dumps(meta))
    if recorded == CONTENT_IDS[LIVE]:
        check_shard_encoding(tmp_path, TACTICAL_ENCODING, allow_legacy=False)
    else:
        with pytest.raises(ValueError, match="rules fingerprint"):
            check_shard_encoding(tmp_path, TACTICAL_ENCODING, allow_legacy=True)
