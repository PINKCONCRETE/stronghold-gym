"""Exercise both live entry points against the training formats and real HTTP/CLI boundaries."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

import pytest
import torch

from ash_core import tactical_schema as tac
from ash_rl.live_observation import Action, LivePosition, encode_tactical, reposition_candidates
from ash_rl.live_replay_import import (
    ReplayFrame,
    evaluate_parity_records,
    export_bc_shard,
    infer_human_action,
    read_jsonl,
)
from ash_rl.live_state import StrongholdState
from ash_rl.serve_live_bridge import LiveBridgeEngine
from ash_rl.surrogate import BattleSurrogateNet
from ash_rl.tactical_bc import TacticalBCDataset
from test_serve_live_bridge import _estimate, _request, _serving

_PATH = "/v1/suggest_reposition"
_UNIT = {"instance_id": "bench-9", "operator_id": "烈夏"}
_STATE: dict[str, Any] = {
    "round_index": 3,
    "hp": 30,
    "gold": 6,
    "deploy_limit": 8,
    "bench_units": [_UNIT],
}
_BOARD = {
    "instance_id": "u1",
    "operator_id": "Bison",
    "tile_y": 2,
    "tile_x": 8,
    "is_deployed": True,
    "direction": "left",
}
_OFFER = {"slot_index": 3, "entity_id": "烈夏", "cost": 2}


@pytest.fixture(scope="module")
def engine() -> LiveBridgeEngine:
    return LiveBridgeEngine(device="cpu")


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory: pytest.TempPathFactory) -> Path:
    net = BattleSurrogateNet(preset="tiny_1m")
    path = tmp_path_factory.mktemp("live-checkpoint") / "tiny.pt"
    torch.save({"arch_cfg": net.arch_config(), "model_state_dict": net.state_dict()}, path)
    return path


@pytest.mark.parametrize("learned", [False, True])
def test_reposition_http(learned: bool, checkpoint: Path) -> None:
    engine = LiveBridgeEngine(device="cpu", surrogate_checkpoint=checkpoint if learned else None)
    sizes: list[int] = []

    def observe(module: torch.nn.Module, args: tuple[dict[str, torch.Tensor]]) -> None:
        obs = args[0]
        assert torch.is_inference_mode_enabled()
        size = obs["board_ids"].shape[0]
        assert all(v.shape[0] == size for v in obs.values())
        assert obs["board_mask"].sum(1).tolist() == [0, *([1] * (size - 1))]
        sizes.append(size)

    baseline = engine.predict_winrate(_STATE)
    if engine.surrogate is not None:
        engine.surrogate.register_forward_pre_hook(observe)
    with _serving(engine) as port:
        for body, n, k in [
            (_STATE, 33 * 4, 5),
            ({"state": _STATE, "max_candidates": 9, "top_k": 3}, 9, 3),
        ]:
            status, reply = _request(port, "POST", _PATH, body)
            assert status == 200 and reply["candidates_evaluated"] == n
            assert reply["latency_ms"] >= 0 and reply["model_tag"] == engine.model_tag
            _estimate(reply["baseline"], engine.model_tag)
            assert reply["baseline"]["perfect_prob"] == pytest.approx(
                baseline["perfect_prob"], abs=1e-6
            )
            base = reply["baseline"]
            suggestions = reply["suggestions"]
            assert len(suggestions) == k
            scores = []
            for suggestion in suggestions:
                action, estimate = suggestion["action"], suggestion["winrate"]
                assert set(action) == set(asdict(Action("noop")))
                assert action["kind"] == "deploy_unit" and action["unit_index"] == 9
                assert (action["tile_y"], action["tile_x"]) not in {(3, 0), (3, 8), (0, 8)}
                assert suggestion["description"]
                _estimate(estimate, engine.model_tag)
                scores.append((-estimate["perfect_prob"], estimate["expected_lp_loss"]))
                assert suggestion["delta_perfect_prob"] == pytest.approx(
                    estimate["perfect_prob"] - base["perfect_prob"]
                )
                assert suggestion["delta_expected_lp_loss"] == pytest.approx(
                    estimate["expected_lp_loss"] - base["expected_lp_loss"]
                )
            assert scores == sorted(scores)
            if not learned:
                assert suggestions[0]["delta_perfect_prob"] > 0
                assert suggestions[0]["delta_expected_lp_loss"] < 0
                assert suggestions[0]["action"]["direction"] == "right"
    assert sizes == ([133, 10] if learned else [])


def test_reposition_bounds_and_phase(engine: LiveBridgeEngine) -> None:
    with _serving(engine) as port:
        for field, value in [
            ("top_k", 0),
            ("top_k", 21),
            ("max_candidates", 513),
            ("max_candidates", True),
            ("max_candidates", -1),
        ]:
            assert _request(port, "POST", _PATH, {"state": _STATE, field: value})[0] == 400
        updates: list[dict[str, Any]] = [
            {"phase": "combat"},
            {"has_popup": True},
            {"bench_units": []},
        ]
        for update in updates:
            status, reply = _request(port, "POST", _PATH, _STATE | update)
            assert status == 200 and reply["candidates_evaluated"] == 0
            assert reply["suggestions"] == []
            _estimate(reply["baseline"], engine.model_tag)


def test_counterfactual_states(engine: LiveBridgeEngine) -> None:
    ally = _BOARD | {"instance_id": "u2", "tile_x": 1, "direction": "down"}
    state = StrongholdState.model_validate(
        _STATE
        | {
            "board_units": [_BOARD, ally],
            "deploy_limit": 2,
            "item_inventory": ["源石溶剂"],
        }
    )
    original = state.model_dump()
    pos = LivePosition(state, engine.catalog)
    candidates = list(reposition_candidates(pos))
    assert len({c.action for c in candidates}) == len(candidates)
    assert set(c.action.unit_index for c in candidates if c.action.kind == "deploy_unit") == {
        36,
        29,
    }
    swapped = next(c for c in candidates if c.description.startswith("Swap"))
    assert [u.tile_x for u in swapped.state.board_units] == [1, 8]
    assert [u.direction for u in swapped.state.board_units] == ["left", "down"]
    assert {c.action.target_unit_index for c in candidates if c.action.kind == "equip_item"} == {
        36,
        29,
        9,
    }
    assert state.model_dump() == original
    score = engine.predict_winrate(state)["perfect_prob"]
    for c in candidates:
        if (
            c.action.unit_index == 36
            and c.action.tile_x == 8
            and c.action.tile_y == 2
            and c.action.direction == "right"
        ) or c.action.target_unit_index == 36:
            assert engine.predict_winrate(c.state)["perfect_prob"] > score
    assert sum(c.description.startswith("Rotate") for c in candidates) == 6

    known = LivePosition(
        StrongholdState.model_validate(_STATE | {"stage_id": "act3autochess_m01"}), engine.catalog
    )
    tiles = {(c.action.tile_y, c.action.tile_x) for c in reposition_candidates(known)}
    assert tiles
    for y, x in tiles:
        assert x is not None and y is not None
        tile = known.terrain(9 * y + x)
        assert tile is not None
        assert tile["buildable"] in {"ALL", "MELEE"} or tile.get("device") == "waterPlatform"


def _frame(
    state: dict[str, Any], step: int, action: Action | None = None, **fields: Any
) -> dict[str, Any]:
    return {
        "state": state,
        "step_index": step,
        "timestamp_monotonic": step + 2.5,
        "action": asdict(action or Action("noop")),
        **fields,
    }


@pytest.mark.parametrize(
    ("before", "after", "expected"),
    [
        (
            {"shop_slots": [_OFFER]},
            {"shop_slots": [_OFFER | {"is_sold": True}]},
            Action("buy_slot", slot_index=3),
        ),
        ({"shop_slots": [_OFFER]}, {"shop_slots": [], "gold": 4}, Action("buy_slot", slot_index=3)),
        ({}, {"shop_level": 2}, Action("upgrade_shop")),
        (
            {"shop_slots": [_OFFER]},
            {"gold": 5, "shop_slots": [_OFFER | {"entity_id": "Bison"}]},
            Action("refresh_shop"),
        ),
        (
            {},
            {"bench_units": [], "board_units": [_BOARD | {"operator_id": "烈夏"}]},
            Action("deploy_unit", unit_index=9, tile_x=8, tile_y=2, direction="left"),
        ),
        (
            {"board_units": [_BOARD]},
            {"board_units": [_BOARD | {"tile_x": 1, "direction": "up"}]},
            Action("deploy_unit", unit_index=36, tile_x=1, tile_y=2, direction="up"),
        ),
        (
            {"board_units": [_BOARD]},
            {"board_units": [_BOARD | {"direction": "right"}]},
            Action("deploy_unit", unit_index=36, tile_x=8, tile_y=2, direction="right"),
        ),
        (
            {"board_units": [_BOARD]},
            {"board_units": [], "bench_units": [_UNIT, _BOARD]},
            Action("retreat_unit", unit_index=36, slot_index=1),
        ),
        (
            {"board_units": [_BOARD]},
            {"board_units": [], "gold": 7},
            Action("sell_unit", unit_index=36),
        ),
        (
            {"board_units": [_BOARD], "item_inventory": ["A", "B"]},
            {"board_units": [_BOARD | {"equipment_ids": ["B"]}], "item_inventory": ["A"]},
            Action("equip_item", item_index=1, target_unit_index=36),
        ),
        ({}, {"phase": "coop_defense"}, Action("start_battle")),
        ({}, {"round_index": 4}, Action("start_battle")),
        ({}, {}, Action("noop")),
    ],
)
def test_passive_diff(before: dict[str, Any], after: dict[str, Any], expected: Action) -> None:
    current = _frame(_STATE | before, 4)
    following = _frame(_STATE | after, 5)
    assert infer_human_action(current, following) == expected
    assert infer_human_action(current, following | {"match_id": "other"}) == Action("noop")
    assert infer_human_action(current, following | {"step_index": 0}) == Action("noop")
    explicit = Action("toggle_freeze")
    assert infer_human_action(current | {"action": asdict(explicit)}, following) == explicit


def test_binary_shard(engine: LiveBridgeEngine, tmp_path: Path) -> None:
    state = _STATE | {"board_units": [_BOARD], "item_inventory": ["源石溶剂"]}
    mask = {"equip_item": True, "deploy_unit": True}
    deploy = Action("deploy_unit", unit_index=9, tile_x=2, tile_y=1, direction="up")
    equip = Action("equip_item", item_index=0, target_unit_index=36)
    frames = [
        _frame(state, 0, deploy, action_mask=mask, value_coop=-2.0, value_comp=1.5),
        _frame(state, 1, equip, action_mask=mask),
        _frame(state, 2),
        _frame(state | {"phase": "combat"}, 3),
    ]
    out = tmp_path / "bc"
    meta = export_bc_shard(frames, out, catalog=engine.catalog)
    assert meta == json.loads((out / "meta.json").read_text())
    assert meta["total_samples"] == 3 and meta["skipped_noop"] == 1
    data = TacticalBCDataset(out)
    assert len(data) == 3
    assert data.actions.tolist() == [
        [tac.TACTICAL_PLACE_BASE + 9, 11, 1],
        [tac.TACTICAL_EQUIP_BASE, 10, 0],
        [tac.TACTICAL_READY, 0, 0],
    ]
    assert data[0][2:] == (-2.0, 1.5) and data[1][2:] == (0.0, 0.0)
    assert (out / "obs_bin.u8").stat().st_size == 3 * tac.TACTICAL_BIN_BYTES
    obs = tac.unpack_tactical_binary_batch(data.obs, engine.device)
    pos = LivePosition(StrongholdState.model_validate(state), engine.catalog)
    expected = encode_tactical(pos, pos.legal_moves(mask), engine.device)
    for name, tensor in expected.items():
        torch.testing.assert_close(obs[name][:1], tensor, rtol=0, atol=0)
    assert obs["place_tile_mask"][0, 9, 11] and obs["equip_target_mask"][1, 0, 10]


def _parity(round_index: int, won: bool, loss: int) -> dict[str, Any]:
    return {
        "match_id": "human",
        "game_version": "act3autochess@V3_1",
        "pre_battle_state": _STATE | {"round_index": round_index},
        "live_outcome": {
            "round_index": round_index,
            "won": won,
            "hp_delta": -loss,
            "remaining_hp": 30 - loss,
            "duration_seconds": 40.0,
        },
    }


def test_parity_metrics(engine: LiveBridgeEngine) -> None:
    records = [_parity(3, True, 0), _parity(3, True, 4), _parity(4, False, 12)]
    estimates = [engine.predict_winrate(r["pre_battle_state"]) for r in records]
    probs = [e["perfect_prob"] for e in estimates]
    errors = [e["expected_lp_loss"] - loss for e, loss in zip(estimates, (0, 4, 12), strict=True)]
    report = evaluate_parity_records(records, engine)
    assert report["n_records"] == 3
    assert (
        report["perfect_accuracy"] == sum((p >= 0.5) == (i == 0) for i, p in enumerate(probs)) / 3
    )
    assert report["perfect_brier"] == pytest.approx(
        ((1 - probs[0]) ** 2 + probs[1] ** 2 + probs[2] ** 2) / 3
    )
    assert report["lp_loss_bias"] == pytest.approx(sum(errors) / 3)
    assert report["lp_loss_mae"] == pytest.approx(sum(map(abs, errors)) / 3)
    assert (
        report["p90_calibration"]
        == sum(e["p90_lp_loss"] >= loss for e, loss in zip(estimates, (0, 4, 12), strict=True)) / 3
    )
    assert report["per_round"]["3"]["n_records"] == 2
    assert report["per_round"]["3"]["mean_remaining_hp"] == 28
    assert report["per_round"]["4"]["lp_loss_bias"] == pytest.approx(errors[-1])
    assert evaluate_parity_records([], engine)["n_records"] == 0


def test_installed_import_cli(tmp_path: Path, checkpoint: Path) -> None:
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    first, second = inputs / "a.jsonl", inputs / "b.jsonl"
    first.write_text(
        "\n".join(
            json.dumps(r)
            for r in [_frame(_STATE, 0), _parity(3, True, 0), _frame(_STATE | {"shop_level": 2}, 1)]
        ),
        encoding="utf-8",
    )
    second.write_text(json.dumps(_frame(_STATE | {"phase": "combat"}, 2)), encoding="utf-8")
    out, parity = tmp_path / "bc", tmp_path / "reports" / "parity.json"
    cli = shutil.which("ash-live-import", path=str(Path(sys.executable).parent))
    assert cli
    run = subprocess.run(
        [
            cli,
            "--inputs",
            str(inputs),
            str(first),
            "--out-bc-dir",
            str(out),
            "--out-parity-json",
            str(parity),
            "--surrogate-checkpoint",
            str(checkpoint),
            "--keep-noop",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    summary = json.loads(run.stdout)
    assert summary["frames"] == 3 and summary["parity_records"] == 1
    assert summary["bc"]["noop_samples"] == 2 and summary["bc"]["ready_samples"] == 0
    data = TacticalBCDataset(out)
    assert data.actions[:, 0].tolist() == [
        tac.TACTICAL_UPGRADE,
        tac.TACTICAL_READY,
        tac.TACTICAL_READY,
    ]
    obs = tac.unpack_tactical_binary_batch(data.obs, torch.device("cpu"))
    assert obs["primary_mask"][1:].nonzero().tolist() == [
        [0, tac.TACTICAL_READY],
        [1, tac.TACTICAL_READY],
    ]
    report = json.loads(parity.read_text())
    assert report["n_records"] == 1 and report["model_tag"] == "tiny_1m"
    assert report["per_round"]["3"]["mean_duration_seconds"] == 40


def test_bad_input_is_located(tmp_path: Path) -> None:
    path = tmp_path / "broken.jsonl"
    path.write_text(json.dumps(_frame(_STATE, 0)) + "\n{}\n", encoding="utf-8")
    rows = read_jsonl([path])
    assert isinstance(next(rows), ReplayFrame)
    with pytest.raises(ValueError, match=r"broken\.jsonl:2:"):
        next(rows)
