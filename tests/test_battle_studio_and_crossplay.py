"""Tests for frame-by-frame battle capture, HTML studio, cross-play, and sp-ai/1 bridge."""

from __future__ import annotations

import numpy as np

from ash_core.config import DifficultyMode, MatchFormat, ModeConfig, TickRateConfig
from ash_rl.baselines import HeuristicStrongholdPolicy
from ash_rl.battle_viewer import render_battle_studio_html
from ash_rl.serve_sp_ai import decide_sp_ai
from ash_rl.visualizer import record_episode_trace


def test_frame_capture_mixed_teammates_and_html_export() -> None:
    """Real act3autochess@V3_1 match records frame-by-frame battles, pool telemetry, and HTML."""
    mode = ModeConfig(
        game_version="act3autochess@V3_1",
        difficulty=DifficultyMode.ULTIMATE,
        match_format=MatchFormat.ALLIANCE,
        teammate_strategies=("ioleta", "adaptive", "legacy"),
        tick_rate=TickRateConfig(normal_fps=30, boss_fps=20),
    )
    trace = record_episode_trace(
        HeuristicStrongholdPolicy(),
        "heuristic_test",
        seed=7,
        mode=mode,
        max_steps=30,
        record_battle_frames=True,
        frame_stride=6,
    )
    summary = trace["summary"]
    assert summary["teammate_strategies"] == {
        "1": "ioleta",
        "2": "adaptive",
        "3": "legacy",
    }
    assert len(trace["battles"]) >= 1
    first_battle = trace["battles"][0]
    assert first_battle["fps"] == 30
    assert len(first_battle["tiles"]) > 0
    assert len(first_battle["roster"]) > 0
    assert len(first_battle["frames"]) >= 2
    assert first_battle["outcome"] is not None

    # Verify shared pool & wave faction telemetry in prep viz
    first_viz = trace["frames"][0]["viz"]
    assert first_viz is not None
    assert first_viz["pool_total_left"] > 0
    assert len(first_viz["factions"]) == 3
    assert "1" in first_viz["pool_by_tier"]

    html = render_battle_studio_html(trace)
    assert "<!DOCTYPE html>" in html
    assert "battleCanvas" in html
    assert "heuristic_test" in html


def test_mixed_teammate_pool_assigns_distinct_strategies() -> None:
    """mixed mode must assign distinct built-in strategies across the 3 AI seats."""
    mode = ModeConfig(
        game_version="act3autochess@V3_1",
        difficulty=DifficultyMode.ULTIMATE,
        match_format=MatchFormat.ALLIANCE,
        teammate_strategies=("mixed",),
    )
    trace = record_episode_trace(
        HeuristicStrongholdPolicy(),
        "heuristic_mixed",
        seed=7,
        mode=mode,
        max_steps=4,
        record_battle_frames=False,
    )
    assigned = list(trace["summary"]["teammate_strategies"].values())
    assert len(assigned) == 3
    assert len(set(assigned)) == 3


def test_serve_sp_ai_protocol_handshake_and_direct_intent() -> None:
    """sp-ai/1 adapter handles hello handshake, plan mode, and direct mode legal intents."""
    pol = HeuristicStrongholdPolicy()
    rng = np.random.default_rng(1)

    hello_reply = decide_sp_ai(
        {"v": "sp-ai/1", "id": "h-1", "type": "hello", "knowledge": {"version": "sha256-abc"}},
        pol,
        rng,
    )
    assert hello_reply == {
        "v": "sp-ai/1",
        "id": "h-1",
        "type": "hello",
        "knowledgeVersion": "sha256-abc",
    }

    band_reply = decide_sp_ai(
        {
            "v": "sp-ai/1",
            "id": "b-1",
            "context": {"mode": "direct", "kind": "band"},
            "public": {"round": 1, "players": [{"playerId": "p_1", "alive": True, "lp": 28}]},
            "private": {
                "playerId": "p_1",
                "funds": 0,
                "lp": 28,
                "shop": {},
                "hand": [],
                "board": [],
            },
            "digest": {
                "actions": [
                    {"id": "a1", "intent": {"t": "g.band", "bandId": "band_bldsk"}},
                    {"id": "a2", "intent": {"t": "g.band", "bandId": "band_amiya"}},
                ]
            },
        },
        pol,
        rng,
    )
    assert band_reply["v"] == "sp-ai/1"
    assert band_reply["id"] == "b-1"
    assert len(band_reply["intents"]) == 1
    assert band_reply["intents"][0]["t"] == "g.band"
    assert band_reply["done"] is False

    plan_reply = decide_sp_ai(
        {
            "v": "sp-ai/1",
            "id": "p-1",
            "context": {"mode": "plan", "kind": "band"},
            "public": {},
            "private": {},
            "digest": {
                "actions": [{"id": "a1", "intent": {"t": "g.band", "bandId": "band_bldsk"}}]
            },
        },
        pol,
        rng,
    )
    assert plan_reply["plan"]["choice"] == "a1"
