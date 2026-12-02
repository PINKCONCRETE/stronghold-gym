"""Tests for v2 full-info obs, full-vs-blind ablation, solo_rapid curriculum, and 4B presets."""

from __future__ import annotations

import numpy as np
import torch

from ash_core.actions import (
    ACTION_END_PREP_READY,
    ACTION_FREEZE,
    ACTION_LAYOUT_BASE,
    ACTION_PICK_OPTION_BASE,
    NUM_RICH_ACTIONS,
)
from ash_core.config import (
    DEFAULT_CURRICULUM_STAGES,
    DEFAULT_MULTI_ENV_PHASE1,
    DEFAULT_MULTI_ENV_PHASE2,
    ModeConfig,
    TeammateVisibility,
    allocate_multi_env_modes,
)
from ash_rl.baselines import HeuristicStrongholdPolicy
from ash_rl.models import StrongholdEntityPolicy, obs_numpy_to_torch
from ash_sim.rich_env import AsyncNodeVecEnv, StrongholdRichEnv


def test_full_vs_blind_teammate_visibility_ablation_is_leak_free() -> None:
    """Blind mode zeroes every teammate token and derived teammate column with identical shapes."""
    full_env = StrongholdRichEnv(
        mode=ModeConfig(teammate_visibility=TeammateVisibility.FULL),
    )
    blind_env = StrongholdRichEnv(
        mode=ModeConfig(teammate_visibility=TeammateVisibility.BLIND),
    )
    try:
        obs_full, info_full = full_env.reset(seed=7)
        obs_blind, info_blind = blind_env.reset(seed=7)

        assert info_full["teammate_visibility"] == "full"
        assert info_blind["teammate_visibility"] == "blind"
        assert set(obs_full.keys()) == set(obs_blind.keys())
        for key in obs_full:
            assert obs_full[key].shape == obs_blind[key].shape

        # Opening band draft must expose > 6 Regulation bands (zero truncation!)
        band_options = int(obs_full["action_mask"][ACTION_PICK_OPTION_BASE:NUM_RICH_ACTIONS].sum())
        assert band_options > 20

        # Step into prep so teammates have picked bands & active states
        pol = HeuristicStrongholdPolicy()
        rng = np.random.default_rng(1)
        for _ in range(3):
            obs_full, _, done_f, _, _ = full_env.step(pol.select_action(obs_full, rng))
            obs_blind, _, done_b, _, _ = blind_env.step(pol.select_action(obs_blind, rng))
            if done_f or done_b:
                break

        # Full sees 3 Alliance teammates; Blind strictly masks and zeroes all teammate channels
        assert int(obs_full["teammate_mask"].sum()) == 3
        assert np.abs(obs_full["teammate_tokens"]).sum() > 0.0

        assert int(obs_blind["teammate_mask"].sum()) == 0
        assert float(np.abs(obs_blind["teammate_tokens"]).sum()) == 0.0
        assert int(np.abs(obs_blind["teammate_ids"]).sum()) == 0
        assert float(np.abs(obs_blind["bond_tokens"][:, 11:13]).sum()) == 0.0
        assert float(np.abs(obs_blind["shop_tokens"][:, 26]).sum()) == 0.0
        assert float(np.abs(obs_blind["choice_tokens"][:, 16:18]).sum()) == 0.0
    finally:
        full_env.close()
        blind_env.close()


def test_stage0_solo_rapid_curriculum_rollout() -> None:
    """Curriculum Stage 0 (mode_single_funny, 9-round rapid solo) runs cleanly in V3_1."""
    stage0 = DEFAULT_CURRICULUM_STAGES[0]
    mode = ModeConfig(
        match_format=stage0.match_format,
        difficulty=stage0.difficulty,
        mode_id=stage0.mode_id,
        num_seats=stage0.num_seats,
    )
    env = StrongholdRichEnv(mode=mode)
    pol = HeuristicStrongholdPolicy()
    rng = np.random.default_rng(7)
    try:
        obs, info = env.reset(seed=7)
        assert info["mode_id"] == "mode_single_funny"
        assert int(obs["teammate_mask"].sum()) == 0
        for _ in range(12):
            obs, _, done, _, _ = env.step(pol.select_action(obs, rng))
            if done:
                break
    finally:
        env.close()


def test_pointer_moe_and_dual_critic_gradients() -> None:
    """Sparse MoE Pointer Transformer produces valid masked logits, dual values, and gradients."""
    env = StrongholdRichEnv(mode=ModeConfig())
    try:
        obs, _ = env.reset(seed=7)
    finally:
        env.close()

    model = StrongholdEntityPolicy(
        d_model=64,
        nhead=4,
        num_layers=2,
        dim_feedforward=128,
        id_embed_dim=16,
        num_experts=4,
        top_k=2,
        moe_ffn_dim=128,
    )
    assert model.active_param_count() < model.param_count()

    batched = {k: np.expand_dims(v, axis=0) for k, v in obs.items()}
    t_obs = obs_numpy_to_torch(batched, torch.device("cpu"))
    act, logp, ent, v_coop, v_comp, aux = model.get_action_and_detailed_values(t_obs)
    assert act.shape == (1,)
    assert int(obs["action_mask"][int(act.item())]) == 1
    assert aux.item() > 0.0

    loss = -logp.mean() + 0.5 * (v_coop.pow(2).mean() + v_comp.pow(2).mean()) + 0.01 * aux
    loss.backward()  # type: ignore[no-untyped-call]
    grad_norms = [p.grad.abs().sum().item() for p in model.parameters() if p.grad is not None]
    assert len(grad_norms) > 0 and sum(grad_norms) > 0.0
    _ = ent


def test_4b_presets_param_counts_on_meta_device() -> None:
    """Verify moe_4b (~4.1B total / ~630M active) and dense_4b (~4.1B) without RAM allocation."""
    with torch.device("meta"):
        moe_4b = StrongholdEntityPolicy(preset="moe_4b")
        dense_4b = StrongholdEntityPolicy(preset="dense_4b")
        tiny_1m = StrongholdEntityPolicy(preset="tiny_1m")

    moe_total = moe_4b.param_count()
    moe_active = moe_4b.active_param_count()
    dense_total = dense_4b.param_count()

    assert 3_800_000_000 <= moe_total <= 4_400_000_000
    assert 500_000_000 <= moe_active <= 800_000_000
    assert 3_800_000_000 <= dense_total <= 4_400_000_000
    assert tiny_1m.param_count() < 2_000_000


def test_v3_1_data_singleton_and_async_multi_env_rollout() -> None:
    """Node bridge boots V3_1 data singleton before imports; AsyncNodeVecEnv runs multi-env."""
    env_modes = allocate_multi_env_modes(
        ModeConfig(teammate_strategies=("mixed",)),
        num_envs=5,
        slices=DEFAULT_MULTI_ENV_PHASE1,
    )
    labels = {lbl for lbl, _ in env_modes}
    assert labels == {
        "solo_rapid",
        "solo:hazard",
        "solo:extreme",
        "solo:ultimate",
        "alliance:ultimate",
    }
    phase2_modes = allocate_multi_env_modes(
        ModeConfig(), num_envs=10, slices=DEFAULT_MULTI_ENV_PHASE2
    )
    assert sum(1 for lbl, _ in phase2_modes if lbl == "alliance:ultimate") == 5
    assert sum(1 for lbl, _ in phase2_modes if lbl == "solo:ultimate") == 2

    vec = AsyncNodeVecEnv(num_envs=2, env_modes=env_modes[:2], base_seed=31, fast_obs=True)
    try:
        obs_list, infos = vec.reset_all()
        assert len(obs_list) == 2
        assert all(i.get("data_singleton_version") == "act3autochess@V3_1_1" for i in infos)
        acts = [int(np.flatnonzero(o["action_mask"] > 0)[0]) for o in obs_list]
        vec.submit_actions([0, 1], acts)
        ready_ids, next_obs, rewards, dones, _ = vec.recv_ready(wait_all=True)
        assert ready_ids == [0, 1]
        assert len(next_obs) == 2
        assert rewards.shape == (2,)
        assert dones.shape == (2,)
    finally:
        vec.close()


def test_meta_loadout_and_diy_custom_check_rl_selection() -> None:
    """meta_v3_1 loadout & 12-op DIY roster expose RL-selectable CUSTOM_CHECK picks."""
    mode = ModeConfig(
        game_version="act3autochess@V3_1",
        loadout_preset="meta_v3_1",
        diy_preset="meta_v3_1",
    )
    assert len(mode.resolved_loadout()) >= 10
    diy = mode.resolved_diy()
    assert len(diy) == 12
    assert any(p["charId"] == "char_1035_wisdel" for p in diy.values())
    assert any(p["charId"] == "char_1050_chen3" for p in diy.values())

    env = StrongholdRichEnv(mode=mode)
    try:
        obs, info = env.reset(seed=7)
        assert info["loadout_count"] == len(mode.resolved_loadout())
        assert info["diy_roster_count"] == 12
        assert info["decision_kind"] == "band"

        # Pick first legal strategy -> must enter CUSTOM_CHECK ('diy') for RL selection
        band_act = int(np.flatnonzero(obs["action_mask"] > 0)[0])
        obs, _, done, _, info = env.step(band_act)
        assert not done
        assert info["decision_kind"] == "diy"

        # Pick legal DIY outer-aid slots sequentially via choice_tokens until prep begins
        diy_steps = 0
        while info.get("decision_kind") == "diy" and diy_steps < 6:
            choice_acts = np.flatnonzero(obs["action_mask"][ACTION_PICK_OPTION_BASE:] > 0)
            assert len(choice_acts) > 0
            obs, _, done, _, info = env.step(ACTION_PICK_OPTION_BASE + int(choice_acts[0]))
            diy_steps += 1
        assert not done
        assert diy_steps >= 1
        assert info["decision_kind"] in ("prep", "card")
        assert len(info["diy_bring"]) == diy_steps
    finally:
        env.close()


def test_freeze_and_layout_repeat_guards_and_auto_assist_on_ready() -> None:
    """Freeze & layout actions cannot be spammed per round, and Ready auto-deploys idle bench."""
    mode = ModeConfig(
        game_version="act3autochess@V3_1",
        teammate_visibility=TeammateVisibility.FULL,
        auto_assist_on_ready=True,
    )
    env = StrongholdRichEnv(mode=mode, include_viz=True)
    try:
        obs, info = env.reset(seed=101)
        # Pick opening band
        band_act = int(np.flatnonzero(obs["action_mask"] > 0)[0])
        obs, _, done, _, info = env.step(band_act)
        assert not done
        assert info["decision_kind"] == "prep"

        # Buy first legal unit onto bench (without deploying manually)
        buy_slots = [s for s in range(5) if obs["action_mask"][s] > 0]
        assert buy_slots
        obs, _, done, _, info = env.step(buy_slots[0])
        assert not done

        # Freeze once -> must be masked out on the unchanged shop
        assert obs["action_mask"][ACTION_FREEZE] == 1
        obs, _, done, _, info = env.step(ACTION_FREEZE)
        assert not done
        assert obs["action_mask"][ACTION_FREEZE] == 0

        # Layout variant 0 once -> moving bench->board must NOT unlock variant 0 again
        assert obs["action_mask"][ACTION_LAYOUT_BASE] == 1
        obs, _, done, _, info = env.step(ACTION_LAYOUT_BASE)
        assert not done
        assert obs["action_mask"][ACTION_LAYOUT_BASE] == 0

        # Buy a second unit onto bench, then Ready without layout -> auto-assist deploys it
        buy_slots2 = [s for s in range(5) if obs["action_mask"][s] > 0]
        if buy_slots2:
            obs, _, done, _, info = env.step(buy_slots2[0])
            assert not done
        obs, reward, done, _, info = env.step(ACTION_END_PREP_READY)
        assert not done
        # Alive convex R1->R2 survival bonus is positive and small (anti-Goliath early curve)
        assert 0.0 < reward < 0.02
        # Teammates in FULL visibility must report real non-zero deployed unit counts
        assert float(obs["teammate_tokens"][:, 5].sum()) > 0.0
        # Our own board must contain our bought units (auto-deployed on Ready)
        viz_board = (info.get("viz") or {}).get("board", [])
        assert len(viz_board) >= 1
    finally:
        env.close()


def test_medium_40m_preset_param_count() -> None:
    """Verify medium_40m sits cleanly between base_15m and large_120m."""
    with torch.device("meta"):
        m40 = StrongholdEntityPolicy(preset="medium_40m")
    params = m40.param_count()
    assert 20_000_000 <= params <= 45_000_000
