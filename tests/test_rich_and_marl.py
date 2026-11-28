"""End-to-end tests for 44-action entity env, 4-seat MARL AEC env, ParallelNodeVecEnv, and PPO."""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pytest

from ash_core.actions import (
    BOND_FEAT_DIM,
    CHOICE_FEAT_DIM,
    GLOBAL_DIM,
    NUM_BOND_SLOTS,
    NUM_CHOICE_SLOTS,
    NUM_GLOBAL_IDS,
    NUM_RICH_ACTIONS,
    NUM_SHOP_SLOTS,
    NUM_TEAMMATE_SLOTS,
    NUM_UNIT_SLOTS,
    SHOP_FEAT_DIM,
    TEAMMATE_FEAT_DIM,
    UNIT_FEAT_DIM,
)
from ash_core.config import DifficultyMode, MatchFormat, ModeConfig, TickRateConfig
from ash_rl.baselines import HeuristicStrongholdPolicy
from ash_sim.marl_env import StrongholdAllianceAECEnv
from ash_sim.rich_env import ParallelNodeVecEnv, StrongholdRichEnv

SP_ROOT = Path(__file__).resolve().parents[1] / "third_party" / "stronghold-protocol"
HAS_REAL_ENGINE = (
    shutil.which("node") is not None and (SP_ROOT / "server" / "match" / "Match.js").exists()
)


@pytest.mark.skipif(not HAS_REAL_ENGINE, reason="Node.js or Stronghold-Protocol unavailable")
def test_rich_env_entity_tensors_and_heuristic_rollout() -> None:
    mode = ModeConfig(
        game_version="act3autochess@V3_1",
        difficulty=DifficultyMode.ULTIMATE,
        match_format=MatchFormat.ALLIANCE,
        num_seats=4,
        tick_rate=TickRateConfig(normal_fps=30, boss_fps=20),
    )
    env = StrongholdRichEnv(mode=mode)
    policy = HeuristicStrongholdPolicy()
    rng = np.random.default_rng(1)
    try:
        obs, info = env.reset(seed=7)
        assert obs["global_vec"].shape == (GLOBAL_DIM,)
        assert obs["shop_tokens"].shape == (NUM_SHOP_SLOTS, SHOP_FEAT_DIM)
        assert obs["unit_tokens"].shape == (NUM_UNIT_SLOTS, UNIT_FEAT_DIM)
        assert obs["choice_tokens"].shape == (NUM_CHOICE_SLOTS, CHOICE_FEAT_DIM)
        assert obs["teammate_tokens"].shape == (NUM_TEAMMATE_SLOTS, TEAMMATE_FEAT_DIM)
        assert obs["action_mask"].shape == (NUM_RICH_ACTIONS,)
        assert info["boss_fps"] == 20
        assert info["normal_fps"] == 30

        max_round = 1
        for _ in range(160):
            act = policy.select_action(obs, rng)
            obs, _, terminated, _, info = env.step(act)
            max_round = max(max_round, round(float(obs["global_vec"][0]) * 15.0))
            if terminated or max_round >= 3:
                break

        assert max_round >= 2
        assert info.get("match_errors", 0) == 0
        assert info.get("sim_errors", 0) == 0
        ticks = info.get("battle_ticks_recorded", [])
        assert any(t["fps"] == 30 for t in ticks)
    finally:
        env.close()


@pytest.mark.skipif(not HAS_REAL_ENGINE, reason="Node.js or Stronghold-Protocol unavailable")
def test_four_seat_alliance_marl_aec_env() -> None:
    mode = ModeConfig(
        game_version="act3autochess@V3_1",
        difficulty=DifficultyMode.ULTIMATE,
        match_format=MatchFormat.ALLIANCE,
        num_seats=4,
    )
    env = StrongholdAllianceAECEnv(mode=mode, controlled_seats=(0, 1, 2, 3))
    policies = {f"seat_{i}": HeuristicStrongholdPolicy() for i in range(4)}
    rng = np.random.default_rng(2)
    seen_seats: set[str] = set()
    try:
        env.reset(seed=11)
        for _ in range(40):
            agent = env.agent_selection
            seen_seats.add(agent)
            obs, _, terminated, _, _ = env.last()
            if terminated:
                break
            act = policies[agent].select_action(obs, rng)
            env.step(act)
        # All 4 human-controlled RL seats must get decision turns in Alliance mode
        assert len(seen_seats) == 4
    finally:
        env.close()


@pytest.mark.skipif(not HAS_REAL_ENGINE, reason="Node.js or Stronghold-Protocol unavailable")
def test_parallel_node_vec_env() -> None:
    vec = ParallelNodeVecEnv(num_envs=2, mode=ModeConfig(), base_seed=21)
    rng = np.random.default_rng(3)
    try:
        obs, _ = vec.reset()
        assert obs["global_vec"].shape == (2, GLOBAL_DIM)
        assert obs["action_mask"].shape == (2, NUM_RICH_ACTIONS)
        for _ in range(8):
            acts = [int(rng.choice(np.flatnonzero(obs["action_mask"][i] > 0))) for i in range(2)]
            obs, rewards, _, _, _ = vec.step(acts)
            assert rewards.shape == (2,)
    finally:
        vec.close()


def test_entity_transformer_policy_forward_and_masking() -> None:
    torch = pytest.importorskip("torch")
    from ash_rl.models import StrongholdEntityPolicy, obs_numpy_to_torch

    policy = StrongholdEntityPolicy(d_model=64, nhead=4, num_layers=1)
    assert policy.param_count() > 10_000

    bsz = 4
    mask = np.zeros((bsz, NUM_RICH_ACTIONS), dtype=np.int8)
    mask[:, 0] = 1
    mask[:, 42] = 1
    fake_obs = {
        "global_vec": np.zeros((bsz, GLOBAL_DIM), dtype=np.float32),
        "global_ids": np.zeros((bsz, NUM_GLOBAL_IDS), dtype=np.int64),
        "bond_tokens": np.zeros((bsz, NUM_BOND_SLOTS, BOND_FEAT_DIM), dtype=np.float32),
        "bond_ids": np.zeros((bsz, NUM_BOND_SLOTS), dtype=np.int64),
        "bond_mask": np.ones((bsz, NUM_BOND_SLOTS), dtype=np.int8),
        "shop_tokens": np.zeros((bsz, NUM_SHOP_SLOTS, SHOP_FEAT_DIM), dtype=np.float32),
        "shop_ids": np.zeros((bsz, NUM_SHOP_SLOTS), dtype=np.int64),
        "shop_mask": np.ones((bsz, NUM_SHOP_SLOTS), dtype=np.int8),
        "unit_tokens": np.zeros((bsz, NUM_UNIT_SLOTS, UNIT_FEAT_DIM), dtype=np.float32),
        "unit_ids": np.zeros((bsz, NUM_UNIT_SLOTS), dtype=np.int64),
        "unit_mask": np.zeros((bsz, NUM_UNIT_SLOTS), dtype=np.int8),
        "choice_tokens": np.zeros((bsz, NUM_CHOICE_SLOTS, CHOICE_FEAT_DIM), dtype=np.float32),
        "choice_ids": np.zeros((bsz, NUM_CHOICE_SLOTS), dtype=np.int64),
        "choice_mask": np.zeros((bsz, NUM_CHOICE_SLOTS), dtype=np.int8),
        "teammate_tokens": np.zeros((bsz, NUM_TEAMMATE_SLOTS, TEAMMATE_FEAT_DIM), dtype=np.float32),
        "teammate_ids": np.zeros((bsz, NUM_TEAMMATE_SLOTS), dtype=np.int64),
        "teammate_mask": np.ones((bsz, NUM_TEAMMATE_SLOTS), dtype=np.int8),
        "action_mask": mask,
    }
    t_obs = obs_numpy_to_torch(fake_obs, torch.device("cpu"))
    action, logprob, entropy, value = policy.get_action_and_value(t_obs)
    assert action.shape == (bsz,)
    assert logprob.shape == (bsz,)
    assert entropy.shape == (bsz,)
    assert value.shape == (bsz,)
    assert all(int(a) in (0, 42) for a in action.tolist())
