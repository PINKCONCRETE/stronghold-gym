"""Tests for non-negative rewards, layout cap, bot.js BC collection, BC trainer, and PPO warmup."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from ash_core.actions import ACTION_LAYOUT_BASE
from ash_core.config import (
    DifficultyMode,
    MatchFormat,
    ModeConfig,
    RewardConfig,
    TeammateVisibility,
)
from ash_rl.bc import BCTrainConfig, load_bc_shard, train_bc, unpack_obs_binary_batch
from ash_rl.bc_collect import BCCollectConfig, collect_bc_dataset
from ash_rl.ppo import PPOConfig, train_masked_ppo
from ash_sim.rich_env import OBS_BIN_BYTES, StrongholdRichEnv, unpack_obs_binary


def test_nonnegative_reward_default_and_layout_once_per_round() -> None:
    """Default RewardConfig must use elimination_penalty=0.0 and cap layout variants to 1/round."""
    rc = RewardConfig()
    assert rc.elimination_penalty == 0.0

    mode = ModeConfig(
        match_format=MatchFormat.SOLO_RAPID,
        difficulty=DifficultyMode.FAST,
        mode_id="mode_single_funny",
        num_seats=1,
    )
    env = StrongholdRichEnv(mode=mode, fast_obs=True, binary_obs=True)
    try:
        obs, _ = env.reset(seed=55)
        # Advance through band pick into prep and buy a unit so layout actions appear
        for _ in range(8):
            mask = obs["action_mask"]
            if any(mask[ACTION_LAYOUT_BASE + v] == 1 for v in range(4)):
                obs, _, done, _, _ = env.step(ACTION_LAYOUT_BASE)
                assert not done
                # All 4 layout variants must be masked for the remainder of the round
                assert all(obs["action_mask"][ACTION_LAYOUT_BASE + v] == 0 for v in range(4))
                break
            legal = np.flatnonzero(mask > 0)
            # Prefer buying or option picks over ready so we stay in Round 1 prep
            non_ready = [int(a) for a in legal if int(a) != 42]
            act = non_ready[0] if non_ready else 42
            obs, _, done, _, _ = env.step(act)
            if done:
                break
    finally:
        env.close()


def test_bc_collect_train_and_ppo_critic_warmup_end_to_end(tmp_path: Path) -> None:
    """End-to-end test: collect bot.js BC shard -> GPU/CPU BC+Critic pretrain -> PPO warmup+KL."""
    shard_dir = tmp_path / "bc_shard"
    col = collect_bc_dataset(
        BCCollectConfig(
            out_dir=shard_dir,
            target_samples=120,
            num_workers=2,
            visibility=TeammateVisibility.FULL,
            loadout_preset="meta_v3_1",
            teammates=("legacy",),
            bot_rehearsal=0,
            min_rounds_alliance=0,
            min_rounds_solo=0,
            multi_mode=False,
            seed_start=201,
        )
    )
    assert col.total_samples >= 120
    assert col.sim_errors == 0

    shard = load_bc_shard(shard_dir)
    assert shard.obs_bin.shape == (col.total_samples, OBS_BIN_BYTES)
    assert np.all(shard.ret_coop >= -1e-6), "Non-negative coop returns expected"

    # Verify vectorized batch unpack matches single-frame unpack bit-for-bit
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    batch_t = unpack_obs_binary_batch(np.asarray(shard.obs_bin[:4]), dev)
    for i in range(4):
        single = unpack_obs_binary(bytes(shard.obs_bin[i]))
        assert int(single["action_mask"][int(shard.actions[i])]) == 1
        for k in single:
            assert np.array_equal(batch_t[k][i].cpu().numpy(), single[k]), f"unpack mismatch {k}"

    # Train BC + Critic for 2 epochs
    bc_out = tmp_path / "bc_ckpts"
    bc_sum = train_bc(
        BCTrainConfig(
            data_dirs=(shard_dir,),
            out_dir=bc_out,
            model_preset="tiny_1m",
            epochs=2,
            batch_size=32,
            learning_rate=5e-4,
            device=str(dev.type),
            use_bf16=dev.type == "cuda",
        )
    )
    assert bc_sum.best_checkpoint is not None and bc_sum.best_checkpoint.exists()
    assert bc_sum.best_val_ce > 0.0

    # Resume into Overlapped PPO with Critic warmup + BC KL anchor
    ppo_dir = tmp_path / "ppo_ckpts"
    mode = ModeConfig(
        match_format=MatchFormat.SOLO_RAPID,
        difficulty=DifficultyMode.FAST,
        mode_id="mode_single_funny",
        num_seats=1,
    )
    ppo_sum = train_masked_ppo(
        PPOConfig(
            total_timesteps=96,
            num_envs=2,
            num_steps=16,
            update_epochs=2,
            minibatch_size=16,
            model_preset="tiny_1m",
            resume_from=bc_sum.best_checkpoint,
            critic_warmup_updates=1,
            kl_anchor_coef=0.03,
            use_async_env=True,
            overlap_rollout=True,
            use_bf16=dev.type == "cuda",
            device=str(dev.type),
            checkpoint_dir=ppo_dir,
        ),
        mode,
    )
    assert ppo_sum.updates == 3
    assert ppo_sum.checkpoint_path is not None and ppo_sum.checkpoint_path.exists()
