"""Tests for binary tensor IPC, pinned staging, batched GPU GAE, and overlapped actor-learner."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from ash_core.config import DifficultyMode, MatchFormat, ModeConfig
from ash_rl.gpu_pipeline import PinnedObsStaging, compute_batched_gae_gpu
from ash_rl.models import load_policy_from_checkpoint
from ash_rl.ppo import PPOConfig, _compute_gae_1d_np, train_masked_ppo
from ash_sim.rich_env import OBS_BIN_BYTES, StrongholdRichEnv, build_rich_obs_space


def test_binary_ipc_bit_for_bit_parity() -> None:
    """Binary framed observation IPC must match JSON observation tensors bit-for-bit."""
    assert OBS_BIN_BYTES == 13_160
    mode = ModeConfig(
        match_format=MatchFormat.ALLIANCE,
        difficulty=DifficultyMode.ULTIMATE,
        num_seats=4,
        loadout_preset="meta_v3_1",
    )
    env_json = StrongholdRichEnv(mode=mode, fast_obs=True, binary_obs=False)
    env_bin = StrongholdRichEnv(mode=mode, fast_obs=True, binary_obs=True)
    try:
        obs_j, _ = env_json.reset(seed=91)
        obs_b, _ = env_bin.reset(seed=91)
        assert set(obs_j.keys()) == set(obs_b.keys())
        for key in obs_j:
            assert obs_j[key].dtype == obs_b[key].dtype
            assert obs_j[key].shape == obs_b[key].shape
            assert np.array_equal(obs_j[key], obs_b[key]), f"reset mismatch on {key}"

        rng = np.random.default_rng(2026)
        for step_idx in range(25):
            legal = np.flatnonzero(obs_j["action_mask"] > 0)
            act = int(rng.choice(legal))
            obs_j, r_j, d_j, _, _ = env_json.step(act)
            obs_b, r_b, d_b, _, _ = env_bin.step(act)
            assert r_j == pytest.approx(r_b, abs=1e-7)
            assert d_j == d_b
            for key in obs_j:
                assert np.array_equal(obs_j[key], obs_b[key]), f"step {step_idx} mismatch on {key}"
            if d_j:
                break
    finally:
        env_json.close()
        env_bin.close()


def test_compute_batched_gae_gpu_matches_numpy_reference() -> None:
    """Vectorized batched GAE must match scalar NumPy GAE on heterogeneous async trajectories."""
    rng = np.random.default_rng(7)
    lengths = [0, 1, 7, 19, 12]
    traj_rcoop: list[list[float]] = []
    traj_rcomp: list[list[float]] = []
    traj_vc: list[list[float]] = []
    traj_vk: list[list[float]] = []
    traj_done: list[list[float]] = []
    for ln in lengths:
        traj_rcoop.append(rng.normal(0.1, 0.5, size=ln).astype(np.float32).tolist())
        traj_rcomp.append(rng.normal(0.0, 0.3, size=ln).astype(np.float32).tolist())
        traj_vc.append(rng.normal(0.5, 0.8, size=ln).astype(np.float32).tolist())
        traj_vk.append(rng.normal(-0.2, 0.4, size=ln).astype(np.float32).tolist())
        traj_done.append((rng.random(size=ln) < 0.2).astype(np.float32).tolist())

    boot_vc = rng.normal(0.2, 0.5, size=len(lengths)).astype(np.float32)
    boot_vk = rng.normal(0.1, 0.5, size=len(lengths)).astype(np.float32)
    cur_done = [0.0, 1.0, 0.0, 1.0, 0.0]
    gamma = 0.995
    gae_lambda = 0.95

    ref_adv: list[np.ndarray] = []
    ref_rc: list[np.ndarray] = []
    ref_rk: list[np.ndarray] = []
    ref_vc: list[float] = []
    ref_vk: list[float] = []
    for e, ln in enumerate(lengths):
        if ln == 0:
            continue
        ac, rc = _compute_gae_1d_np(
            traj_rcoop[e],
            traj_vc[e],
            traj_done[e],
            float(boot_vc[e]),
            cur_done[e],
            gamma,
            gae_lambda,
        )
        ak, rk = _compute_gae_1d_np(
            traj_rcomp[e],
            traj_vk[e],
            traj_done[e],
            float(boot_vk[e]),
            cur_done[e],
            gamma,
            gae_lambda,
        )
        ref_adv.append(ac + ak)
        ref_rc.append(rc)
        ref_rk.append(rk)
        ref_vc.extend(traj_vc[e])
        ref_vk.extend(traj_vk[e])

    devices = [torch.device("cpu")]
    if torch.cuda.is_available():
        devices.append(torch.device("cuda"))

    for dev in devices:
        adv, ret_c, ret_k, vc_t, vk_t = compute_batched_gae_gpu(
            traj_rcoop,
            traj_rcomp,
            traj_vc,
            traj_vk,
            traj_done,
            boot_vc,
            boot_vk,
            cur_done,
            gamma=gamma,
            gae_lambda=gae_lambda,
            device=dev,
        )
        assert adv.device.type == dev.type
        np.testing.assert_allclose(
            adv.cpu().numpy(), np.concatenate(ref_adv), rtol=1e-5, atol=1e-5
        )
        np.testing.assert_allclose(
            ret_c.cpu().numpy(), np.concatenate(ref_rc), rtol=1e-5, atol=1e-5
        )
        np.testing.assert_allclose(
            ret_k.cpu().numpy(), np.concatenate(ref_rk), rtol=1e-5, atol=1e-5
        )
        np.testing.assert_allclose(
            vc_t.cpu().numpy(), np.asarray(ref_vc, dtype=np.float32), atol=1e-6
        )
        np.testing.assert_allclose(
            vk_t.cpu().numpy(), np.asarray(ref_vk, dtype=np.float32), atol=1e-6
        )


def test_pinned_obs_staging_dynamic_grow() -> None:
    """PinnedObsStaging should grow seamlessly and preserve exact values across H2D transfers."""
    sp = build_rich_obs_space()
    samples = [{k: sp[k].sample() for k in sp.spaces} for _ in range(6)]
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    staging = PinnedObsStaging(capacity=2, sample_obs=samples[0], pin_memory=dev.type == "cuda")
    batch = staging.stage_to_device(samples, dev)
    assert staging.capacity >= 6
    for k in samples[0]:
        expected = np.stack([s[k] for s in samples], axis=0)
        got = batch[k].cpu().numpy()
        assert np.array_equal(got, expected), f"staging mismatch for {k}"


def test_overlapped_ppo_training_end_to_end(tmp_path: Path) -> None:
    """Overlapped background actor-learner should complete multi-update PPO cleanly."""
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    mode = ModeConfig(
        match_format=MatchFormat.SOLO_RAPID,
        difficulty=DifficultyMode.FAST,
        mode_id="mode_single_funny",
        num_seats=1,
    )
    ckpt_dir = tmp_path / "overlap_ckpts"
    summary = train_masked_ppo(
        ppo_cfg=PPOConfig(
            total_timesteps=96,
            num_envs=2,
            num_steps=16,
            update_epochs=2,
            minibatch_size=16,
            model_preset="tiny_1m",
            use_async_env=True,
            overlap_rollout=True,
            use_bf16=dev == "cuda",
            device=dev,
            checkpoint_dir=ckpt_dir,
        ),
        mode_cfg=mode,
    )
    assert summary.updates == 3
    assert summary.total_steps >= 96
    assert summary.checkpoint_path is not None and summary.checkpoint_path.exists()
    loaded = load_policy_from_checkpoint(summary.checkpoint_path, torch.device(dev))
    assert loaded.param_count() == summary.param_count
