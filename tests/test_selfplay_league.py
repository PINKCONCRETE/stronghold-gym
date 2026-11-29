"""Tests for Phase 2 4-seat Async League Self-Play, snapshot pool, anchor KL, and disk pruning."""

from __future__ import annotations

import os
from pathlib import Path

import torch

from ash_core.config import DifficultyMode, MatchFormat, ModeConfig, TeammateVisibility
from ash_rl.models import StrongholdEntityPolicy, load_checkpoint_payload, portable_cfg_dict
from ash_rl.selfplay import (
    LeagueSnapshotPool,
    SelfPlayConfig,
    prune_snapshots_on_disk,
    train_league_selfplay,
)
from ash_sim.marl_env import StrongholdAllianceAECEnv


def test_prune_snapshots_on_disk_keeps_anchor_and_latest(tmp_path: Path) -> None:
    """Pruning preserves earliest anchor snapshot plus newest (max_keep - 1) milestones."""
    snap_dir = tmp_path / "snapshots"
    snap_dir.mkdir()
    created: list[Path] = []
    for i in range(1, 11):
        p = snap_dir / f"step_{i * 1000:06d}.pt"
        p.write_bytes(b"ckpt")
        os.utime(p, (1000 + i, 1000 + i))
        created.append(p)

    prune_snapshots_on_disk(snap_dir, max_keep=4)
    remaining = sorted(p.name for p in snap_dir.glob("*.pt"))
    assert len(remaining) == 4
    assert remaining[0] == created[0].name
    assert remaining[1:] == [p.name for p in created[-3:]]


def test_league_selfplay_4seat_with_snapshot_pool_and_anchor_kl(tmp_path: Path) -> None:
    """End-to-end 4-seat League Self-Play loads Phase 1 ckpt + snapshots and updates cleanly."""
    seed_dir = tmp_path / "phase1_snaps"
    seed_dir.mkdir()
    tiny = StrongholdEntityPolicy(preset="tiny_1m")
    payload = {
        "model_state_dict": tiny.state_dict(),
        "arch_cfg": tiny.arch_config(),
        "global_step": 1000,
    }
    resume_ckpt = tmp_path / "phase1_best.pt"
    torch.save(payload, resume_ckpt)
    for i in range(3):
        torch.save(payload, seed_dir / f"step_{(i + 1) * 1000}.pt")

    pool = LeagueSnapshotPool([seed_dir], torch.device("cpu"), max_pool=2, use_bf16=False)
    assert pool.refresh() == 2

    out_dir = tmp_path / "phase2_ckpts"
    summary = train_league_selfplay(
        sp_cfg=SelfPlayConfig(
            total_timesteps=128,
            num_envs=2,
            num_steps=32,
            minibatch_size=32,
            update_epochs=2,
            learning_rate=1e-4,
            kl_anchor_coef=0.02,
            selfplay_prob=0.50,
            league_prob=0.35,
            bot_prob=0.15,
            enable_multi_env=False,
            model_preset="tiny_1m",
            use_bf16=False,
            save_every_updates=1,
            max_snapshots_on_disk=2,
            max_league_pool=2,
            seed=77,
            checkpoint_dir=out_dir,
            snapshot_dir=seed_dir,
            resume_from=resume_ckpt,
            device="cpu",
        ),
        mode_cfg=ModeConfig(
            game_version="act3autochess@V3_1",
            difficulty=DifficultyMode.ULTIMATE,
            match_format=MatchFormat.ALLIANCE,
            num_seats=4,
            teammate_strategies=("mixed",),
            teammate_visibility=TeammateVisibility.FULL,
        ),
    )
    assert summary.total_steps == 128
    assert summary.updates == 2
    assert summary.league_pool_size == 2
    assert summary.checkpoint_path is not None and summary.checkpoint_path.exists()
    assert len(list((out_dir / "snapshots").glob("*.pt"))) <= 2
    saved = load_checkpoint_payload(summary.checkpoint_path, torch.device("cpu"))
    assert isinstance(saved["selfplay_cfg"]["checkpoint_dir"], str)


def test_portable_cfg_dict_and_resume_seed_pool(tmp_path: Path) -> None:
    """Config serialization converts Paths to str and LeagueSnapshotPool seeds from resume_from."""
    cfg = SelfPlayConfig(checkpoint_dir=tmp_path / "ckpts", resume_from=tmp_path / "anchor.pt")
    d = portable_cfg_dict(cfg)
    assert isinstance(d["checkpoint_dir"], str)
    assert isinstance(d["resume_from"], str)

    tiny = StrongholdEntityPolicy(preset="tiny_1m")
    anchor = tmp_path / "anchor.pt"
    torch.save({"model_state_dict": tiny.state_dict(), "arch_cfg": tiny.arch_config()}, anchor)
    pool = LeagueSnapshotPool(
        [tmp_path / "empty_snaps"],
        torch.device("cpu"),
        seed_files=[anchor],
        max_pool=4,
        use_bf16=False,
    )
    assert pool.refresh() == 1


def test_four_seat_aec_flushes_match_summary_on_all_dead() -> None:
    """4-seat Alliance match flushes Match onEnd(summary) so victory is bool, not None."""
    mode = ModeConfig(
        game_version="act3autochess@V3_1",
        difficulty=DifficultyMode.ULTIMATE,
        match_format=MatchFormat.ALLIANCE,
        num_seats=4,
        loadout_preset="meta_v3_1",
        diy_preset="none",
    )
    env = StrongholdAllianceAECEnv(mode=mode, controlled_seats=(0, 1, 2, 3), fast_obs=True)
    try:
        env.reset(seed=7)
        last_info: dict[str, object] = {}
        while env.agents:
            obs, _, term, trunc, info = env.last()
            last_info = info
            if term or trunc:
                env.step(None)
                continue
            mask = obs["action_mask"]
            # Always ready if legal (action 42), else pick first legal option so match ends fast.
            act = 42 if int(mask[42]) == 1 else int(mask.nonzero()[0][0])
            env.step(act)
        assert isinstance(last_info.get("victory"), bool)
        assert isinstance(last_info.get("seat_boss_shares"), dict)
    finally:
        env.close()
