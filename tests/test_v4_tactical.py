"""End-to-end integration tests for v4 Zero-Crutch Tactical RL + Dyna Battle Surrogate."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from ash_core.config import DifficultyMode, MatchFormat, ModeConfig, TeammateVisibility
from ash_core.tactical_schema import (
    TACTICAL_BIN_BYTES,
    TACTICAL_BUY_BASE,
    TACTICAL_NUM_BENCH,
    TACTICAL_NUM_BOARD,
    TACTICAL_NUM_CHOICES,
    TACTICAL_NUM_DIRS,
    TACTICAL_NUM_EQUIP,
    TACTICAL_NUM_PLACE_UNITS,
    TACTICAL_NUM_PRIMARY,
    TACTICAL_NUM_SHOP,
    TACTICAL_NUM_TILES,
    TACTICAL_PICK_OPTION_BASE,
    TACTICAL_PLACE_BASE,
    TACTICAL_READY,
    TACTICAL_RETREAT_BASE,
    describe_tactical_action,
    unpack_tactical_binary_batch,
)
from ash_rl.surrogate import BattleSurrogateNet, SurrogateInferenceServer
from ash_rl.tactical_bc import (
    TacticalBCCollectConfig,
    TacticalBCTrainConfig,
    collect_tactical_bc_dataset,
    train_tactical_bc,
)
from ash_rl.tactical_model import StrongholdTacticalPolicy, load_tactical_policy
from ash_rl.tactical_ppo import (
    TacticalPPOConfig,
    evaluate_tactical_policy_real,
    train_tactical_dyna_ppo,
)
from ash_sim.tactical_env import (
    OnlineAuditBuffer,
    StrongholdTacticalEnv,
)


def _make_dummy_surrogate_ckpt(path: Path) -> Path:
    net = BattleSurrogateNet(d_model=32, nhead=2, num_layers=1, dim_feedforward=64, id_emb_dim=8)
    torch.save(
        {
            "model_state_dict": net.state_dict(),
            "arch_cfg": net.arch_config(),
            "preset": "test_tiny",
        },
        path,
    )
    return path


def test_tactical_schema_and_zero_crutch_atomic_actions() -> None:
    mode = ModeConfig(
        difficulty=DifficultyMode.ULTIMATE,
        match_format=MatchFormat.ALLIANCE,
        num_seats=4,
        teammate_strategies=("mixed",),
        teammate_visibility=TeammateVisibility.FULL,
    )
    env = StrongholdTacticalEnv(
        mode=mode,
        controlled_seats=(0,),
        surrogate_server=None,
        surrogate_prob=0.0,
        bot_rehearsal=0,
        band_explore_prob=0.0,
    )
    try:
        obs_u8, seat, _ = env.reset(seed=777)
        assert seat == 0
        assert obs_u8.dtype == np.uint8
        assert obs_u8.shape == (TACTICAL_BIN_BYTES,)

        # Verify B=1 and B=2 unpack cleanly without stride alignment errors
        b1 = unpack_tactical_binary_batch(obs_u8[None], torch.device("cpu"))
        assert b1["tile_tokens"].shape == (1, TACTICAL_NUM_TILES, 28)
        assert b1["primary_mask"].shape == (1, TACTICAL_NUM_PRIMARY)
        assert b1["place_tile_mask"].shape == (1, TACTICAL_NUM_PLACE_UNITS, TACTICAL_NUM_TILES)
        assert b1["equip_target_mask"].shape == (1, TACTICAL_NUM_EQUIP, TACTICAL_NUM_PLACE_UNITS)

        b2 = unpack_tactical_binary_batch(np.stack([obs_u8, obs_u8], axis=0), torch.device("cpu"))
        assert b2["primary_mask"].shape == (2, TACTICAL_NUM_PRIMARY)

        # Play opening: draft band, buy a unit, place it explicitly on a legal tile + direction,
        # then retreat or advance into Round 1 battle.
        placed_unit = False
        advanced_round = False
        done = False
        for _ in range(40):
            if done:
                break
            unpacked = unpack_tactical_binary_batch(obs_u8[None], torch.device("cpu"))
            pm = unpacked["primary_mask"][0].numpy()
            ptm = unpacked["place_tile_mask"][0].numpy()

            # 1. Pick draft choice if open
            choices = [
                a
                for a in range(
                    TACTICAL_PICK_OPTION_BASE,
                    TACTICAL_PICK_OPTION_BASE + TACTICAL_NUM_CHOICES,
                )
                if pm[a] > 0
            ]
            if choices:
                obs_u8, _, _, done, _ = env.step(choices[0], 0, 0)
                continue

            # 2. Place any bench unit explicitly onto a legal tile with facing dir=1 (right)
            place_bench = [
                a
                for a in range(TACTICAL_PLACE_BASE, TACTICAL_PLACE_BASE + TACTICAL_NUM_BENCH)
                if pm[a] > 0
            ]
            if place_bench and not placed_unit:
                p_act = place_bench[0]
                u_idx = p_act - TACTICAL_PLACE_BASE
                legal_tiles = np.flatnonzero(ptm[u_idx] > 0)
                assert len(legal_tiles) > 0
                t_slot = int(legal_tiles[0])
                assert "place" in describe_tactical_action(p_act, t_slot, 1)
                obs_u8, _, _, done, _ = env.step(p_act, t_slot, 1)
                placed_unit = True
                continue

            # 3. Buy a shop unit if affordable and we haven't placed yet
            buys = [
                a
                for a in range(TACTICAL_BUY_BASE, TACTICAL_BUY_BASE + TACTICAL_NUM_SHOP)
                if pm[a] > 0
            ]
            if buys and not placed_unit:
                obs_u8, _, _, done, _ = env.step(buys[0], 0, 0)
                continue

            # 4. Verify retreat mask becomes legal once a unit is on the board, then ready up
            retreats = [
                a
                for a in range(TACTICAL_RETREAT_BASE, TACTICAL_RETREAT_BASE + TACTICAL_NUM_BOARD)
                if pm[a] > 0
            ]
            if placed_unit and retreats and not advanced_round:
                obs_u8, _, _, done, info = env.step(TACTICAL_READY, 0, 0)
                if int(info.get("round", 0)) >= 2 or done:
                    advanced_round = True
                    break
                continue

            legal = np.flatnonzero(pm > 0)
            assert len(legal) > 0
            obs_u8, _, _, done, info = env.step(int(legal[0]), 0, 0)
            if int(info.get("round", 0)) >= 2:
                advanced_round = True
                break

        assert placed_unit, "Expected to execute an explicit atomic (unit, tile, dir) placement"
        assert advanced_round or done, "Expected to complete Round 1 cleanly without bot.js crutch"
    finally:
        env.close()


def test_dyna_surrogate_zero_tick_and_audit_buffer(tmp_path: Path) -> None:
    sur_ckpt = _make_dummy_surrogate_ckpt(tmp_path / "sur.pt")
    server = SurrogateInferenceServer(
        sur_ckpt,
        device=torch.device("cpu"),
        use_bf16=False,
        stochastic_lp=True,
        seed=123,
    )
    audit = OnlineAuditBuffer(max_samples=256)
    mode = ModeConfig(
        difficulty=DifficultyMode.ULTIMATE,
        match_format=MatchFormat.ALLIANCE,
        num_seats=4,
        teammate_strategies=("mixed",),
        teammate_visibility=TeammateVisibility.FULL,
    )
    env = StrongholdTacticalEnv(
        mode=mode,
        controlled_seats=(0,),
        surrogate_server=server,
        audit_buffer=audit,
        surrogate_prob=0.5,
        bot_rehearsal=0,
        band_explore_prob=0.25,
    )
    try:
        # Play 2 fast games picking choices + clicking READY to exercise both 0-tick Surrogate
        # rounds and real Battle.js audit rounds.
        for s in (401, 402):
            obs_u8, _, _ = env.reset(seed=s)
            done = False
            steps = 0
            while not done and steps < 80:
                unp = unpack_tactical_binary_batch(obs_u8[None], torch.device("cpu"))
                pm = unp["primary_mask"][0].numpy()
                choices = [
                    a
                    for a in range(TACTICAL_PICK_OPTION_BASE, TACTICAL_PICK_OPTION_BASE + 16)
                    if pm[a] > 0
                ]
                if choices:
                    act = choices[0]
                elif pm[TACTICAL_READY] > 0:
                    act = TACTICAL_READY
                else:
                    act = int(np.flatnonzero(pm > 0)[0])
                obs_u8, _, _, done, _ = env.step(act, 0, 0)
                steps += 1
        assert server.total_battles_served > 0, "Expected DynaBattle 0-tick Surrogate settlement"
        assert audit.total_added > 0, "Expected real Battle.js audit samples in OnlineAuditBuffer"
        sample = audit.sample(min(4, len(audit)), np.random.default_rng(0))
        assert sample is not None
        s_obs, s_tgt, s_meta = sample
        assert s_obs.ndim == 2 and s_tgt.shape[1] == 8 and s_meta.shape[1] == 4
    finally:
        env.close()
        server.close()


def test_v4_model_forward_factorized_bc_and_anchor_kl() -> None:
    model = StrongholdTacticalPolicy(preset="tiny_1m")
    anchor = StrongholdTacticalPolicy(preset="tiny_1m")
    bsz = 4
    raw = np.zeros((bsz, TACTICAL_BIN_BYTES), dtype=np.uint8)
    obs = unpack_tactical_binary_batch(raw, torch.device("cpu"))
    obs["primary_mask"] = torch.ones((bsz, TACTICAL_NUM_PRIMARY), dtype=torch.float32)
    obs["place_tile_mask"] = torch.ones(
        (bsz, TACTICAL_NUM_PLACE_UNITS, TACTICAL_NUM_TILES), dtype=torch.float32
    )
    obs["equip_target_mask"] = torch.ones(
        (bsz, TACTICAL_NUM_EQUIP, TACTICAL_NUM_PLACE_UNITS), dtype=torch.float32
    )

    acts, lp, ent, vc, vk, aux, kl = model(obs)
    assert acts.shape == (bsz, 3)
    assert lp.shape == (bsz,)
    assert ent.shape == (bsz,)
    assert vc.shape == (bsz,) and vk.shape == (bsz,)
    assert aux.ndim == 0 and kl.ndim == 0
    assert float(kl.item()) == 0.0

    # Test label-smoothed BC mode and single-pass Anchor KL mode
    _, bc_lp, _, _, _, _, _ = model(obs, acts, label_smoothing=0.05)
    assert torch.isfinite(bc_lp).all()

    with torch.no_grad():
        ap, at, ae, ad, _, _ = anchor.primary_logits_for_kl(obs, acts)
    _, _, _, _, _, _, kl_val = model(obs, acts, anchor_logits=(ap, at, ae, ad))
    assert torch.isfinite(kl_val)
    assert float(kl_val.item()) >= 0.0
    kl_val.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert len(grads) > 0


def test_v4_end_to_end_bc_dyna_ppo_and_real_eval(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Harvest tiny atomic BC shard from bot.js
    bc_data = tmp_path / "v4_bc_data"
    col = collect_tactical_bc_dataset(
        TacticalBCCollectConfig(
            out_dir=bc_data,
            target_samples=120,
            min_matches=2,
            num_workers=2,
            bot_rehearsal=0,
            min_rounds_alliance=1,
            min_rounds_solo=1,
            multi_mode=False,
            seed_start=91_000,
        )
    )
    assert col.total_samples >= 120
    assert col.sim_errors == 0
    assert col.place_samples > 0

    # 2. Train tiny_1m Factorized Atomic BC
    bc_ckpt_dir = tmp_path / "v4_bc_ckpt"
    bc_sum = train_tactical_bc(
        TacticalBCTrainConfig(
            data_dirs=(bc_data,),
            checkpoint_dir=bc_ckpt_dir,
            model_preset="tiny_1m",
            epochs=2,
            batch_size=32,
            val_frac=0.15,
            use_bf16=False,
            device="cpu",
        )
    )
    assert bc_sum.checkpoint_path is not None and bc_sum.checkpoint_path.exists()
    from ash_rl.run_manifest import validate

    bc_manifest = torch.load(bc_sum.checkpoint_path, weights_only=False)["run_manifest"]
    validate(bc_manifest)
    assert bc_manifest["data"]["shards"][0]["rows.jsonl"]
    assert bc_manifest["evaluation"]["matches"]
    assert bc_sum.validation_by_source["bot"]["rows"]
    assert bc_sum.validation_by_source["official_ocr"]["loss"] is None
    reloaded = load_tactical_policy(bc_sum.checkpoint_path, torch.device("cpu"))
    assert reloaded.param_count() > 0

    # 3. Run tiny_1m Dyna PPO warm-started from BC + dummy Surrogate + online Surrogate update
    sur_ckpt = _make_dummy_surrogate_ckpt(tmp_path / "sur.pt")
    rl_ckpt_dir = tmp_path / "v4_rl_ckpt"
    ppo_sum = train_tactical_dyna_ppo(
        ppo_cfg=TacticalPPOConfig(
            total_timesteps=128,
            num_envs=2,
            num_steps=32,
            minibatch_size=32,
            update_epochs=2,
            critic_warmup_updates=1,
            surrogate_ckpt=sur_ckpt,
            surrogate_prob=0.5,
            online_surrogate_every=1,
            online_surrogate_steps=1,
            online_surrogate_batch=2,
            bot_rehearsal=0,
            enable_multi_env=False,
            model_preset="tiny_1m",
            use_bf16=False,
            save_every_updates=0,
            checkpoint_dir=rl_ckpt_dir,
            resume_from=bc_sum.checkpoint_path,
            device="cpu",
            seed=303,
        ),
    )
    assert ppo_sum.updates >= 2
    assert ppo_sum.checkpoint_path is not None and ppo_sum.checkpoint_path.exists()
    ppo_manifest = torch.load(ppo_sum.checkpoint_path, weights_only=False)["run_manifest"]
    validate(ppo_manifest)
    assert ppo_manifest["parent_checkpoint"]["name"] == bc_sum.checkpoint_path.name

    # 4. Run 100% real Battle.js, zero-bot.js-crutch eval (verifies wait_full_match summary)
    replay_check = Path(__file__).parent / "fixtures" / "check_eval_battle.mjs"
    monkeypatch.setenv("NODE_OPTIONS", f"--import={replay_check.as_uri()}")
    ev = evaluate_tactical_policy_real(
        ppo_sum.checkpoint_path,
        seeds=[101],
        four_seat=False,
        device_str="cpu",
    )
    assert ev["games"] == 1
    assert ev["full_summary_games"] == 1
    assert ev["mean_rounds"] >= 1.0
    assert ev["mean_team_boss_damage"] >= 0.0
    assert TACTICAL_NUM_DIRS == 4


def test_v41_anti_loop_extreme_mode_and_pessimistic_surrogate(tmp_path: Path) -> None:
    # 1. Verify DifficultyMode.EXTREME resolves cleanly to official HARD mode (v4.1 DIFF_MAP fix)
    mode_ext = ModeConfig(
        difficulty=DifficultyMode.EXTREME,
        match_format=MatchFormat.ALLIANCE,
        num_seats=4,
        teammate_strategies=("mixed",),
        teammate_visibility=TeammateVisibility.FULL,
    )
    env = StrongholdTacticalEnv(
        mode=mode_ext,
        controlled_seats=(0,),
        surrogate_server=None,
        surrogate_prob=0.0,
        bot_rehearsal=0,
    )
    try:
        obs_u8, _, info0 = env.reset(seed=512)
        assert info0["mode_id"] is not None
        # Pick band, buy one unit, place it, verify own tile is masked out after placement,
        # and after a 2nd board move the unit is capped out for the rest of the round.
        placed_tile = -1
        checked_anti_loop = False
        done = False
        for _ in range(30):
            if done:
                break
            unp = unpack_tactical_binary_batch(obs_u8[None], torch.device("cpu"))
            pm = unp["primary_mask"][0].numpy()
            ptm = unp["place_tile_mask"][0].numpy()
            choices = [
                a
                for a in range(
                    TACTICAL_PICK_OPTION_BASE,
                    TACTICAL_PICK_OPTION_BASE + TACTICAL_NUM_CHOICES,
                )
                if pm[a] > 0
            ]
            if choices:
                obs_u8, _, _, done, _ = env.step(choices[0], 0, 0)
                continue
            place_bench = [
                a
                for a in range(TACTICAL_PLACE_BASE, TACTICAL_PLACE_BASE + TACTICAL_NUM_BENCH)
                if pm[a] > 0
            ]
            if place_bench and placed_tile < 0:
                p_act = place_bench[0]
                u_idx = p_act - TACTICAL_PLACE_BASE
                legal_tiles = np.flatnonzero(ptm[u_idx] > 0)
                placed_tile = int(legal_tiles[0])
                obs_u8, _, _, done, _ = env.step(p_act, placed_tile, 0)
                continue
            if placed_tile >= 0:
                # Board slot 0 (unit index TACTICAL_NUM_BENCH) must NOT allow re-clicking own tile!
                b_u = TACTICAL_NUM_BENCH
                assert ptm[b_u, placed_tile] == 0, "Self-tile re-click must be masked after placing"
                legal_next = np.flatnonzero(ptm[b_u] > 0)
                if len(legal_next) > 0:
                    obs_u8, _, _, done, _ = env.step(
                        TACTICAL_PLACE_BASE + b_u, int(legal_next[0]), 1
                    )
                    unp2 = unpack_tactical_binary_batch(obs_u8[None], torch.device("cpu"))
                    pm2 = unp2["primary_mask"][0].numpy()
                    # After 2 moves in one round, unit must be capped out from further moves
                    assert pm2[TACTICAL_PLACE_BASE + b_u] == 0
                    checked_anti_loop = True
                    break
                checked_anti_loop = True
                break
            buys = [
                a
                for a in range(TACTICAL_BUY_BASE, TACTICAL_BUY_BASE + TACTICAL_NUM_SHOP)
                if pm[a] > 0
            ]
            if buys:
                obs_u8, _, _, done, _ = env.step(buys[0], 0, 0)
                continue
            legal = np.flatnonzero(pm > 0)
            obs_u8, _, _, done, _ = env.step(int(legal[0]), 0, 0)
        assert checked_anti_loop
    finally:
        env.close()

    # 2. Verify pessimistic exponential tilting never underestimates relative to beta=0
    sur_ckpt = _make_dummy_surrogate_ckpt(tmp_path / "sur_pess.pt")
    s_raw = SurrogateInferenceServer(
        sur_ckpt,
        device=torch.device("cpu"),
        use_bf16=False,
        stochastic_lp=False,
        pessimism_beta=0.0,
    )
    s_pess = SurrogateInferenceServer(
        sur_ckpt,
        device=torch.device("cpu"),
        use_bf16=False,
        stochastic_lp=False,
        pessimism_beta=0.15,
    )
    try:
        from ash_core.surrogate_schema import SURROGATE_BIN_BYTES

        dummy_batch = np.zeros((4, SURROGATE_BIN_BYTES), dtype=np.uint8)
        r0 = s_raw.predict(dummy_batch)
        r1 = s_pess.predict(dummy_batch)
        assert all(b["lp_loss"] >= a["lp_loss"] for a, b in zip(r0, r1, strict=True))
    finally:
        s_raw.close()
        s_pess.close()


def test_v42_two_seat_curriculum_and_ready_clears_overflow_stash() -> None:
    """Verify 2-seat (2 RL + 2 Bot) runs cleanly and READY never loops on TEMP_NOT_EMPTY."""
    mode = ModeConfig(
        difficulty=DifficultyMode.ULTIMATE,
        match_format=MatchFormat.ALLIANCE,
        num_seats=4,
        teammate_strategies=("mixed",),
        teammate_visibility=TeammateVisibility.FULL,
    )
    env = StrongholdTacticalEnv(
        mode=mode,
        controlled_seats=(0, 1),
        surrogate_server=None,
        surrogate_prob=0.0,
        bot_rehearsal=0,
        wait_full_match=False,
    )
    try:
        obs_u8, seat, _ = env.reset(seed=108)
        seen_seats = {seat}
        done = False
        steps = 0
        # Play through opening draft + several rounds buying everything affordable then READY
        while not done and steps < 120:
            unp = unpack_tactical_binary_batch(obs_u8[None], torch.device("cpu"))
            pm = unp["primary_mask"][0].numpy()
            choices = [
                a
                for a in range(
                    TACTICAL_PICK_OPTION_BASE,
                    TACTICAL_PICK_OPTION_BASE + TACTICAL_NUM_CHOICES,
                )
                if pm[a] > 0
            ]
            if choices:
                act = choices[0]
            else:
                buys = [
                    a
                    for a in range(TACTICAL_BUY_BASE, TACTICAL_BUY_BASE + TACTICAL_NUM_SHOP)
                    if pm[a] > 0
                ]
                if buys and steps % 4 != 3:
                    act = buys[0]
                elif pm[TACTICAL_READY] > 0:
                    act = TACTICAL_READY
                else:
                    act = int(np.flatnonzero(pm > 0)[0])
            obs_u8, nxt_seat, _, done, info = env.step(act, 0, 0)
            seen_seats.add(nxt_seat)
            assert info.get("exec_error") != "TEMP_NOT_EMPTY", "READY must resolve overflow stash"
            steps += 1
        assert {0, 1}.issubset(seen_seats), "Expected both controlled seats (0, 1) to act"
    finally:
        env.close()


def test_v43_endgame_sandbox_handover_and_boss_progress() -> None:
    """Verify R11 Endgame Boss Sandbox hands over untouched R11 PREP via acceptAiHandover."""
    mode = ModeConfig(
        difficulty=DifficultyMode.ULTIMATE,
        match_format=MatchFormat.ALLIANCE,
        num_seats=4,
        teammate_strategies=("mixed",),
        teammate_visibility=TeammateVisibility.FULL,
    )
    env = StrongholdTacticalEnv(
        mode=mode,
        controlled_seats=(0, 1, 2, 3),
        surrogate_server=None,
        surrogate_prob=0.0,
        bot_rehearsal=0,
        start_round=11,
    )
    try:
        obs_u8, _, info0 = env.reset(seed=101)
        assert info0["start_round"] == 11, f"Expected handover at R11, got {info0}"
        assert info0["round"] >= 11
        assert info0["decision_kind"] == "prep"
        # Play through R11..R14 by clicking READY / picking popups and verify clean termination
        done = False
        steps = 0
        last_info: dict[str, Any] = {}
        while not done and steps < 80:
            unp = unpack_tactical_binary_batch(obs_u8[None], torch.device("cpu"))
            pm = unp["primary_mask"][0].numpy()
            choices = [
                a
                for a in range(
                    TACTICAL_PICK_OPTION_BASE,
                    TACTICAL_PICK_OPTION_BASE + TACTICAL_NUM_CHOICES,
                )
                if pm[a] > 0
            ]
            if choices:
                act = choices[0]
            elif pm[TACTICAL_READY] > 0:
                act = TACTICAL_READY
            else:
                act = int(np.flatnonzero(pm > 0)[0])
            obs_u8, _, _, done, last_info = env.step(act, 0, 0)
            steps += 1
        assert done, "Endgame sandbox should terminate quickly within R11..R14"
        assert int(last_info.get("sim_errors", 0) or 0) == 0
        bp = float(last_info.get("boss_pool_progress", 0.0) or 0.0)
        assert 0.0 <= bp <= 1.0
    finally:
        env.close()



