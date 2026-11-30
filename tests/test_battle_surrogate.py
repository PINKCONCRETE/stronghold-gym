"""End-to-end tests for Neural Battle Surrogate schema, collector, trainer, and predictor."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from ash_core.config import DifficultyMode, MatchFormat, ModeConfig
from ash_core.surrogate_schema import (
    SURROGATE_BIN_BYTES,
    SURROGATE_META_DIM,
    SURROGATE_TARGET_DIM,
    unpack_surrogate_binary_batch,
)
from ash_rl.surrogate import (
    BattleSurrogatePredictor,
    SurrogateTrainConfig,
    train_battle_surrogate,
)
from ash_rl.surrogate_collect import SurrogateCollectConfig, collect_surrogate_dataset
from ash_sim.backend import NodeIpcBackend


def test_surrogate_collect_train_and_predict_e2e(tmp_path: Path) -> None:
    """Harvest paired clean+perturbed Battle.js samples, train tiny surrogate, and predict."""
    data_dir = tmp_path / "sur_data"
    col_summary = collect_surrogate_dataset(
        SurrogateCollectConfig(
            out_dir=data_dir,
            target_samples=40,
            num_workers=2,
            bot_rehearsal=0,
            perturb_per_round=1,
            max_samples_per_episode=64,
            multi_mode=True,
            seed_start=9001,
        )
    )
    assert col_summary.total_samples >= 40
    assert col_summary.clean_samples > 0
    assert col_summary.perturbed_samples > 0
    assert col_summary.sim_errors == 0

    obs_raw = np.fromfile(data_dir / "obs_bin.u8", dtype=np.uint8).reshape(
        -1, SURROGATE_BIN_BYTES
    )
    targets = np.fromfile(data_dir / "targets.f32", dtype=np.float32).reshape(
        -1, SURROGATE_TARGET_DIM
    )
    meta = np.fromfile(data_dir / "meta.i32", dtype=np.int32).reshape(-1, SURROGATE_META_DIM)
    assert obs_raw.shape[0] == col_summary.total_samples
    assert targets.shape[0] == col_summary.total_samples
    assert meta.shape[0] == col_summary.total_samples

    # Verify non-trivial battlefield tile, unit, bond, and wave tensors unpack cleanly
    unpacked = unpack_surrogate_binary_batch(obs_raw[:8], torch.device("cpu"))
    assert tuple(unpacked["tile_tokens"].shape) == (8, 36, 28)
    assert tuple(unpacked["board_tokens"].shape) == (8, 12, 44)
    assert tuple(unpacked["board_item_ids"].shape) == (8, 12, 4)
    assert tuple(unpacked["wave_tokens"].shape) == (8, 16, 16)
    assert float(unpacked["tile_tokens"].abs().sum()) > 0.0
    assert float(unpacked["wave_tokens"].abs().sum()) > 0.0
    assert int(unpacked["board_mask"].sum()) > 0

    # Train tiny BattleSurrogateNet end-to-end
    ckpt_dir = tmp_path / "sur_ckpt"
    train_summary = train_battle_surrogate(
        SurrogateTrainConfig(
            data_dirs=(data_dir,),
            checkpoint_dir=ckpt_dir,
            preset="tiny_1m",
            epochs=2,
            batch_size=16,
            learning_rate=1e-3,
            val_frac=0.25,
            use_bf16=False,
            compile_model=False,
            seed=123,
            device="cpu",
        )
    )
    assert train_summary.checkpoint_path is not None
    assert train_summary.checkpoint_path.exists()
    assert np.isfinite(train_summary.best_metrics.val_loss)
    assert (ckpt_dir / "surrogate_eval.json").exists()

    # Load via portable BattleSurrogatePredictor & score live encode_current_battle RPC
    predictor = BattleSurrogatePredictor(train_summary.checkpoint_path, device="cpu")
    preds = predictor.predict_batch(obs_raw[:4])
    assert preds.p_perfect.shape == (4,)
    assert preds.expected_lp_loss.shape == (4,)
    assert np.all((preds.p_perfect >= 0.0) & (preds.p_perfect <= 1.0))
    assert np.all(preds.expected_lp_loss >= 0.0)

    backend = NodeIpcBackend(game_version="act3autochess@V3_1")
    try:
        mode = ModeConfig(
            game_version="act3autochess@V3_1",
            difficulty=DifficultyMode.ULTIMATE,
            match_format=MatchFormat.ALLIANCE,
            num_seats=4,
            loadout_preset="meta_v3_1",
            diy_preset="none",
        )
        resp = backend.rpc_raw(
            {
                "cmd": "reset",
                "seed": 42,
                "mode": mode.model_dump(),
                "loadout": mode.resolved_loadout(),
                "diy": mode.resolved_diy(),
                "controlled_seats": [0],
                "fast_obs": True,
                "binary_obs": True,
            }
        )
        # Advance out of band draft into Round 1 prep so match.wave is active
        mask = np.frombuffer(resp["obs_bin"], dtype=np.int8)[-107:]
        first_legal = int(np.nonzero(mask > 0)[0][0])
        backend.rpc_raw({"cmd": "step", "rich_action_id": first_legal})
        enc = backend.rpc_raw({"cmd": "encode_current_battle", "seat": 0})
        assert int(enc["bin_obs_bytes"]) == SURROGATE_BIN_BYTES
        live_arr = np.frombuffer(enc["obs_bin"], dtype=np.uint8).reshape(1, SURROGATE_BIN_BYTES)
        live_pred = predictor.predict_batch(live_arr)
        assert live_pred.expected_lp_loss.shape == (1,)
        assert np.isfinite(float(live_pred.expected_lp_loss[0]))
    finally:
        backend.close()
