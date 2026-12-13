"""Exercise the rollout pool using independent in-process native matches."""

import hashlib
import json
import socket
import subprocess
from contextlib import ExitStack, closing
from pathlib import Path

import numpy as np
import pytest

from ash_core.config import DEFAULT_GAME_VERSION
from ash_rl.tactical_eval import evaluation_mode
from ash_sim.tactical_env import AsyncTacticalVecEnv, StrongholdTacticalEnv, TacticalMatchSpec

pytest.importorskip("ash_battle_batch")


def test_native_step_batch_preserves_environment_order_and_ready_queue(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def forbid(*args: object, **kwargs: object) -> None:
        raise AssertionError("the native batch attempted to start a process or connect")

    monkeypatch.setattr(subprocess, "Popen", forbid)
    monkeypatch.setattr(socket.socket, "connect", forbid)
    mode = evaluation_mode(DEFAULT_GAME_VERSION)
    seats = (0, 1, 2, 3)
    spec = TacticalMatchSpec("native", mode, seats, 0.0, 0, 0.0)
    seed = 97330
    archive = Path(__file__).resolve().parents[1] / "research/v7/raw/v73/native-gym-draft.jsonl"
    tape = next(
        row for row in map(json.loads, archive.read_text().splitlines()) if row["seed"] == seed
    )
    with ExitStack() as stack:
        pool = stack.enter_context(
            closing(
                AsyncTacticalVecEnv(
                    2, lambda index, seed: spec, base_seed=seed, native_opening=True
                )
            )
        )
        workers = [
            stack.enter_context(
                closing(StrongholdTacticalEnv(mode, controlled_seats=seats, native_opening=True))
            )
            for _ in range(2)
        ]
        for i, seat, wire, _, _ in pool.reset_all():
            other, acting, _ = workers[i].reset(seed + i)
            assert seat == acting
            np.testing.assert_array_equal(wire, other)
        indices = [1, 0]
        for n, pick in enumerate(tape["picks"]):
            # A primary of 64 picks the first remaining legal strategy for match 1.
            actions = np.array([[64, 0, 0], pick["action"]], dtype=np.int64)
            if n == 0:
                with pytest.raises(ValueError, match="distinct environment"):
                    pool.step_batch([1, 1], actions)
                pool.submit_actions([0], actions[1:])
                with pytest.raises(RuntimeError, match="outstanding"):
                    pool.step_batch([0], actions[1:])
                result = pool.step_batch([1], actions[:1]) + pool.recv_ready(wait_all=True)
            else:
                result = pool.step_batch(indices, actions)
            assert [r.env_idx for r in result] == indices
            for row, idx, action in zip(result, indices, actions, strict=True):
                wire, seat, reward, done, info = workers[idx].step(*action.tolist())
                assert (row.next_seat, row.reward, row.terminated) == (seat, reward, done)
                assert row.info == {**info, "env_label": "native"}
                np.testing.assert_array_equal(row.next_obs_u8, wire)
            digest = hashlib.sha256(result[1].next_obs_u8.tobytes()).hexdigest()
            assert digest == (tape["frames"][n + 1] if n < 3 else tape["firstPrep"])
        assert pool.pending_count == 0
