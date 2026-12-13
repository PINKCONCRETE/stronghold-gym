"""Full-information v2 107-action entity Gymnasium env and parallel Node.js worker pool."""

from __future__ import annotations

from collections.abc import Sequence
from concurrent.futures import ALL_COMPLETED, FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from numpy.typing import NDArray

from ash_core.actions import (
    BOND_FEAT_DIM,
    CHOICE_FEAT_DIM,
    ENTITY_VOCAB_SIZE,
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
from ash_core.config import ModeConfig
from ash_sim.backend import NodeIpcBackend


def build_rich_obs_space() -> spaces.Dict:
    """Return the fixed-shape v2 Full-Information Dict observation space."""
    return spaces.Dict(
        {
            "global_vec": spaces.Box(low=-10.0, high=10.0, shape=(GLOBAL_DIM,), dtype=np.float32),
            "global_ids": spaces.Box(
                low=0, high=ENTITY_VOCAB_SIZE - 1, shape=(NUM_GLOBAL_IDS,), dtype=np.int64
            ),
            "bond_tokens": spaces.Box(
                low=-10.0, high=10.0, shape=(NUM_BOND_SLOTS, BOND_FEAT_DIM), dtype=np.float32
            ),
            "bond_ids": spaces.Box(
                low=0, high=ENTITY_VOCAB_SIZE - 1, shape=(NUM_BOND_SLOTS,), dtype=np.int64
            ),
            "bond_mask": spaces.MultiBinary(NUM_BOND_SLOTS),
            "shop_tokens": spaces.Box(
                low=-10.0, high=10.0, shape=(NUM_SHOP_SLOTS, SHOP_FEAT_DIM), dtype=np.float32
            ),
            "shop_ids": spaces.Box(
                low=0, high=ENTITY_VOCAB_SIZE - 1, shape=(NUM_SHOP_SLOTS,), dtype=np.int64
            ),
            "shop_mask": spaces.MultiBinary(NUM_SHOP_SLOTS),
            "unit_tokens": spaces.Box(
                low=-10.0, high=10.0, shape=(NUM_UNIT_SLOTS, UNIT_FEAT_DIM), dtype=np.float32
            ),
            "unit_ids": spaces.Box(
                low=0, high=ENTITY_VOCAB_SIZE - 1, shape=(NUM_UNIT_SLOTS,), dtype=np.int64
            ),
            "unit_mask": spaces.MultiBinary(NUM_UNIT_SLOTS),
            "choice_tokens": spaces.Box(
                low=-10.0, high=10.0, shape=(NUM_CHOICE_SLOTS, CHOICE_FEAT_DIM), dtype=np.float32
            ),
            "choice_ids": spaces.Box(
                low=0, high=ENTITY_VOCAB_SIZE - 1, shape=(NUM_CHOICE_SLOTS,), dtype=np.int64
            ),
            "choice_mask": spaces.MultiBinary(NUM_CHOICE_SLOTS),
            "teammate_tokens": spaces.Box(
                low=-10.0,
                high=10.0,
                shape=(NUM_TEAMMATE_SLOTS, TEAMMATE_FEAT_DIM),
                dtype=np.float32,
            ),
            "teammate_ids": spaces.Box(
                low=0, high=ENTITY_VOCAB_SIZE - 1, shape=(NUM_TEAMMATE_SLOTS,), dtype=np.int64
            ),
            "teammate_mask": spaces.MultiBinary(NUM_TEAMMATE_SLOTS),
            "action_mask": spaces.MultiBinary(NUM_RICH_ACTIONS),
        }
    )


_OBS_F32_COUNT = (
    GLOBAL_DIM
    + NUM_BOND_SLOTS * BOND_FEAT_DIM
    + NUM_SHOP_SLOTS * SHOP_FEAT_DIM
    + NUM_UNIT_SLOTS * UNIT_FEAT_DIM
    + NUM_CHOICE_SLOTS * CHOICE_FEAT_DIM
    + NUM_TEAMMATE_SLOTS * TEAMMATE_FEAT_DIM
)
_OBS_I32_COUNT = (
    NUM_GLOBAL_IDS
    + NUM_BOND_SLOTS
    + NUM_SHOP_SLOTS
    + NUM_UNIT_SLOTS
    + NUM_CHOICE_SLOTS
    + NUM_TEAMMATE_SLOTS
)
_OBS_I8_COUNT = (
    NUM_BOND_SLOTS
    + NUM_SHOP_SLOTS
    + NUM_UNIT_SLOTS
    + NUM_CHOICE_SLOTS
    + NUM_TEAMMATE_SLOTS
    + NUM_RICH_ACTIONS
)
_OBS_I32_BYTE_OFFSET = _OBS_F32_COUNT * 4
_OBS_I8_BYTE_OFFSET = _OBS_I32_BYTE_OFFSET + _OBS_I32_COUNT * 4
OBS_BIN_BYTES = _OBS_I8_BYTE_OFFSET + _OBS_I8_COUNT


def unpack_obs_binary(raw_bytes: bytes | bytearray | memoryview) -> dict[str, NDArray[Any]]:
    """Zero-copy unpack of a fixed-layout 13,160-byte little-endian observation frame."""
    if len(raw_bytes) != OBS_BIN_BYTES:
        msg = f"Invalid binary obs frame size: got {len(raw_bytes)}, expected {OBS_BIN_BYTES}"
        raise ValueError(msg)
    f32 = np.frombuffer(raw_bytes, dtype="<f4", count=_OBS_F32_COUNT, offset=0)
    ids = np.frombuffer(
        raw_bytes, dtype="<i4", count=_OBS_I32_COUNT, offset=_OBS_I32_BYTE_OFFSET
    ).astype(np.int64)
    masks = np.frombuffer(raw_bytes, dtype=np.int8, count=_OBS_I8_COUNT, offset=_OBS_I8_BYTE_OFFSET)

    o_bond_f = GLOBAL_DIM
    o_shop_f = o_bond_f + NUM_BOND_SLOTS * BOND_FEAT_DIM
    o_unit_f = o_shop_f + NUM_SHOP_SLOTS * SHOP_FEAT_DIM
    o_choice_f = o_unit_f + NUM_UNIT_SLOTS * UNIT_FEAT_DIM
    o_mate_f = o_choice_f + NUM_CHOICE_SLOTS * CHOICE_FEAT_DIM

    o_bond_i = NUM_GLOBAL_IDS
    o_shop_i = o_bond_i + NUM_BOND_SLOTS
    o_unit_i = o_shop_i + NUM_SHOP_SLOTS
    o_choice_i = o_unit_i + NUM_UNIT_SLOTS
    o_mate_i = o_choice_i + NUM_CHOICE_SLOTS

    o_shop_m = NUM_BOND_SLOTS
    o_unit_m = o_shop_m + NUM_SHOP_SLOTS
    o_choice_m = o_unit_m + NUM_UNIT_SLOTS
    o_mate_m = o_choice_m + NUM_CHOICE_SLOTS
    o_act_m = o_mate_m + NUM_TEAMMATE_SLOTS

    return {
        "global_vec": f32[0:o_bond_f],
        "global_ids": ids[0:o_bond_i],
        "bond_tokens": f32[o_bond_f:o_shop_f].reshape(NUM_BOND_SLOTS, BOND_FEAT_DIM),
        "bond_ids": ids[o_bond_i:o_shop_i],
        "bond_mask": masks[0:o_shop_m],
        "shop_tokens": f32[o_shop_f:o_unit_f].reshape(NUM_SHOP_SLOTS, SHOP_FEAT_DIM),
        "shop_ids": ids[o_shop_i:o_unit_i],
        "shop_mask": masks[o_shop_m:o_unit_m],
        "unit_tokens": f32[o_unit_f:o_choice_f].reshape(NUM_UNIT_SLOTS, UNIT_FEAT_DIM),
        "unit_ids": ids[o_unit_i:o_choice_i],
        "unit_mask": masks[o_unit_m:o_choice_m],
        "choice_tokens": f32[o_choice_f:o_mate_f].reshape(NUM_CHOICE_SLOTS, CHOICE_FEAT_DIM),
        "choice_ids": ids[o_choice_i:o_mate_i],
        "choice_mask": masks[o_choice_m:o_mate_m],
        "teammate_tokens": f32[o_mate_f:_OBS_F32_COUNT].reshape(
            NUM_TEAMMATE_SLOTS, TEAMMATE_FEAT_DIM
        ),
        "teammate_ids": ids[o_mate_i:_OBS_I32_COUNT],
        "teammate_mask": masks[o_mate_m:o_act_m],
        "action_mask": masks[o_act_m:_OBS_I8_COUNT],
    }


def _pack_tensors(raw: dict[str, Any], rich_mask: list[int]) -> dict[str, NDArray[Any]]:
    return {
        "global_vec": np.asarray(raw["global_vec"], dtype=np.float32),
        "global_ids": np.asarray(raw["global_ids"], dtype=np.int64),
        "bond_tokens": np.asarray(raw["bond_tokens"], dtype=np.float32),
        "bond_ids": np.asarray(raw["bond_ids"], dtype=np.int64),
        "bond_mask": np.asarray(raw["bond_mask"], dtype=np.int8),
        "shop_tokens": np.asarray(raw["shop_tokens"], dtype=np.float32),
        "shop_ids": np.asarray(raw["shop_ids"], dtype=np.int64),
        "shop_mask": np.asarray(raw["shop_mask"], dtype=np.int8),
        "unit_tokens": np.asarray(raw["unit_tokens"], dtype=np.float32),
        "unit_ids": np.asarray(raw["unit_ids"], dtype=np.int64),
        "unit_mask": np.asarray(raw["unit_mask"], dtype=np.int8),
        "choice_tokens": np.asarray(raw["choice_tokens"], dtype=np.float32),
        "choice_ids": np.asarray(raw["choice_ids"], dtype=np.int64),
        "choice_mask": np.asarray(raw["choice_mask"], dtype=np.int8),
        "teammate_tokens": np.asarray(raw["teammate_tokens"], dtype=np.float32),
        "teammate_ids": np.asarray(raw["teammate_ids"], dtype=np.int64),
        "teammate_mask": np.asarray(raw["teammate_mask"], dtype=np.int8),
        "action_mask": np.asarray(rich_mask, dtype=np.int8),
    }


def pack_response_obs(resp: dict[str, Any]) -> dict[str, NDArray[Any]]:
    """Decode observation tensors from either binary IPC frame or legacy JSON payload."""
    raw_bin = resp.get("obs_bin")
    if raw_bin is not None:
        return unpack_obs_binary(raw_bin)
    return _pack_tensors(resp["tensors"], resp["rich_action_mask"])


class StrongholdRichEnv(gym.Env[dict[str, Any], np.int64]):
    """High-fidelity 107-action entity-centric Gymnasium env for Stronghold Protocol: Regulation.

    Supports dynamic curriculum mode updates via ``set_mode(new_mode)`` without restarting the
    underlying Node.js worker process, plus ``teammate_visibility='full'|'blind'`` ablation.
    """

    def __init__(
        self,
        mode: ModeConfig | None = None,
        controlled_seats: Sequence[int] = (0,),
        backend: NodeIpcBackend | None = None,
        strict_mask: bool = True,
        include_viz: bool = False,
        fast_obs: bool = False,
        binary_obs: bool | None = None,
        record_battle_frames: bool = False,
        frame_stride: int = 3,
    ) -> None:
        super().__init__()
        self._mode = mode or ModeConfig()
        self._controlled_seats = tuple(controlled_seats)
        self._backend = backend or NodeIpcBackend(game_version=self._mode.game_version)
        self._strict_mask = strict_mask
        self._include_viz = include_viz
        self._fast_obs = fast_obs
        self._binary_obs = bool(fast_obs) if binary_obs is None else bool(binary_obs)
        self._record_battle_frames = record_battle_frames
        self._frame_stride = max(1, int(frame_stride))
        self.action_space = spaces.Discrete(NUM_RICH_ACTIONS)
        self.observation_space = build_rich_obs_space()
        self._last_rich_mask: NDArray[np.int8] = np.zeros(NUM_RICH_ACTIONS, dtype=np.int8)

    def set_mode(self, mode: ModeConfig) -> None:
        """Update the ModeConfig used on subsequent ``reset()`` calls (for curriculum/shaping)."""
        self._mode = mode

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[dict[str, NDArray[Any]], dict[str, Any]]:
        super().reset(seed=seed)
        if options and isinstance(options.get("mode"), ModeConfig):
            self._mode = options["mode"]
        effective_seed = 0 if seed is None else int(seed)
        resp = self._backend.rpc_raw(
            {
                "cmd": "reset",
                "seed": effective_seed,
                "mode": self._mode.model_dump(),
                "loadout": self._mode.resolved_loadout(),
                "diy": self._mode.resolved_diy(),
                "controlled_seats": list(self._controlled_seats),
                "include_viz": self._include_viz,
                "fast_obs": self._fast_obs,
                "binary_obs": self._binary_obs,
                "record_battle_frames": self._record_battle_frames,
                "frame_stride": self._frame_stride,
            }
        )
        obs = pack_response_obs(resp)
        self._last_rich_mask = obs["action_mask"]
        info = dict(resp.get("info", {}))
        info["active_seat"] = int(resp.get("active_seat", 0))
        if resp.get("state") is not None:
            info["raw_state"] = resp["state"]
        return obs, info

    def step(
        self, action: np.int64 | int
    ) -> tuple[dict[str, NDArray[Any]], float, bool, bool, dict[str, Any]]:
        act_id = int(action)
        if not (0 <= act_id < NUM_RICH_ACTIONS):
            msg = f"Action {act_id} out of range [0, {NUM_RICH_ACTIONS})."
            raise ValueError(msg)
        if self._strict_mask and int(self._last_rich_mask[act_id]) == 0:
            msg = f"Illegal action {act_id} rejected by rich action_mask."
            raise ValueError(msg)
        resp = self._backend.rpc_raw({"cmd": "step", "rich_action_id": act_id})
        obs = pack_response_obs(resp)
        self._last_rich_mask = obs["action_mask"]
        info = dict(resp.get("info", {}))
        info["active_seat"] = int(resp.get("active_seat", 0))
        if resp.get("state") is not None:
            info["raw_state"] = resp["state"]
        return obs, float(resp["reward"]), bool(resp["terminated"]), False, info

    def close(self) -> None:
        self._backend.close()


class ParallelNodeVecEnv:
    """Thread-dispatched pool of independent headless Node.js worker processes.

    Supports live curriculum stage promotion & annealed shaping updates across all workers.
    """

    def __init__(
        self,
        num_envs: int,
        mode: ModeConfig | None = None,
        base_seed: int = 1,
        controlled_seats: Sequence[int] = (0,),
        teammate_pool: Sequence[tuple[str, ...]] | None = None,
    ) -> None:
        if num_envs < 1:
            msg = "num_envs must be >= 1"
            raise ValueError(msg)
        self.num_envs = num_envs
        self._mode = mode or ModeConfig()
        self._base_seed = base_seed
        self._episode_counter = 0
        self._pool_strategies = (
            list(teammate_pool) if teammate_pool else [self._mode.teammate_strategies]
        )
        self._envs = [
            StrongholdRichEnv(
                mode=self._mode.model_copy(
                    update={
                        "teammate_strategies": self._pool_strategies[i % len(self._pool_strategies)]
                    }
                ),
                controlled_seats=controlled_seats,
            )
            for i in range(num_envs)
        ]
        self._pool = ThreadPoolExecutor(max_workers=num_envs)
        self.single_observation_space = self._envs[0].observation_space
        self.single_action_space = self._envs[0].action_space

    def set_mode(self, mode: ModeConfig) -> None:
        """Update every worker's ModeConfig for its next episode reset (curriculum/shaping)."""
        self._mode = mode
        for i, env in enumerate(self._envs):
            env.set_mode(
                mode.model_copy(
                    update={
                        "teammate_strategies": self._pool_strategies[i % len(self._pool_strategies)]
                    }
                )
            )

    def _next_seed(self) -> int:
        seed = self._base_seed + self._episode_counter
        self._episode_counter += 1
        return seed

    @staticmethod
    def _stack_obs(obs_list: list[dict[str, NDArray[Any]]]) -> dict[str, NDArray[Any]]:
        keys = obs_list[0].keys()
        return {k: np.stack([o[k] for o in obs_list], axis=0) for k in keys}

    def reset(self) -> tuple[dict[str, NDArray[Any]], list[dict[str, Any]]]:
        seeds = [self._next_seed() for _ in range(self.num_envs)]
        results = list(
            self._pool.map(
                lambda pair: pair[0].reset(seed=pair[1]),
                zip(self._envs, seeds, strict=True),
            )
        )
        obs_list = [r[0] for r in results]
        infos = [r[1] for r in results]
        return self._stack_obs(obs_list), infos

    def step(
        self, actions: Sequence[int] | NDArray[np.int64]
    ) -> tuple[
        dict[str, NDArray[Any]],
        NDArray[np.float32],
        NDArray[np.bool_],
        NDArray[np.bool_],
        list[dict[str, Any]],
    ]:
        def _step_one(
            idx: int,
        ) -> tuple[dict[str, NDArray[Any]], float, bool, bool, dict[str, Any]]:
            obs, reward, terminated, truncated, info = self._envs[idx].step(int(actions[idx]))
            if terminated or truncated:
                final_info = dict(info)
                new_obs, reset_info = self._envs[idx].reset(seed=self._next_seed())
                reset_info["final_info"] = final_info
                return new_obs, reward, terminated, truncated, reset_info
            return obs, reward, terminated, truncated, info

        results = list(self._pool.map(_step_one, range(self.num_envs)))
        obs_list = [r[0] for r in results]
        rewards = np.asarray([r[1] for r in results], dtype=np.float32)
        terminateds = np.asarray([r[2] for r in results], dtype=np.bool_)
        truncateds = np.asarray([r[3] for r in results], dtype=np.bool_)
        infos = [r[4] for r in results]
        return self._stack_obs(obs_list), rewards, terminateds, truncateds, infos

    def close(self) -> None:
        for env in self._envs:
            env.close()
        self._pool.shutdown(wait=True)


_StepPayload = tuple[int, dict[str, NDArray[Any]], float, bool, dict[str, Any]]


class AsyncNodeVecEnv:
    """Asynchronous ready-queue pool of headless Node.js workers.

    Eliminates lockstep battle-straggler stalls: prep actions (~2.5 ms) keep stepping
    immediately without waiting for peer workers simulating 4-seat battles (~200-350 ms).
    Supports heterogeneous per-worker ``ModeConfig`` assignments for multi-env training.
    """

    def __init__(
        self,
        num_envs: int,
        mode: ModeConfig | None = None,
        base_seed: int = 1,
        controlled_seats: Sequence[int] = (0,),
        env_modes: Sequence[tuple[str, ModeConfig]] | None = None,
        fast_obs: bool = True,
        binary_obs: bool | None = None,
        coalesce_timeout_s: float = 0.0015,
    ) -> None:
        if num_envs < 1:
            msg = "num_envs must be >= 1"
            raise ValueError(msg)
        self.num_envs = num_envs
        self._base_seed = base_seed
        self._episode_counter = 0
        self._coalesce_timeout_s = max(0.0, float(coalesce_timeout_s))
        default_mode = mode or ModeConfig()
        default_label = f"{default_mode.match_format.value}:{default_mode.difficulty.value}"

        if env_modes is not None:
            if len(env_modes) != num_envs:
                msg = f"env_modes length ({len(env_modes)}) must equal num_envs ({num_envs})"
                raise ValueError(msg)
            resolved = list(env_modes)
        else:
            resolved = [(default_label, default_mode) for _ in range(num_envs)]

        self._mode_labels: list[str] = [lbl for lbl, _ in resolved]
        self._envs = [
            StrongholdRichEnv(
                mode=m,
                controlled_seats=controlled_seats,
                fast_obs=fast_obs,
                binary_obs=binary_obs,
            )
            for _, m in resolved
        ]
        self._pool = ThreadPoolExecutor(max_workers=num_envs)
        self._pending: dict[Future[_StepPayload], int] = {}
        self.single_observation_space = self._envs[0].observation_space
        self.single_action_space = self._envs[0].action_space

    @property
    def pending_count(self) -> int:
        """Number of workers currently executing a step in flight."""
        return len(self._pending)

    def set_mode(self, mode: ModeConfig, label: str | None = None) -> None:
        """Update all workers to a single ModeConfig for subsequent episode resets."""
        lbl = label or f"{mode.match_format.value}:{mode.difficulty.value}"
        for i, env in enumerate(self._envs):
            self._mode_labels[i] = lbl
            env.set_mode(mode)

    def set_modes(self, env_modes: Sequence[tuple[str, ModeConfig]]) -> None:
        """Update each worker's ModeConfig independently for multi-env training."""
        if len(env_modes) != self.num_envs:
            msg = f"env_modes length ({len(env_modes)}) must equal num_envs ({self.num_envs})"
            raise ValueError(msg)
        for i, (lbl, m) in enumerate(env_modes):
            self._mode_labels[i] = lbl
            self._envs[i].set_mode(m)

    def _next_seed(self) -> int:
        seed = self._base_seed + self._episode_counter
        self._episode_counter += 1
        return seed

    @staticmethod
    def stack_obs(obs_list: Sequence[dict[str, NDArray[Any]]]) -> dict[str, NDArray[Any]]:
        keys = obs_list[0].keys()
        return {k: np.stack([o[k] for o in obs_list], axis=0) for k in keys}

    def reset_all(self) -> tuple[list[dict[str, NDArray[Any]]], list[dict[str, Any]]]:
        """Reset every worker in parallel and return per-worker obs and info lists."""
        if self._pending:
            wait(self._pending.keys(), return_when=ALL_COMPLETED)
            self._pending.clear()
        seeds = [self._next_seed() for _ in range(self.num_envs)]

        def _reset_one(pair: tuple[int, int]) -> tuple[dict[str, NDArray[Any]], dict[str, Any]]:
            idx, seed = pair
            obs, info = self._envs[idx].reset(seed=seed)
            info["env_label"] = self._mode_labels[idx]
            return obs, info

        results = list(self._pool.map(_reset_one, enumerate(seeds)))
        return [r[0] for r in results], [r[1] for r in results]

    def _step_one(self, idx: int, act: int) -> _StepPayload:
        label = self._mode_labels[idx]
        obs, reward, terminated, truncated, info = self._envs[idx].step(act)
        info["env_label"] = label
        done = bool(terminated or truncated)
        if done:
            final_info = dict(info)
            new_obs, reset_info = self._envs[idx].reset(seed=self._next_seed())
            reset_info["final_info"] = final_info
            reset_info["env_label"] = self._mode_labels[idx]
            return idx, new_obs, reward, True, reset_info
        return idx, obs, reward, False, info

    def submit_actions(
        self,
        env_indices: Sequence[int],
        actions: Sequence[int] | NDArray[np.int64],
    ) -> None:
        """Dispatch actions asynchronously to the specified ready worker indices."""
        for env_idx, act in zip(env_indices, actions, strict=True):
            fut = self._pool.submit(self._step_one, int(env_idx), int(act))
            self._pending[fut] = int(env_idx)

    def recv_ready(
        self,
        *,
        target_batch: int = 1,
        wait_all: bool = False,
    ) -> tuple[
        list[int],
        list[dict[str, NDArray[Any]]],
        NDArray[np.float32],
        NDArray[np.bool_],
        list[dict[str, Any]],
    ]:
        """Wait for ready workers without stalling on slow mid-battle peers."""
        if not self._pending:
            return (
                [],
                [],
                np.empty(0, dtype=np.float32),
                np.empty(0, dtype=np.bool_),
                [],
            )

        if wait_all:
            done_futs, _ = wait(self._pending.keys(), return_when=ALL_COMPLETED)
        else:
            done_futs, not_done = wait(self._pending.keys(), return_when=FIRST_COMPLETED)
            if self._coalesce_timeout_s > 0.0 and len(done_futs) < target_batch and not_done:
                extra, _ = wait(
                    not_done,
                    timeout=self._coalesce_timeout_s,
                    return_when=ALL_COMPLETED,
                )
                if extra:
                    done_futs = done_futs | extra

        payloads: list[_StepPayload] = []
        for fut in done_futs:
            self._pending.pop(fut, None)
            payloads.append(fut.result())
        payloads.sort(key=lambda item: item[0])

        ready_indices = [p[0] for p in payloads]
        obs_list = [p[1] for p in payloads]
        rewards = np.asarray([p[2] for p in payloads], dtype=np.float32)
        dones = np.asarray([p[3] for p in payloads], dtype=np.bool_)
        infos = [p[4] for p in payloads]
        return ready_indices, obs_list, rewards, dones, infos

    def close(self) -> None:
        if self._pending:
            wait(self._pending.keys(), return_when=ALL_COMPLETED)
            self._pending.clear()
        for env in self._envs:
            env.close()
        self._pool.shutdown(wait=True)
