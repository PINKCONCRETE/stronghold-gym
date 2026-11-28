"""Gymnasium single-seat wrapper over pluggable Stronghold simulation backends."""

from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from ash_core.config import ModeConfig
from ash_core.schema import ActionKind, StrongholdAction, StrongholdState
from ash_sim.backend import InMemoryMockBackend, SimBackend


class StrongholdSingleSeatEnv(gym.Env[dict[str, Any], np.int64]):
    """Standard Gymnasium wrapper exposing strict action masks for RL algorithms."""

    def __init__(
        self,
        backend: SimBackend | None = None,
        mode: ModeConfig | None = None,
    ) -> None:
        super().__init__()
        self._backend: SimBackend = backend or InMemoryMockBackend()
        self._mode = mode or ModeConfig()
        self._action_kinds = tuple(ActionKind)
        self.action_space = spaces.Discrete(len(self._action_kinds))
        self.observation_space = spaces.Dict(
            {
                "round_index": spaces.Box(low=1, high=30, shape=(1,), dtype=np.int32),
                "gold": spaces.Box(low=0, high=999, shape=(1,), dtype=np.int32),
                "hp": spaces.Box(low=0, high=999, shape=(1,), dtype=np.int32),
                "shop_level": spaces.Box(low=1, high=6, shape=(1,), dtype=np.int32),
                "is_boss_round": spaces.Box(low=0, high=1, shape=(1,), dtype=np.int8),
                "action_mask": spaces.MultiBinary(len(self._action_kinds)),
            }
        )
        self._last_mask: dict[ActionKind, bool] = {}

    def _encode(
        self,
        state: StrongholdState,
        mask: dict[ActionKind, bool],
    ) -> dict[str, Any]:
        mask_vec = np.array(
            [1 if mask.get(kind, False) else 0 for kind in self._action_kinds],
            dtype=np.int8,
        )
        return {
            "round_index": np.array([state.round_index], dtype=np.int32),
            "gold": np.array([state.gold], dtype=np.int32),
            "hp": np.array([state.hp], dtype=np.int32),
            "shop_level": np.array([state.shop_level], dtype=np.int32),
            "is_boss_round": np.array([1 if state.is_boss_round else 0], dtype=np.int8),
            "action_mask": mask_vec,
        }

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        super().reset(seed=seed)
        effective_seed = 0 if seed is None else int(seed)
        state, mask = self._backend.reset(seed=effective_seed, mode=self._mode)
        self._last_mask = mask
        return self._encode(state, mask), {"state": state, "action_mask": mask}

    def step(
        self, action: np.int64 | int
    ) -> tuple[dict[str, Any], float, bool, bool, dict[str, Any]]:
        kind = self._action_kinds[int(action)]
        if not self._last_mask.get(kind, False):
            msg = f"Illegal action {kind.value} rejected by action_mask."
            raise ValueError(msg)
        state, reward, terminated, mask, info = self._backend.step(StrongholdAction(kind=kind))
        self._last_mask = mask
        info_out = dict(info)
        info_out["state"] = state
        info_out["action_mask"] = mask
        return self._encode(state, mask), reward, terminated, False, info_out

    def close(self) -> None:
        self._backend.close()
