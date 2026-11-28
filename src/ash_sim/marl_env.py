"""PettingZoo-compatible AEC multi-agent environment for 1-4 seat Alliance Simulation."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from gymnasium import spaces
from numpy.typing import NDArray

from ash_core.actions import NUM_RICH_ACTIONS
from ash_core.config import ModeConfig
from ash_sim.backend import NodeIpcBackend
from ash_sim.rich_env import _pack_tensors, build_rich_obs_space


class StrongholdAllianceAECEnv:
    """Turn-based multi-agent Alliance environment controlling 1..4 seats in one match.

    Follows PettingZoo AEC semantics (``reset``, ``observe``, ``last``, ``step``,
    ``agent_selection``, ``rewards``, ``terminations``, ``truncations``, ``infos``)
    for cooperative self-play and population-based League training.
    """

    def __init__(
        self,
        mode: ModeConfig | None = None,
        controlled_seats: Sequence[int] = (0, 1, 2, 3),
        backend: NodeIpcBackend | None = None,
    ) -> None:
        self._mode = mode or ModeConfig()
        self._seats = tuple(controlled_seats)
        self.possible_agents: list[str] = [f"seat_{s}" for s in self._seats]
        self.agents: list[str] = []
        self.agent_selection: str = self.possible_agents[0]
        self._backend = backend or NodeIpcBackend()
        self._obs_space = build_rich_obs_space()
        self._act_space = spaces.Discrete(NUM_RICH_ACTIONS)
        self._obs_by_agent: dict[str, dict[str, NDArray[Any]]] = {}
        self.rewards: dict[str, float] = {}
        self.terminations: dict[str, bool] = {}
        self.truncations: dict[str, bool] = {}
        self.infos: dict[str, dict[str, Any]] = {}

    def observation_space(self, agent: str) -> spaces.Dict:
        _ = agent
        return self._obs_space

    def action_space(self, agent: str) -> spaces.Discrete:
        _ = agent
        return self._act_space

    def reset(self, seed: int = 0) -> None:
        self.agents = list(self.possible_agents)
        resp = self._backend.rpc_raw(
            {
                "cmd": "reset",
                "seed": int(seed),
                "mode": self._mode.model_dump(),
                "controlled_seats": list(self._seats),
            }
        )
        active = f"seat_{int(resp.get('active_seat', self._seats[0]))}"
        self.agent_selection = active if active in self.agents else self.agents[0]
        obs = _pack_tensors(resp["tensors"], resp["rich_action_mask"])
        for a in self.agents:
            self._obs_by_agent[a] = obs
            self.rewards[a] = 0.0
            self.terminations[a] = False
            self.truncations[a] = False
            self.infos[a] = dict(resp.get("info", {}))

    def observe(self, agent: str) -> dict[str, NDArray[Any]]:
        return self._obs_by_agent[agent]

    def last(self) -> tuple[dict[str, NDArray[Any]], float, bool, bool, dict[str, Any]]:
        a = self.agent_selection
        return (
            self._obs_by_agent[a],
            self.rewards[a],
            self.terminations[a],
            self.truncations[a],
            self.infos[a],
        )

    def step(self, action: int | np.int64 | None) -> None:
        acting = self.agent_selection
        if self.terminations.get(acting, False) or action is None:
            if acting in self.agents:
                self.agents.remove(acting)
            if self.agents:
                self.agent_selection = self.agents[0]
            return

        act_id = int(action)
        if int(self._obs_by_agent[acting]["action_mask"][act_id]) == 0:
            msg = f"Illegal action {act_id} for {acting}."
            raise ValueError(msg)

        resp = self._backend.rpc_raw({"cmd": "step", "rich_action_id": act_id})
        terminated = bool(resp["terminated"])
        reward = float(resp["reward"])
        next_seat = f"seat_{int(resp.get('active_seat', self._seats[0]))}"
        obs = _pack_tensors(resp["tensors"], resp["rich_action_mask"])
        info = dict(resp.get("info", {}))

        self.rewards[acting] = reward
        self.infos[acting] = info
        if terminated:
            seat_term = info.get("seat_terminal_rewards") or {}
            for a in self.agents:
                self.terminations[a] = True
                if a != acting and a in seat_term:
                    self.rewards[a] = float(seat_term[a])
                self.infos[a] = info
                self._obs_by_agent[a] = obs
        else:
            self.agent_selection = next_seat if next_seat in self.agents else self.agents[0]
            self._obs_by_agent[self.agent_selection] = obs
            self.infos[self.agent_selection] = info

    def close(self) -> None:
        self._backend.close()
