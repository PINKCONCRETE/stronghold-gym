"""PettingZoo AEC multi-agent env & Async 4-seat League Self-Play worker pool."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from concurrent.futures import ALL_COMPLETED, FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass
from typing import Any

import numpy as np
from gymnasium import spaces
from numpy.typing import NDArray

from ash_core.actions import NUM_RICH_ACTIONS
from ash_core.config import DEFAULT_GAME_VERSION, ModeConfig
from ash_sim.backend import NodeIpcBackend
from ash_sim.rich_env import build_rich_obs_space, pack_response_obs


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
        fast_obs: bool = False,
        binary_obs: bool | None = None,
    ) -> None:
        self._mode = mode or ModeConfig()
        self._seats = tuple(controlled_seats)
        self._fast_obs = fast_obs
        self._binary_obs = bool(fast_obs) if binary_obs is None else bool(binary_obs)
        self.possible_agents: list[str] = [f"seat_{s}" for s in self._seats]
        self.agents: list[str] = []
        self.agent_selection: str = self.possible_agents[0]
        self._backend = backend or NodeIpcBackend(game_version=self._mode.game_version)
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
                "loadout": self._mode.resolved_loadout(),
                "diy": self._mode.resolved_diy(),
                "controlled_seats": list(self._seats),
                "fast_obs": self._fast_obs,
                "binary_obs": self._binary_obs,
            }
        )
        active = f"seat_{int(resp.get('active_seat', self._seats[0]))}"
        self.agent_selection = active if active in self.agents else self.agents[0]
        obs = pack_response_obs(resp)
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
        obs = pack_response_obs(resp)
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
            self._obs_by_agent[acting] = self._obs_by_agent[acting]
            self.infos[self.agent_selection] = info

    def close(self) -> None:
        self._backend.close()


@dataclass(frozen=True)
class SelfPlayMatchSpec:
    """Per-episode matchup assignment for a 4-seat League Self-Play worker."""

    matchup_kind: str  # "selfplay" | "league" | "bot"
    mode_label: str
    mode: ModeConfig
    controlled_seats: tuple[int, ...]
    seat_roles: dict[int, str]  # seat -> "learner" | "snap:<idx>"


@dataclass(frozen=True)
class SelfPlayStepResult:
    """Async turn completion returned by one Node.js self-play worker."""

    env_idx: int
    acting_seat: int
    acting_role: str
    next_seat: int
    next_role: str
    next_obs: dict[str, NDArray[Any]]
    reward: float
    coop_reward: float
    comp_reward: float
    terminated: bool
    info: dict[str, Any]
    match_spec: SelfPlayMatchSpec
    prev_match_spec: SelfPlayMatchSpec


class AsyncSelfPlayVecEnv:
    """Asynchronous ready-queue pool of 1..4-seat Node.js workers for Phase 2 League Self-Play.

    Eliminates lockstep battle stragglers while dynamically resampling each finished episode's
    matchup (pure 4-seat self-play, historical League snapshot mix, or built-in bot anchor).
    """

    def __init__(
        self,
        num_envs: int,
        spec_factory: Callable[[int, int], SelfPlayMatchSpec],
        *,
        game_version: str = DEFAULT_GAME_VERSION,
        base_seed: int = 1,
        fast_obs: bool = True,
        binary_obs: bool | None = None,
        coalesce_timeout_s: float = 0.0015,
    ) -> None:
        if num_envs < 1:
            msg = "num_envs must be >= 1"
            raise ValueError(msg)
        self.num_envs = num_envs
        self._spec_factory = spec_factory
        self._base_seed = base_seed
        self._episode_counter = 0
        self._fast_obs = fast_obs
        self._binary_obs = bool(fast_obs) if binary_obs is None else bool(binary_obs)
        self._coalesce_timeout_s = max(0.0, float(coalesce_timeout_s))
        self._backends = [NodeIpcBackend(game_version=game_version) for _ in range(num_envs)]
        self._specs: list[SelfPlayMatchSpec | None] = [None for _ in range(num_envs)]
        self._active_seat: list[int] = [0 for _ in range(num_envs)]
        self._last_mask: list[NDArray[np.int8]] = [
            np.zeros(NUM_RICH_ACTIONS, dtype=np.int8) for _ in range(num_envs)
        ]
        self._pool = ThreadPoolExecutor(max_workers=num_envs)
        self._pending: dict[Future[SelfPlayStepResult], int] = {}

    @property
    def pending_count(self) -> int:
        return len(self._pending)

    def _next_seed(self) -> int:
        seed = self._base_seed + self._episode_counter
        self._episode_counter += 1
        return seed

    def _reset_worker(
        self, idx: int, seed: int
    ) -> tuple[int, int, str, dict[str, NDArray[Any]], dict[str, Any], SelfPlayMatchSpec]:
        spec = self._spec_factory(idx, seed)
        self._specs[idx] = spec
        resp = self._backends[idx].rpc_raw(
            {
                "cmd": "reset",
                "seed": seed,
                "mode": spec.mode.model_dump(),
                "loadout": spec.mode.resolved_loadout(),
                "diy": spec.mode.resolved_diy(),
                "controlled_seats": list(spec.controlled_seats),
                "fast_obs": self._fast_obs,
                "binary_obs": self._binary_obs,
            }
        )
        obs = pack_response_obs(resp)
        active_seat = int(resp.get("active_seat", spec.controlled_seats[0]))
        self._active_seat[idx] = active_seat
        self._last_mask[idx] = obs["action_mask"]
        role = spec.seat_roles.get(active_seat, "learner")
        info = dict(resp.get("info", {}))
        info["matchup_kind"] = spec.matchup_kind
        info["env_label"] = spec.mode_label
        return idx, active_seat, role, obs, info, spec

    def reset_all(
        self,
    ) -> list[tuple[int, int, str, dict[str, NDArray[Any]], dict[str, Any], SelfPlayMatchSpec]]:
        """Reset all workers in parallel with freshly sampled League matchups."""
        if self._pending:
            wait(self._pending.keys(), return_when=ALL_COMPLETED)
            self._pending.clear()
        seeds = [self._next_seed() for _ in range(self.num_envs)]
        return list(self._pool.map(lambda p: self._reset_worker(p[0], p[1]), enumerate(seeds)))

    def _step_one(self, idx: int, act: int) -> SelfPlayStepResult:
        prev_spec = self._specs[idx]
        assert prev_spec is not None
        acting_seat = self._active_seat[idx]
        acting_role = prev_spec.seat_roles.get(acting_seat, "learner")
        if int(self._last_mask[idx][act]) == 0:
            msg = f"Illegal action {act} on worker {idx} seat {acting_seat}."
            raise ValueError(msg)

        resp = self._backends[idx].rpc_raw({"cmd": "step", "rich_action_id": act})
        terminated = bool(resp["terminated"])
        reward = float(resp["reward"])
        info = dict(resp.get("info", {}))
        coop_r = float(info.get("coop_reward", reward))
        comp_r = float(info.get("comp_reward", 0.0))
        info["matchup_kind"] = prev_spec.matchup_kind
        info["env_label"] = prev_spec.mode_label

        if terminated:
            final_info = dict(info)
            _, next_seat, next_role, new_obs, reset_info, new_spec = self._reset_worker(
                idx, self._next_seed()
            )
            reset_info["final_info"] = final_info
            return SelfPlayStepResult(
                env_idx=idx,
                acting_seat=acting_seat,
                acting_role=acting_role,
                next_seat=next_seat,
                next_role=next_role,
                next_obs=new_obs,
                reward=reward,
                coop_reward=coop_r,
                comp_reward=comp_r,
                terminated=True,
                info=reset_info,
                match_spec=new_spec,
                prev_match_spec=prev_spec,
            )

        obs = pack_response_obs(resp)
        next_seat = int(resp.get("active_seat", prev_spec.controlled_seats[0]))
        self._active_seat[idx] = next_seat
        self._last_mask[idx] = obs["action_mask"]
        next_role = prev_spec.seat_roles.get(next_seat, "learner")
        return SelfPlayStepResult(
            env_idx=idx,
            acting_seat=acting_seat,
            acting_role=acting_role,
            next_seat=next_seat,
            next_role=next_role,
            next_obs=obs,
            reward=reward,
            coop_reward=coop_r,
            comp_reward=comp_r,
            terminated=False,
            info=info,
            match_spec=prev_spec,
            prev_match_spec=prev_spec,
        )

    def submit_actions(
        self,
        env_indices: Sequence[int],
        actions: Sequence[int] | NDArray[np.int64],
    ) -> None:
        for env_idx, act in zip(env_indices, actions, strict=True):
            fut = self._pool.submit(self._step_one, int(env_idx), int(act))
            self._pending[fut] = int(env_idx)

    def recv_ready(
        self,
        *,
        target_batch: int = 1,
        wait_all: bool = False,
    ) -> list[SelfPlayStepResult]:
        if not self._pending:
            return []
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

        results: list[SelfPlayStepResult] = []
        for fut in done_futs:
            self._pending.pop(fut, None)
            results.append(fut.result())
        results.sort(key=lambda r: r.env_idx)
        return results

    def close(self) -> None:
        if self._pending:
            wait(self._pending.keys(), return_when=ALL_COMPLETED)
            self._pending.clear()
        for backend in self._backends:
            backend.close()
        self._pool.shutdown(wait=True)
