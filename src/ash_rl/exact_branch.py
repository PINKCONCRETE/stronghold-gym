"""Private replay snapshots at exact Node decision boundaries.

Owned workers rebuild all mutable engine state from the registered seed and prefix.
The snapshot contains privileged data. Never pass it to an actor or search sampler.
"""

from __future__ import annotations

from typing import Any, Literal, Self

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel

from ash_core.shard_metadata import CONTENT_IDS, TACTICAL_ENCODING
from ash_rl.stronghold_bench import Action, DecisionPoint, _legal, _state_hash, replay


class ReplaySnapshot(BaseModel):
    format: Literal["ash.exact-prefix.v1"]
    content_id: str
    encoding: str
    point: DecisionPoint


class ExactBranch:
    def __init__(self, point: DecisionPoint) -> None:
        self._point = point.model_copy(deep=True)
        self._env = self._point.environment()
        try:
            self.obs, self.seat = replay(self._env, self._point)
        except BaseException:
            self._env.close()
            raise
        self.done = False
        self._usable = True

    def step(self, action: Action) -> tuple[NDArray[np.uint8], int, float, bool, dict[str, Any]]:
        if not self._usable or self.done or not _legal(self.obs, action):
            raise ValueError("Expected a legal action at an active decision")
        old_seat = self.seat
        # An IPC or engine failure may have advanced the worker before the exception.
        self._usable = False
        result = self._env.step(*action)
        self.obs, self.seat, _, self.done, info = result
        if not info["exec_ok"]:
            raise ValueError(f"Engine rejected action: {info['exec_error']}")
        self._point.prefix.append((old_seat, *action))
        self._usable = True
        return result

    def save_state(self) -> bytes:
        if not self._usable or self.done:
            raise ValueError("Snapshots require an active decision")
        self._point.state_hash = _state_hash(self.obs, self._env.decision_state())
        return (
            ReplaySnapshot(
                format="ash.exact-prefix.v1",
                content_id=CONTENT_IDS[self._point.mode.game_version],
                encoding=TACTICAL_ENCODING,
                point=self._point,
            )
            .model_dump_json()
            .encode()
        )

    @classmethod
    def load_state(cls, snapshot: bytes) -> Self:
        saved = ReplaySnapshot.model_validate_json(snapshot)
        if saved.content_id != CONTENT_IDS.get(saved.point.mode.game_version):
            raise ValueError("Snapshot content fingerprint mismatch")
        if saved.encoding != TACTICAL_ENCODING:
            raise ValueError("Snapshot encoding mismatch")
        return cls(saved.point)

    def clone_state(self) -> Self:
        return type(self).load_state(self.save_state())

    def decision_state(self) -> dict[str, Any]:
        return self._env.decision_state()

    def close(self) -> None:
        self._usable = False
        self._env.close()
