"""v4 End-to-End Tactical Environment, Coalesced GPU Surrogate Server & Dyna Audit Pool.

Drives ``tactical_bridge.mjs`` workers with zero ``bot.js`` assistance at combat start,
coalesces ``need_surrogate`` requests across 32-64 Node workers into batched GPU BF16
``BattleSurrogateNet`` inference (0-tick settlement on 80% normal rounds), and collects
real ``Battle.js`` audit samples (20% normal rounds + 100% Boss rounds) for online Dyna
fine-tuning to prevent reward hacking.
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import shutil
import subprocess
import threading
from collections import deque
from collections.abc import Callable, Sequence
from concurrent.futures import ALL_COMPLETED, FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np
from numpy.typing import NDArray

from ash_core.config import DEFAULT_GAME_VERSION, ModeConfig, TeammateVisibility
from ash_core.surrogate_schema import (
    SURROGATE_BIN_BYTES,
    SURROGATE_META_DIM,
    SURROGATE_TARGET_DIM,
)
from ash_core.tactical_schema import TACTICAL_BIN_BYTES


def tactical_mode(mode: ModeConfig) -> ModeConfig:
    if "teammate_visibility" in mode.model_fields_set:
        return mode
    return mode.model_copy(update={"teammate_visibility": TeammateVisibility.VISIBLE})


class SurrogatePredictor(Protocol):
    """Headless structural interface for Dyna Battle Surrogate predictors."""

    def predict(self, raw_batch: NDArray[np.uint8]) -> list[dict[str, float]]: ...


class TacticalWorkerDisconnectedError(RuntimeError):
    """The exact state of the current match was lost in transport."""


class TacticalNodeBackend:
    """Dedicated Node.js IPC client for ``tactical_bridge.mjs`` (v4 zero-crutch)."""

    def __init__(
        self,
        *,
        node_bin: str | None = None,
        game_version: str = DEFAULT_GAME_VERSION,
    ) -> None:
        self._node_bin = node_bin or shutil.which("node") or "node"
        self._game_version = game_version
        self._script = Path(__file__).resolve().parent / "node_worker" / "tactical_bridge.mjs"
        self._proc: subprocess.Popen[bytes] | None = None

    def _ensure_started(self, *, continuing_match: bool = False) -> subprocess.Popen[bytes]:
        if self._proc is not None and self._proc.poll() is None:
            return self._proc
        if continuing_match:
            raise TacticalWorkerDisconnectedError("Tactical worker exited during a match")
        env = os.environ.copy()
        env["ASH_GAME_VERSION"] = self._game_version
        self._proc = subprocess.Popen(
            [self._node_bin, str(self._script)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=65536,
            env=env,
        )
        return self._proc

    @staticmethod
    def _read_exact(stream: io.BufferedReader, n_bytes: int) -> bytearray:
        buf = bytearray(n_bytes)
        view = memoryview(buf)
        got = 0
        while got < n_bytes:
            chunk = stream.read(n_bytes - got)
            if not chunk:
                msg = f"Unexpected EOF reading tactical binary IPC ({got}/{n_bytes} bytes)."
                raise TacticalWorkerDisconnectedError(msg)
            end = got + len(chunk)
            view[got:end] = chunk
            got = end
        return buf

    def rpc_raw(self, payload: dict[str, Any]) -> dict[str, Any]:
        # Upstream binds kits and sim data at import time, once per Node process.
        game_version = payload.get("mode", {}).get("game_version", self._game_version)
        if game_version != self._game_version:
            self.close()
            self._game_version = game_version
        proc = self._ensure_started(continuing_match=payload.get("cmd") == "step")
        assert proc.stdin is not None
        assert proc.stdout is not None
        encoded = (json.dumps(payload, separators=(",", ":")) + "\n").encode("utf-8")
        proc.stdin.write(encoded)
        proc.stdin.flush()
        raw_line = proc.stdout.readline()
        if not raw_line:
            stderr_text = (
                proc.stderr.read().decode("utf-8", errors="replace")
                if proc.stderr is not None
                else ""
            )
            msg = f"Tactical Node worker exited unexpectedly. stderr={stderr_text.strip()}"
            raise TacticalWorkerDisconnectedError(msg)
        resp: dict[str, Any] = json.loads(raw_line)
        if "error" in resp:
            msg = f"Tactical Node worker error: {resp['error']}"
            raise RuntimeError(msg)
        bin_bytes = resp.get("bin_obs_bytes")
        if bin_bytes is not None and int(bin_bytes) > 0:
            resp["obs_bin"] = self._read_exact(proc.stdout, int(bin_bytes))  # type: ignore[arg-type]
        return resp

    def close(self) -> None:
        if self._proc is None:
            return
        if self._proc.poll() is None:
            with contextlib.suppress(Exception):
                assert self._proc.stdin is not None
                self._proc.stdin.write(b'{"cmd":"close"}\n')
                self._proc.stdin.flush()
                self._proc.wait(timeout=3.0)
        if self._proc.poll() is None:
            self._proc.kill()
            self._proc.wait(timeout=3.0)
        self._proc = None


class OnlineAuditBuffer:
    """Thread-safe ring buffer of real ``Battle.js`` audit samples for online Dyna fine-tuning."""

    def __init__(self, max_samples: int = 32_768) -> None:
        self._lock = threading.Lock()
        self._obs: deque[NDArray[np.uint8]] = deque(maxlen=max_samples)
        self._tgt: deque[NDArray[np.float32]] = deque(maxlen=max_samples)
        self._meta: deque[NDArray[np.int32]] = deque(maxlen=max_samples)
        self.total_added = 0

    def add_batch(
        self,
        obs_bin: NDArray[np.uint8],
        targets: NDArray[np.float32],
        meta: NDArray[np.int32],
    ) -> None:
        n = int(obs_bin.shape[0])
        if n <= 0:
            return
        with self._lock:
            for i in range(n):
                self._obs.append(obs_bin[i].copy())
                self._tgt.append(targets[i].copy())
                self._meta.append(meta[i].copy())
            self.total_added += n

    def __len__(self) -> int:
        with self._lock:
            return len(self._obs)

    def sample(
        self, batch_size: int, rng: np.random.Generator
    ) -> tuple[NDArray[np.uint8], NDArray[np.float32], NDArray[np.int32]] | None:
        with self._lock:
            n = len(self._obs)
            if n < batch_size:
                return None
            idx = rng.choice(n, size=batch_size, replace=False)
            obs = np.stack([self._obs[int(i)] for i in idx], axis=0)
            tgt = np.stack([self._tgt[int(i)] for i in idx], axis=0)
            meta = np.stack([self._meta[int(i)] for i in idx], axis=0)
            return obs, tgt, meta


def _split_obs_and_audit(
    resp: dict[str, Any],
    audit_buffer: OnlineAuditBuffer | None,
) -> NDArray[np.uint8]:
    """Separate main 20,303-byte tactical obs from optional trailing real-battle audit samples."""
    raw = np.frombuffer(resp["obs_bin"], dtype=np.uint8)
    obs_bytes = int(resp.get("obs_bytes", TACTICAL_BIN_BYTES))
    obs_u8 = np.array(raw[:obs_bytes], dtype=np.uint8, copy=True)
    audit_cnt = int(resp.get("audit_count", 0))
    if audit_cnt > 0 and audit_buffer is not None:
        expected = audit_cnt * SURROGATE_BIN_BYTES
        audit_raw = np.array(raw[obs_bytes : obs_bytes + expected], dtype=np.uint8, copy=True)
        if audit_raw.size == expected:
            audit_obs = audit_raw.reshape(audit_cnt, SURROGATE_BIN_BYTES)
            audit_tgt = np.asarray(resp["audit_targets"], dtype=np.float32).reshape(
                audit_cnt, SURROGATE_TARGET_DIM
            )
            audit_meta = np.asarray(resp["audit_meta"], dtype=np.int32).reshape(
                audit_cnt, SURROGATE_META_DIM
            )
            audit_buffer.add_batch(audit_obs, audit_tgt, audit_meta)
    return obs_u8


def _resolve_surrogate_pauses(
    backend: TacticalNodeBackend,
    resp: dict[str, Any],
    surrogate_server: SurrogatePredictor | None,
) -> dict[str, Any]:
    """Handle any ``need_surrogate`` pauses transparently until a decision or terminal state."""
    while resp.get("status") == "need_surrogate":
        if surrogate_server is None:
            msg = "Node worker requested surrogate eval, but surrogate_server is None."
            raise RuntimeError(msg)
        cnt = int(resp["count"])
        raw = np.frombuffer(resp["obs_bin"], dtype=np.uint8).reshape(cnt, SURROGATE_BIN_BYTES)
        preds = surrogate_server.predict(raw)
        resp = backend.rpc_raw({"cmd": "surrogate_results", "results": preds})
    return resp


class StrongholdTacticalEnv:
    """Single-worker v4 Tactical Env (supports 1-seat or 4-seat eval & Dyna surrogate)."""

    def __init__(
        self,
        mode: ModeConfig | None = None,
        *,
        controlled_seats: Sequence[int] = (0,),
        surrogate_server: SurrogatePredictor | None = None,
        surrogate_prob: float = 0.0,
        collect_audit: bool = False,
        audit_buffer: OnlineAuditBuffer | None = None,
        bot_rehearsal: int = 0,
        band_explore_prob: float = 0.0,
        band_explore_k: int = 6,
        wait_full_match: bool = False,
        start_round: int | None = None,
        endgame_sandbox: bool = False,
        exact_engine: bool = False,
        training_worker: bool = False,
    ) -> None:
        self._mode = tactical_mode(mode or ModeConfig())
        self._seats = tuple(controlled_seats)
        self._surrogate_server = surrogate_server
        self._surrogate_prob = surrogate_prob if surrogate_server is not None else 0.0
        self._collect_audit = bool(collect_audit or audit_buffer is not None)
        self._audit_buffer = audit_buffer
        self._bot_rehearsal = bot_rehearsal
        self._band_explore_prob = band_explore_prob
        self._band_explore_k = band_explore_k
        self._training_worker = training_worker
        self._exact_engine = exact_engine
        if exact_engine and (self._surrogate_prob or self._collect_audit):
            raise ValueError("Exact evaluation requires native battle settlement.")
        self._wait_full_match = wait_full_match
        self._start_round = max(
            1, start_round if start_round is not None else (11 if endgame_sandbox else 1)
        )
        self._backend = TacticalNodeBackend(game_version=self._mode.game_version)

    def reset(self, seed: int = 0) -> tuple[NDArray[np.uint8], int, dict[str, Any]]:
        mode_dict = self._mode.model_dump()
        mode_dict["band_explore_prob"] = self._band_explore_prob
        mode_dict["band_explore_k"] = self._band_explore_k
        resp = self._backend.rpc_raw(
            {
                "cmd": "reset",
                "seed": int(seed),
                "mode": mode_dict,
                "loadout": self._mode.resolved_loadout(),
                "diy": self._mode.resolved_diy(),
                "controlled_seats": list(self._seats),
                "surrogate_prob": self._surrogate_prob,
                "collect_audit": self._collect_audit,
                "bot_rehearsal": self._bot_rehearsal,
                "exact_engine": self._exact_engine,
                "training_worker": self._training_worker,
                "wait_full_match": self._wait_full_match,
                "start_round": self._start_round,
            }
        )
        obs = _split_obs_and_audit(resp, self._audit_buffer)
        return obs, int(resp.get("active_seat", 0)), dict(resp.get("info", {}))

    def step(
        self,
        primary: int,
        arg_slot: int = 0,
        arg_dir: int = 0,
    ) -> tuple[NDArray[np.uint8], int, float, bool, dict[str, Any]]:
        resp = self._backend.rpc_raw(
            {
                "cmd": "step",
                "primary": int(primary),
                "arg_slot": int(arg_slot),
                "arg_dir": int(arg_dir),
            }
        )
        resp = _resolve_surrogate_pauses(self._backend, resp, self._surrogate_server)
        obs = _split_obs_and_audit(resp, self._audit_buffer)
        return (
            obs,
            int(resp.get("active_seat", 0)),
            float(resp["reward"]),
            bool(resp["terminated"]),
            dict(resp.get("info", {})),
        )

    def decision_state(self) -> dict[str, Any]:
        """Read the exact match digest and scoring views at a decision boundary."""
        return self._backend.rpc_raw({"cmd": "decision_state"})

    def close(self) -> None:
        self._backend.close()


@dataclass(frozen=True)
class TacticalMatchSpec:
    """Episode configuration returned by ``spec_factory`` for each async tactical worker."""

    mode_label: str
    mode: ModeConfig
    controlled_seats: tuple[int, ...]
    surrogate_prob: float
    bot_rehearsal: int
    band_explore_prob: float
    start_round: int = 1


@dataclass(frozen=True)
class TacticalStepResult:
    """Async turn completion returned by one v4 tactical Node worker."""

    env_idx: int
    acting_seat: int
    next_seat: int
    next_obs_u8: NDArray[np.uint8]
    reward: float
    coop_reward: float
    comp_reward: float
    terminated: bool
    info: dict[str, Any]
    prev_spec: TacticalMatchSpec
    next_spec: TacticalMatchSpec


class AsyncTacticalVecEnv:
    """High-throughput async ready-queue pool of N v4 Tactical Node workers + GPU Surrogate."""

    def __init__(
        self,
        num_envs: int,
        spec_factory: Callable[[int, int], TacticalMatchSpec],
        *,
        game_version: str = DEFAULT_GAME_VERSION,
        base_seed: int = 1,
        surrogate_server: SurrogatePredictor | None = None,
        audit_buffer: OnlineAuditBuffer | None = None,
        coalesce_timeout_s: float = 0.001,
    ) -> None:
        self.num_envs = max(1, num_envs)
        self._spec_factory = spec_factory
        self._base_seed = base_seed
        self._episode_counter = 0
        self._surrogate_server = surrogate_server
        self._audit_buffer = audit_buffer
        self._coalesce_timeout_s = max(0.0, float(coalesce_timeout_s))
        self._backends = [
            TacticalNodeBackend(game_version=game_version) for _ in range(self.num_envs)
        ]
        self._specs: list[TacticalMatchSpec | None] = [None for _ in range(self.num_envs)]
        self._active_seat: list[int] = [0 for _ in range(self.num_envs)]
        self._pool = ThreadPoolExecutor(max_workers=self.num_envs)
        self._pending: dict[Future[TacticalStepResult], int] = {}

    @property
    def pending_count(self) -> int:
        return len(self._pending)

    def _next_seed(self) -> int:
        s = self._base_seed + self._episode_counter
        self._episode_counter += 1
        return s

    def _reset_worker(
        self, idx: int, seed: int
    ) -> tuple[int, int, NDArray[np.uint8], dict[str, Any], TacticalMatchSpec]:
        spec = self._spec_factory(idx, seed)
        self._specs[idx] = spec
        mode_dict = tactical_mode(spec.mode).model_dump()
        mode_dict["band_explore_prob"] = spec.band_explore_prob
        mode_dict["band_explore_k"] = 6
        s_prob = spec.surrogate_prob if self._surrogate_server is not None else 0.0
        resp = self._backends[idx].rpc_raw(
            {
                "cmd": "reset",
                "seed": seed,
                "mode": mode_dict,
                "loadout": spec.mode.resolved_loadout(),
                "diy": spec.mode.resolved_diy(),
                "controlled_seats": list(spec.controlled_seats),
                "surrogate_prob": s_prob,
                "collect_audit": self._audit_buffer is not None,
                "training_worker": True,
                "bot_rehearsal": spec.bot_rehearsal,
                "start_round": spec.start_round,
            }
        )
        obs = _split_obs_and_audit(resp, self._audit_buffer)
        seat = int(resp.get("active_seat", spec.controlled_seats[0]))
        self._active_seat[idx] = seat
        info = dict(resp.get("info", {}))
        info["env_label"] = spec.mode_label
        return idx, seat, obs, info, spec

    def reset_all(
        self,
    ) -> list[tuple[int, int, NDArray[np.uint8], dict[str, Any], TacticalMatchSpec]]:
        if self._pending:
            wait(self._pending.keys(), return_when=ALL_COMPLETED)
            self._pending.clear()
        seeds = [self._next_seed() for _ in range(self.num_envs)]
        return list(self._pool.map(lambda p: self._reset_worker(p[0], p[1]), enumerate(seeds)))

    def _step_one(self, idx: int, primary: int, arg_slot: int, arg_dir: int) -> TacticalStepResult:
        prev_spec = self._specs[idx]
        assert prev_spec is not None
        acting_seat = self._active_seat[idx]
        resp = self._backends[idx].rpc_raw(
            {
                "cmd": "step",
                "primary": primary,
                "arg_slot": arg_slot,
                "arg_dir": arg_dir,
            }
        )
        resp = _resolve_surrogate_pauses(self._backends[idx], resp, self._surrogate_server)
        obs = _split_obs_and_audit(resp, self._audit_buffer)
        terminated = bool(resp["terminated"])
        reward = float(resp["reward"])
        info = dict(resp.get("info", {}))
        coop_r = float(info.get("coop_reward", reward))
        comp_r = float(info.get("comp_reward", 0.0))
        info["env_label"] = prev_spec.mode_label

        if terminated:
            final_info = dict(info)
            _, next_seat, new_obs, reset_info, new_spec = self._reset_worker(idx, self._next_seed())
            reset_info["final_info"] = final_info
            return TacticalStepResult(
                env_idx=idx,
                acting_seat=acting_seat,
                next_seat=next_seat,
                next_obs_u8=new_obs,
                reward=reward,
                coop_reward=coop_r,
                comp_reward=comp_r,
                terminated=True,
                info=reset_info,
                prev_spec=prev_spec,
                next_spec=new_spec,
            )

        next_seat = int(resp.get("active_seat", prev_spec.controlled_seats[0]))
        self._active_seat[idx] = next_seat
        return TacticalStepResult(
            env_idx=idx,
            acting_seat=acting_seat,
            next_seat=next_seat,
            next_obs_u8=obs,
            reward=reward,
            coop_reward=coop_r,
            comp_reward=comp_r,
            terminated=False,
            info=info,
            prev_spec=prev_spec,
            next_spec=prev_spec,
        )

    def submit_actions(
        self,
        env_indices: Sequence[int],
        actions_3: NDArray[np.int64],
    ) -> None:
        for pos, env_idx in enumerate(env_indices):
            a = actions_3[pos]
            fut = self._pool.submit(self._step_one, int(env_idx), int(a[0]), int(a[1]), int(a[2]))
            self._pending[fut] = int(env_idx)

    def recv_ready(
        self,
        *,
        target_batch: int = 1,
        wait_all: bool = False,
    ) -> list[TacticalStepResult]:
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

        results: list[TacticalStepResult] = []
        for fut in done_futs:
            self._pending.pop(fut, None)
            results.append(fut.result())
        results.sort(key=lambda r: r.env_idx)
        return results

    def close(self) -> None:
        if self._pending:
            wait(self._pending.keys(), return_when=ALL_COMPLETED)
            self._pending.clear()
        for b in self._backends:
            b.close()
        self._pool.shutdown(wait=True)
