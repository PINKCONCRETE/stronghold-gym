"""Bounded, asynchronous CUDA inference for fixed-size groups of tactical environments."""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from time import perf_counter
from typing import Any, Literal

import numpy as np
import torch
from numpy.typing import NDArray

from ash_core import tactical_schema as tac
from ash_rl.competitive_rollout import PackedGraphInference
from ash_rl.tactical_model import StrongholdTacticalPolicy, greedy_scores
from ash_rl.token_plan import CHOICES, FIXED, MASK_WIDTH, TOKENS, plan_tokens
from ash_sim.tactical_env import AsyncTacticalVecEnv, TacticalStepResult


@dataclass
class _Slot:
    inputs: torch.Tensor
    outputs: torch.Tensor
    done: torch.cuda.Event
    indices: torch.Tensor | None = None


def _all_visible(raw: NDArray[np.uint8], limit: int) -> bool:
    # Called only after plan_tokens succeeded. It retains all visible keys,
    # so equality rules out both padding and any masked pointer queries.
    begin = tac.TACTICAL_I8_BYTE_OFF
    valid = raw[:, begin : begin + MASK_WIDTH].view(np.int8) > 0
    return bool((np.count_nonzero(valid, axis=1) == limit - FIXED).all())


def _needs_equipment(raw: NDArray[np.uint8]) -> bool:
    # _compact_mode already ruled out rows with empty primary masks, where
    # the policy falls back to allowing every action.
    start = tac.TACTICAL_I8_BYTE_OFF + MASK_WIDTH
    primary = raw[:, start : start + tac.TACTICAL_NUM_PRIMARY]
    return bool(
        primary[:, tac.TACTICAL_DESTROY_EQUIP_BASE : tac.TACTICAL_USE_COMMAND].any()
        or primary[:, tac.TACTICAL_EQUIP_BASE : tac.TACTICAL_PLACE_BASE].any()
    )


def _compact_mode(raw: NDArray[np.uint8]) -> str:
    # An empty primary mask is a special case. The policy enables *all*
    # actions for that row, including masked pointer queries.
    choices = tac.TACTICAL_I8_BYTE_OFF + CHOICES
    primary = tac.TACTICAL_I8_BYTE_OFF + MASK_WIDTH
    mask = raw[:, primary : primary + tac.TACTICAL_NUM_PRIMARY].view(np.int8)
    if (mask.max(axis=1) <= 0).any():
        return "full"
    if not mask[:, : tac.TACTICAL_PICK_OPTION_BASE].any():
        return "draft"
    if (
        not mask[:, tac.TACTICAL_PICK_OPTION_BASE :].any()
        and not raw[:, choices : choices + tac.TACTICAL_NUM_CHOICES].any()
    ):
        return "compact"
    return "full"


def can_skip_choices(raw: NDArray[np.uint8]) -> bool:
    return _compact_mode(raw) == "compact"


class PipelinedInference:
    """Queue two batches on one CUDA stream. Receive owned actions and scores in FIFO order."""

    def __init__(
        self,
        actor: StrongholdTacticalPolicy,
        batch: int,
        *,
        precision: Literal["fp32", "bf16", "fp16"] = "fp32",
        compact: bool = False,
        deterministic: bool = True,
        token_limit: int | None = None,
        draft_limit: int | None = None,
        fused_cuda: bool = False,
    ) -> None:
        self.device = next(actor.parameters()).device
        if self.device.type != "cuda" or actor.training or batch < 1:
            raise ValueError(
                "Pipelined inference requires an evaluation model on CUDA and a positive batch"
            )
        if draft_limit is not None and not (compact and deterministic and token_limit is not None):
            raise ValueError("A separate draft width requires deterministic indexed compaction")
        if (compact or token_limit is not None) and actor.num_experts > 1:
            raise ValueError("Compaction requires dense feedforward blocks")
        if any(v is not None and not FIXED <= v < TOKENS for v in (token_limit, draft_limit)):
            raise ValueError("Encoder width cannot omit the global or tile tokens")
        if precision not in ("fp16", "bf16", "fp32"):
            raise ValueError("Unknown inference precision")
        if fused_cuda:
            if precision != "fp16" or not deterministic:
                raise ValueError("Fused CUDA is only available for deterministic FP16")
            from ash_rl.fused_inference import frozen_fp16

            actor = frozen_fp16(actor)
        self.actor = actor
        self.batch = batch
        self.precision = precision
        self.compact = compact
        self.deterministic = deterministic
        self.decoder = PackedGraphInference(actor, precision == "bf16")
        self.stream = torch.cuda.Stream(device=self.device)  # type: ignore[no-untyped-call]
        width = (tac.TACTICAL_BIN_BYTES + 3) // 4 * 4
        self.wire = torch.empty((batch, width), dtype=torch.uint8, device=self.device)
        self.token_limit = token_limit
        self.draft_limit = draft_limit if draft_limit is not None else token_limit
        capacity = max(token_limit or 0, draft_limit or 0)
        self.indices = (
            torch.empty((batch, capacity), dtype=torch.int64, device=self.device)
            if capacity
            else None
        )
        self.graphs: dict[str, tuple[Any, torch.Tensor]] = {}
        self.graph_batches: dict[str, int] = {}
        self._free = deque(
            _Slot(
                torch.zeros((batch, width), dtype=torch.uint8, pin_memory=True),
                torch.empty((batch, 6), dtype=torch.float32, pin_memory=True),
                torch.cuda.Event(),  # type: ignore[no-untyped-call]
                torch.zeros((batch, capacity), dtype=torch.int64, pin_memory=True)
                if capacity
                else None,
            )
            for _ in range(2)
        )
        self._pending: deque[_Slot] = deque()

    def _forward(self, mode: str) -> torch.Tensor:
        obs = self.decoder.decode(self.wire)
        omit_equipment = mode.endswith("_no_equip")
        mode = mode.removesuffix("_no_equip")
        all_visible = mode.endswith("_visible")
        mode = mode.removesuffix("_visible")
        if mode.startswith("indexed"):
            assert self.indices is not None
            limit = self.draft_limit if mode == "indexed_draft" else self.token_limit
            obs["encoder_indices"] = self.indices[:, :limit]
            mode = mode.removeprefix("indexed_")
        elif mode == "compact" and not self.deterministic:
            start = FIXED + CHOICES
            end = start + tac.TACTICAL_NUM_CHOICES
            indices = torch.arange(TOKENS, device=self.device)
            obs["encoder_indices"] = torch.cat((indices[:start], indices[end:])).expand(
                self.batch, -1
            )
        if self.deterministic:
            actions, logp, survival, share = greedy_scores(
                self.actor,
                obs,
                mode=mode,
                all_visible=all_visible,
                omit_equipment=omit_equipment,
            )
        else:
            actions, logp, _, survival, share, _, _ = self.actor(obs)
        scores = torch.stack((logp, survival, share), dim=1).float()
        return torch.cat((actions.float(), scores), dim=1)

    def _capture(self, mode: str) -> None:
        dtype = torch.float16 if self.precision == "fp16" else torch.bfloat16
        with torch.autocast(
            "cuda", dtype=dtype, enabled=self.precision != "fp32", cache_enabled=False
        ):
            with torch.random.fork_rng(devices=[self.device]):
                self._forward(mode)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=self.stream):
                output = self._forward(mode)
        self.graphs[mode] = (graph, output)

    @property
    def pending(self) -> int:
        return len(self._pending)

    @torch.inference_mode()
    def submit(self, frames: Sequence[NDArray[np.uint8]]) -> None:
        if not self._free:
            raise RuntimeError("Collect a pending batch before submitting a third")
        if len(frames) != self.batch:
            raise ValueError("Wrong number of input frames")
        slot = self._free[0]
        raw = slot.inputs.numpy()[:, : tac.TACTICAL_BIN_BYTES]
        np.stack(frames, out=raw, casting="no")
        mode = _compact_mode(raw) if self.compact else "full"
        if mode == "draft" and not self.deterministic:
            mode = "full"
        limit = self.draft_limit if mode == "draft" else self.token_limit
        if slot.indices is not None and plan_tokens(raw, slot.indices.numpy()[:, :limit]):
            mode = f"indexed_{mode}" if self.deterministic and mode != "full" else "indexed"
            if mode == "indexed_compact" and limit is not None and _all_visible(raw, limit):
                mode += "_visible"
                if not _needs_equipment(raw):
                    mode += "_no_equip"
        self.stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(self.stream):
            self.wire.copy_(slot.inputs, non_blocking=True)
            if mode.startswith("indexed"):
                assert self.indices is not None and slot.indices is not None
                self.indices.copy_(slot.indices, non_blocking=True)
            if mode not in self.graphs:
                self._capture(mode)
            graph, output = self.graphs[mode]
            graph.replay()
            slot.outputs.copy_(output, non_blocking=True)
            slot.done.record(self.stream)
        self._pending.append(self._free.popleft())
        self.graph_batches[mode] = self.graph_batches.get(mode, 0) + 1

    def receive(self) -> tuple[NDArray[np.int64], NDArray[np.float32]]:
        if not self._pending:
            raise RuntimeError("No pending inference")
        slot = self._pending[0]
        slot.done.synchronize()
        data = slot.outputs.numpy()
        actions = data[:, :3].astype(np.int64)
        scores = data[:, 3:].copy()
        self._free.append(self._pending.popleft())
        return actions, scores

    def discard_pending(self) -> None:
        self.stream.synchronize()
        self._free.extend(self._pending)
        self._pending.clear()

    def close(self) -> None:
        self.discard_pending()
        self.graphs.clear()


@dataclass
class InferenceWindow:
    actions: NDArray[np.int64]
    scores: NDArray[np.float32]
    final: list[TacticalStepResult]
    wait_s: float
    drain_s: float
    environment_wait_s: float = 0.0
    draft_unique: tuple[int, ...] = ()


def _draft_plan(
    frames: Sequence[NDArray[np.uint8]],
    width: int,
    limit: int | None,
) -> tuple[list[NDArray[np.uint8]], NDArray[np.intp]] | None:
    """Deduplicate a uniform draft step only when it saves at least one whole graph."""
    count = len(frames)
    if count <= width:
        return None
    unique: list[NDArray[np.uint8]] = []
    inverse = np.empty(count, dtype=np.intp)
    rows: dict[bytes, int] = {}
    full_rows: list[bytes] = []
    # Teammate features and entity IDs usually separate draft choices. Use
    # them only to locate a candidate and always verify the complete wire.
    ids = tac.TACTICAL_I32_BYTE_OFF
    wave = ids - 4 * tac.TACTICAL_NUM_WAVES * tac.TACTICAL_WAVE_FEAT_DIM
    team = slice(wave - 4 * tac.TACTICAL_NUM_TEAMMATES * tac.TACTICAL_TEAMMATE_FEAT_DIM, wave)
    public = slice(ids, ids + 4 * (tac.TACTICAL_NUM_GLOBAL_IDS + tac.TACTICAL_NUM_TILES))
    for i, frame in enumerate(frames):
        if frame.shape != (tac.TACTICAL_BIN_BYTES,) or frame.dtype != np.uint8:
            return None
        if not i and _compact_mode(frame[None]) != "draft":
            return None
        # Reuse an immutable wire only if it spans this entire row. Equality
        # compares every byte (including legal masks), even on a hash collision.
        # NumPy also accepts a buffer owner as .base, despite its narrower stub.
        wire: object = frame.base
        if not (isinstance(wire, bytes) and len(wire) == frame.size and frame.flags.c_contiguous):
            wire = frame.tobytes()
        index = rows.setdefault(wire[team] + wire[public], len(unique))
        if index != len(unique) and full_rows[index] != wire:
            # Keep collisions in the same dictionary, keyed by full-length bytes.
            index = rows.setdefault(wire, len(unique))
        if index == len(unique):
            full_rows.append(wire)
            unique.append(frame)
            if len(unique) > count - width:
                return None
        inverse[i] = index
    raw = np.stack(unique)
    if _compact_mode(raw) != "draft":
        return None
    if limit is not None and not plan_tokens(raw, np.empty((len(unique), limit), dtype=np.int64)):
        # A single overflow could otherwise change the selected graph for its
        # neighbours when we regroup rows. Leave the original batches intact.
        return None
    return unique, inverse


def _infer_draft(
    sampler: PipelinedInference,
    unique: list[NDArray[np.uint8]],
    inverse: NDArray[np.intp],
    actions: NDArray[np.int64],
    scores: NDArray[np.float32],
) -> float:
    # Keep the original CUDA graph shape even in the last batch. Padded
    # rows are never stepped and disappear in the indexed copy below.
    width = sampler.batch
    padded = unique + [unique[-1]] * (-len(unique) % width)
    wait_s = 0.0
    sampler.submit(padded[:width])
    for begin in range(0, len(padded), width):
        stop = begin + width
        if stop < len(padded):
            sampler.submit(padded[stop : stop + width])
        start = perf_counter()
        chosen, values = sampler.receive()
        wait_s += perf_counter() - start
        if not np.isfinite(values).all():
            raise FloatingPointError("Non-finite draft scores")
        actions[begin:stop] = chosen
        scores[begin:stop] = values
    actions[:] = actions[inverse]
    scores[:] = scores[inverse]
    return wait_s


def run_window(
    vector: AsyncTacticalVecEnv,
    sampler: PipelinedInference,
    initial: Sequence[NDArray[np.uint8]],
    horizon: int,
    *,
    overlap_preparation: bool = False,
    coalesce_drafts: bool = False,
) -> InferenceWindow:
    """Advance independent groups for a fixed horizon in environment order.

    With overlap_preparation, a single dispatcher owns the native pool and
    publishes each group's new frames before the actor reuses that group.
    Only deterministic sampling can reorder groups across steps.
    With coalesce_drafts, infer identical observations just once within
    each draft step and still advance every distinct environment.
    """
    count = vector.num_envs
    width = sampler.batch
    if len(initial) != count or count % width or horizon < 1:
        raise ValueError(
            "Expected one frame per environment, complete groups and a positive horizon"
        )
    if overlap_preparation and not (sampler.deterministic and vector.has_native_prep_pool):
        raise ValueError(
            "Overlapping preparation requires deterministic inference and a native pool"
        )
    if coalesce_drafts and not (
        sampler.deterministic and sampler.compact and vector.has_native_prep_pool
    ):
        raise ValueError(
            "Sharing draft inference requires deterministic compaction and a native pool"
        )
    if sampler.pending or vector.pending_count:
        raise RuntimeError("Collect outstanding work before starting a window")
    frames = list(initial)
    actions = np.empty((horizon, count, 3), dtype=np.int64)
    scores = np.empty((horizon, count, 3), dtype=np.float32)
    queued: deque[tuple[int, int]] = deque()
    wait_s = environment_wait_s = 0.0
    final: list[TacticalStepResult] = []
    # Do not use the environment's own executor. A mixed or final Ready may
    # need all of its workers to complete the fallback step.
    cpu = ThreadPoolExecutor(max_workers=1) if overlap_preparation else None
    pending: dict[int, Future[None]] = {}
    failed = False

    def advance_native(step: int, begin: int, chosen: NDArray[np.int64]) -> None:
        nonlocal failed
        # Only this single worker reads or writes failed. The failing future
        # propagates the exception on collection. Later queued actions are stale.
        if failed:
            return
        stop = begin + width
        try:
            if step + 1 == horizon:
                final.extend(vector.step_batch(range(begin, stop), chosen))
            else:
                frames[begin:stop] = vector.step_observations(range(begin, stop), chosen)
        except BaseException:
            failed = True
            raise

    def advance() -> None:
        nonlocal wait_s
        step, begin = queued.popleft()
        stop = begin + width
        start = perf_counter()
        chosen, values = sampler.receive()
        wait_s += perf_counter() - start
        if not np.isfinite(values).all():
            raise FloatingPointError(f"Non-finite scores at step {step}, group {begin}")
        actions[step, begin:stop] = chosen
        scores[step, begin:stop] = values
        if cpu is not None:
            pending[begin] = cpu.submit(advance_native, step, begin, chosen)
        elif step + 1 == horizon:
            vector.submit_actions(range(begin, stop), chosen)
        else:
            frames[begin:stop] = vector.step_observations(range(begin, stop), chosen)

    try:
        unique_counts: list[int] = []
        if coalesce_drafts:
            for step in range(horizon):
                plan = _draft_plan(frames, width, sampler.draft_limit)
                if plan is None:
                    break
                unique, inverse = plan
                unique_counts.append(len(unique))
                wait_s += _infer_draft(sampler, unique, inverse, actions[step], scores[step])
                if step + 1 == horizon:
                    start = perf_counter()
                    final = vector.step_batch(range(count), actions[step])
                    return InferenceWindow(
                        actions,
                        scores,
                        final,
                        wait_s,
                        perf_counter() - start,
                        draft_unique=tuple(unique_counts),
                    )
                frames = vector.step_observations(range(count), actions[step])
        span = count if cpu is not None else 2 * width
        for base in range(0, count, span):
            groups = range(base, min(base + span, count), width)
            for step in range(len(unique_counts), horizon):
                for begin in groups:
                    if begin in pending:
                        start = perf_counter()
                        pending.pop(begin).result()
                        environment_wait_s += perf_counter() - start
                    sampler.submit(frames[begin : begin + width])
                    queued.append((step, begin))
                    if len(queued) == 2:
                        advance()
                    if len(groups) == 1:
                        advance()
        while queued:
            advance()
        start = perf_counter()
        if cpu is None:
            final = vector.recv_ready(wait_all=True)
        else:
            for future in pending.values():
                future.result()
    except BaseException:
        sampler.discard_pending()
        raise
    finally:
        if cpu is not None:
            cpu.shutdown(wait=True, cancel_futures=True)
    return InferenceWindow(
        actions,
        scores,
        final,
        wait_s,
        perf_counter() - start,
        environment_wait_s,
        tuple(unique_counts),
    )
