"""Batched visible-policy inference over independent, complete frozen Node matches."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Iterator
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from contextlib import closing, contextmanager, nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import torch
from numpy.typing import NDArray

from ash_core import tactical_schema as tac
from ash_core.config import DEFAULT_GAME_VERSION, ModeConfig, TeammateVisibility
from ash_rl.personal_outcome import PersonalOutcome, score_terminal
from ash_rl.rollout_cache import RolloutCache
from ash_rl.run_manifest import encoding_hash
from ash_rl.tactical_eval import evaluation_mode, rule_fingerprint
from ash_rl.tactical_model import StrongholdTacticalPolicy, greedy_scores, sample_scores
from ash_sim.tactical_env import StrongholdTacticalEnv


def pinned_competitive_mode(command_actions: bool = False) -> tuple[ModeConfig, str, str]:
    mode = evaluation_mode(DEFAULT_GAME_VERSION)
    rules = rule_fingerprint(mode)
    encoding = encoding_hash()
    # f25db976 with visible command drafts and capacity-aware Ready requests.
    # Keep old rollout caches and run manifests separate.
    if rules != "d0596fe4f677219c07ac07c359d128d996f9f4a49e0e1323cd68c966645ec674":
        raise ValueError("Competitive rules differ from the pinned f25db976 Node referee")
    if encoding != "94ea3b50e39bebf975392c853c16216382c342bedc47c166a71a02622bab2499":
        raise ValueError("Competitive observations or tactical action encoding changed")
    return mode, rules, encoding_hash(True) if command_actions else encoding


@dataclass
class Trajectory:
    frames: list[NDArray[np.uint8]] = field(default_factory=list)
    actions: list[NDArray[np.int64]] = field(default_factory=list)
    logp: list[float] = field(default_factory=list)
    survival_values: list[float] = field(default_factory=list)
    share_values: list[float] = field(default_factory=list)
    legacy_survival: list[float] = field(default_factory=list)
    legacy_comp: list[float] = field(default_factory=list)
    rounds: list[int] = field(default_factory=list)
    nonforced: int = 0


@dataclass
class Game:
    seed: int
    learner_seats: tuple[int, ...]
    trajectories: dict[int, Trajectory] = field(default_factory=dict)
    outcomes: list[PersonalOutcome] = field(default_factory=list)
    decisions: int = 0
    victory: bool = False
    replay: list[tuple[int, int, int, int]] = field(default_factory=list)
    terminal_round: int = 0
    boss_round_reached: bool = False
    start_round: int = 1


class InferenceSampler(Protocol):
    def sample(
        self, raw: NDArray[np.uint8], device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]: ...


class GraphInference:
    """Replay the learner's actor with stable buffers and live parameter storage."""

    def __init__(self, actor: StrongholdTacticalPolicy, bf16: bool):
        self.actor = actor
        self.bf16 = bf16
        self.cache: dict[int, Any] = {}

    def sample(
        self, raw: NDArray[np.uint8], device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        count = len(raw)
        capacity = 1 << (count - 1).bit_length()
        if capacity != count:
            raw = np.concatenate((raw, np.repeat(raw[-1:], capacity - count, axis=0)))
        obs = tac.unpack_tactical_binary_batch(raw, device)
        if capacity not in self.cache:
            # Each graph owns its inputs. Disable autocast's parameter cache so the
            # cast from live FP32 parameters is replayed after every optimizer step.
            with (
                torch.cuda.device(device),
                torch.autocast(
                    "cuda", dtype=torch.bfloat16, enabled=self.bf16, cache_enabled=False
                ),
            ):
                stream = torch.cuda.Stream(device=device)  # type: ignore[no-untyped-call]
                stream.wait_stream(torch.cuda.current_stream(device))
                with torch.random.fork_rng(devices=[device]), torch.cuda.stream(stream):
                    self.actor(obs)
                torch.cuda.current_stream(device).wait_stream(stream)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    out = self.actor(obs)
            self.cache[capacity] = (graph, obs, out)
        graph, static, out = self.cache[capacity]
        if static is not obs:
            for key, tensor in static.items():
                tensor.copy_(obs[key])
        graph.replay()
        return out[0][:count], out[1][:count], out[3][:count], out[4][:count]


_ActorOutputs = tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]


def _pack_actor(outputs: _ActorOutputs) -> torch.Tensor:
    a, lp, vs, vd = outputs
    # All action indices are exactly representable in binary32.
    return torch.cat((a.float(), torch.stack((lp, vs, vd), dim=-1).float()), dim=1)


@dataclass
class _ActorGraph:
    graph: torch.cuda.CUDAGraph
    wire: torch.Tensor
    outputs: _ActorOutputs
    # Synchronous packed graphs own pinned input/output. Asynchronous graphs
    # keep only their device receipt here and share it in stream order.
    host: torch.Tensor | None
    receipt: torch.Tensor | None


@dataclass
class _AsyncTurn:
    result: tuple[NDArray[np.uint8], int, float, bool, dict[str, Any]]
    action: NDArray[np.int64]
    scores: list[float]


class _ActorReadback:
    """Pinned staging for one physical group, consumed by its environment workers."""

    def __init__(self, count: int) -> None:
        width = (tac.TACTICAL_BIN_BYTES + 3) // 4 * 4
        self.inputs = torch.zeros((count, width), dtype=torch.uint8, pin_memory=True)
        self.host = self.inputs.numpy()[:, : tac.TACTICAL_BIN_BYTES]
        self.output = torch.empty((count, 6), dtype=torch.float32, pin_memory=True)
        self.rows = self.output.numpy()
        self.ready = torch.cuda.Event()  # type: ignore[no-untyped-call]

    def step(self, env: StrongholdTacticalEnv, row: int) -> _AsyncTurn:
        self.ready.synchronize()
        # Own the result before the next turn recycles the staging area.
        receipt = self.rows[row]
        action = receipt[:3].astype(np.int64)
        scores = receipt[3:].tolist()
        result = env.step(int(action[0]), int(action[1]), int(action[2]))
        return _AsyncTurn(result, action, scores)


class PackedGraphInference:
    """One packed host transfer per batch. Capture only actual (unpadded) batch sizes."""

    def __init__(
        self,
        actor: StrongholdTacticalPolicy,
        bf16: bool,
        *,
        deterministic: bool = False,
        exponential: bool = False,
    ):
        if exponential and deterministic:
            raise ValueError("Exponential sampling requires stochastic inference")
        self.exponential = exponential
        self.actor = actor
        self.bf16 = bf16
        self.deterministic = deterministic
        self.cache: dict[tuple[int, str], _ActorGraph] = {}
        self._transfers: dict[int, _ActorReadback] = {}
        sample = np.zeros((1, tac.TACTICAL_BIN_BYTES), dtype=np.uint8)
        self.layout = RolloutCache(sample, torch.device("cpu")).layout

    def decode(self, wire: torch.Tensor) -> dict[str, torch.Tensor]:
        # Padded byte strides align every row. The frozen decoder supplies the field layout.
        i, j = tac.TACTICAL_I32_BYTE_OFF, tac.TACTICAL_I8_BYTE_OFF
        blocks = {
            torch.float32: wire[:, :i].contiguous().view(torch.float32),
            torch.int64: wire[:, i:j].contiguous().view(torch.int32).long(),
            torch.int8: wire[:, j : tac.TACTICAL_BIN_BYTES].view(torch.int8),
        }
        obs = {}
        for name, kind, shape, stride, offset in self.layout:
            block = blocks[kind]
            obs[name] = block.as_strided(
                (len(wire), *shape), (block.stride(0), *stride[1:]), block.storage_offset() + offset
            )
        return obs

    def _predict(
        self, obs: dict[str, torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.deterministic:
            return greedy_scores(self.actor, obs)
        if self.actor._fused_stack is not None or self.exponential:
            return sample_scores(self.actor, obs, exponential=self.exponential)
        a, lp, _, vs, vd, _, _ = self.actor(obs)
        return a, lp, vs, vd

    def forward(
        self, wire: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return self._predict(self.decode(wire))

    def _replay(
        self,
        raw: NDArray[np.uint8] | list[NDArray[np.uint8]],
        device: torch.device,
        *,
        staged: torch.Tensor | None = None,
    ) -> tuple[_ActorOutputs, torch.Tensor | None]:
        count = len(raw)
        width = tac.TACTICAL_BIN_BYTES
        if not count or (isinstance(raw, np.ndarray) and raw.shape != (count, width)):
            raise ValueError("Invalid packed observations")
        key = (
            count,
            "staged" if staged is not None else "packed" if isinstance(raw, list) else "device",
        )
        with (
            torch.cuda.device(device),
            torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.bf16, cache_enabled=False),
        ):
            cached = self.cache.get(key)
            if cached is None:
                if len(self.cache) >= 8:
                    batch = np.stack(raw) if isinstance(raw, list) else raw
                    return self._predict(tac.unpack_tactical_binary_batch(batch, device)), None
                shape = count, (width + 3) // 4 * 4
                wire = torch.empty(shape, device=device, dtype=torch.uint8)
                host = receipt = None
                if staged is None and isinstance(raw, list):
                    host = torch.zeros(shape, dtype=torch.uint8, pin_memory=True)
                    receipt = torch.empty((count, 6), dtype=torch.float32, pin_memory=True)
            else:
                wire, host, receipt = cached.wire, cached.host, cached.receipt
            if staged is not None:
                wire.copy_(staged, non_blocking=True)
            elif isinstance(raw, list):
                assert host is not None
                np.stack(raw, out=host.numpy()[:, :width], casting="no")
            else:
                wire[:, :width].copy_(torch.from_numpy(raw))
            if cached is None:

                def record() -> tuple[_ActorOutputs, torch.Tensor | None]:
                    if host is not None:
                        wire.copy_(host, non_blocking=True)
                    outputs = self.forward(wire)
                    if staged is not None:
                        return outputs, _pack_actor(outputs)
                    if receipt is not None:
                        receipt.copy_(_pack_actor(outputs), non_blocking=True)
                    return outputs, receipt

                stream = torch.cuda.Stream(device=device)  # type: ignore[no-untyped-call]
                stream.wait_stream(torch.cuda.current_stream(device))
                with torch.random.fork_rng(devices=[device]), torch.cuda.stream(stream):
                    record()
                torch.cuda.current_stream(device).wait_stream(stream)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    out, packed = record()
                cached = _ActorGraph(graph, wire, out, host, packed)
                self.cache[key] = cached
            cached.graph.replay()
            if cached.host is not None:
                # Wait for the captured D2H copy before inspecting or reusing the host buffers.
                torch.cuda.current_stream(device).synchronize()
            return cached.outputs, receipt

    def sample(self, raw: NDArray[np.uint8], device: torch.device) -> _ActorOutputs:
        return self._replay(raw, device)[0]

    def _enqueue_group(
        self, frames: list[NDArray[np.uint8]], device: torch.device, group: int
    ) -> _ActorReadback:
        """Launch on the collector's stream. The next use follows all steps of this group."""
        count = len(frames)
        transfer = self._transfers.get(group)
        if transfer is not None:
            # A failed batch can cancel a queued worker before its event wait.
            # The normal path has already collected every seat in this group.
            transfer.ready.synchronize()
        if transfer is None or len(transfer.host) < count:
            transfer = self._transfers[group] = _ActorReadback(count)
        np.stack(frames, out=transfer.host[:count], casting="no")
        stream = torch.cuda.current_stream(device)
        try:
            outputs, packed = self._replay(frames, device, staged=transfer.inputs[:count])
            if packed is None:  # Shape outside the graph cache.
                packed = _pack_actor(outputs)
            transfer.output[:count].copy_(packed, non_blocking=True)
            transfer.ready.record(stream)
        except BaseException:
            # The pinned input may still be in use after a failed capture.
            stream.synchronize()
            raise
        return transfer

    def sample_packed(
        self, frames: list[NDArray[np.uint8]], device: torch.device
    ) -> NDArray[np.float32]:
        """Return the six packed fields. The caller keeps a copy before the next replay."""
        outputs, receipt = self._replay(frames, device)
        if receipt is None:
            receipt = _pack_actor(outputs).cpu()
        return receipt.numpy()


class CompetitiveWorkers:
    """Own exact workers between complete on-policy batches."""

    def __init__(
        self,
        size: int,
        match_library: Path | None = None,
        command_actions: bool = False,
        *,
        omit_renderer: bool = False,
        parallel_fields: int = 0,
    ) -> None:
        self.size = size
        self.match_library = match_library
        self.command_actions = command_actions
        if parallel_fields and match_library is not None:
            raise ValueError("Parallel fields require a pure Node worker")
        self.omit_renderer = omit_renderer or bool(parallel_fields)
        self.parallel_fields = parallel_fields
        self.pool = ThreadPoolExecutor(max_workers=size)
        self.envs: dict[int, tuple[ModeConfig, tuple[int, ...], int, StrongholdTacticalEnv]] = {}
        self.prepared: dict[int, tuple[int, Future[Any]]] = {}
        self._greedy: dict[tuple[StrongholdTacticalPolicy, bool], PackedGraphInference] = {}

    def greedy_sampler(self, actor: StrongholdTacticalPolicy, bf16: bool) -> PackedGraphInference:
        if actor.training or next(actor.parameters()).device.type != "cuda":
            raise ValueError("Greedy graphs require an evaluation actor on CUDA")
        key = (actor, bf16)
        if key not in self._greedy:
            self._greedy[key] = PackedGraphInference(actor, bf16, deterministic=True)
        return self._greedy[key]

    def environment(
        self, index: int, mode: ModeConfig, seats: tuple[int, ...], start_round: int
    ) -> StrongholdTacticalEnv:
        current = self.envs.get(index)
        if current is not None:
            if current[:3] == (mode, seats, start_round):
                return current[3]
            stale = self.prepared.pop(index, None)
            if stale is not None:
                stale[1].result()
            current[3].close()
        env = StrongholdTacticalEnv(
            mode,
            controlled_seats=seats,
            wait_full_match=True,
            exact_engine=True,
            omit_renderer=self.omit_renderer,
            parallel_fields=self.parallel_fields,
            match_library=self.match_library,
            command_actions=self.command_actions,
            start_round=start_round,
        )
        self.envs[index] = (mode, seats, start_round, env)
        return env

    def reset(self, slot: int, env: StrongholdTacticalEnv, seed: int) -> Future[Any]:
        pending = self.prepared.pop(slot, None)
        if pending is not None:
            if pending[0] == seed:
                return pending[1]
            pending[1].result()
        return self.pool.submit(env.reset, seed)

    def prepare(
        self, mode: ModeConfig, seats: tuple[int, ...], start_round: int, seeds: list[int]
    ) -> None:
        for slot, seed in enumerate(seeds):
            env = self.environment(slot, mode, seats, start_round)
            self.prepared[slot] = (seed, self.reset(slot, env, seed))

    def close(self) -> None:
        self.pool.shutdown(wait=True, cancel_futures=True)
        self.prepared.clear()
        self._greedy.clear()
        for _, _, _, env in self.envs.values():
            env.close()
        self.envs.clear()

    @contextmanager
    def batch(self) -> Iterator[CompetitiveWorkers]:
        try:
            yield self
        except Exception:
            # Drain every outstanding step before any slot can be reset again.
            self.close()
            self.pool = ThreadPoolExecutor(max_workers=self.size)
            raise


@contextmanager
def _sampling_streams(device: torch.device, seed: int) -> Iterator[Callable[[int], None]]:
    """Switch the policy's RNG by original group, independent of worker timing."""
    if device.type == "cuda":
        index = device.index if device.index is not None else torch.cuda.current_device()
        generator = torch.cuda.default_generators[index]
    elif device.type == "cpu":
        generator = torch.default_generator
    else:
        raise ValueError("Independent sampling requires a CPU or CUDA actor")
    saved: dict[int, torch.Tensor] = {}
    current: int | None = None

    def select(group: int) -> None:
        nonlocal current
        if current == group:
            return
        if current is not None:
            saved[current] = generator.get_state()
        if group in saved:
            generator.set_state(saved.pop(group))
        else:
            generator.manual_seed((seed + group) % (1 << 64))
        current = group

    # Actor calls (including graph replay) run on this thread. Workers only
    # perform Node I/O. Restore the caller's generator even when a match fails.
    with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
        yield select


def _ready_batches(pending: dict[int, Any], width: int) -> list[int]:
    """Return all complete inference batches without waiting on other games."""
    while pending:
        running = {i: future for i, future in pending.items() if not future.done()}
        blocked = {i // width for i in running}
        ready = [i for i in pending if i // width not in blocked]
        if ready:
            return ready
        wait(running.values(), return_when=FIRST_COMPLETED)
    return []


def _decide(
    actor: StrongholdTacticalPolicy,
    frames: list[NDArray[np.uint8]],
    device: torch.device,
    sampler: InferenceSampler | None,
    *,
    deterministic: bool,
    collect: bool,
    packed: bool,
    bf16: bool,
) -> tuple[NDArray[np.int64], list[list[float]]]:
    if packed and isinstance(sampler, PackedGraphInference):
        receipt = sampler.sample_packed(frames, device)
    else:
        raw = np.stack(frames)
        if sampler is not None:
            a, lp, vs, vd = sampler.sample(raw, device)
        else:
            obs = tac.unpack_tactical_binary_batch(raw, device)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=bf16):
                a, lp, _, vs, vd, _, _ = actor(obs, deterministic=deterministic)
        if not packed:
            actions = a.cpu().numpy()
            values = torch.stack((lp, vs, vd), dim=-1).float().cpu().tolist() if collect else []
            return actions, values
        receipt = _pack_actor((a, lp, vs, vd)).cpu().numpy()
    # Neither replay storage nor its original floating-point indices can be kept in a trajectory.
    return receipt[:, :3].astype(np.int64), receipt[:, 3:].tolist()


@torch.inference_mode()
def play_batch(
    policy: StrongholdTacticalPolicy,
    mode: ModeConfig,
    seeds: list[int],
    learner_seats: tuple[int, ...],
    opponents: list[StrongholdTacticalPolicy | None],
    *,
    deterministic: bool,
    collect: bool,
    start_round: int = 1,
    allow_r1_fallback: bool = False,
    packed_actor_readback: bool = False,
    async_actor_readback: bool = False,
    bf16: bool = False,
    record_actions: bool = False,
    workers: CompetitiveWorkers | None = None,
    ready_first: bool = False,
    sampler: InferenceSampler | None = None,
    greedy_graphs: bool = False,
    eval_batch_size: int = 0,
    sample_batch_size: int = 0,
    sample_seed: int | None = None,
    env_workers: int = 0,
    match_library: Path | None = None,
    command_actions: bool = False,
    omit_renderer: bool = False,
    parallel_fields: int = 0,
    next_reset_seeds: list[int] | None = None,
) -> list[Game]:
    """Other seats run their native bot, or the supplied frozen tactical opponent."""
    if mode.teammate_visibility != TeammateVisibility.VISIBLE or not seeds:
        raise ValueError("Expected visible complete-match inputs")
    device = next(policy.parameters()).device
    if greedy_graphs and (not deterministic or device.type != "cuda" or sampler is not None):
        raise ValueError("Greedy graphs require deterministic CUDA evaluation without a sampler")
    games = [Game(s, learner_seats) for s in seeds]
    seats = tuple(range(mode.num_seats))
    if not learner_seats or not set(learner_seats) <= set(seats):
        raise ValueError("Invalid learner seats")
    if len(seeds) != len(opponents) or env_workers < 0:
        raise ValueError("Invalid worker count or opponent list")
    limit = min(env_workers or len(seeds), len(seeds))
    width = eval_batch_size or sample_batch_size or len(seeds)
    rolling = bool((eval_batch_size or sample_batch_size) and limit < len(seeds))
    if (
        bool(sample_batch_size) != (sample_seed is not None)
        or sample_batch_size < 0
        or (
            sample_batch_size
            and (
                deterministic
                or ready_first
                or eval_batch_size
                or width > limit
                or (rolling and limit % width)
            )
        )
    ):
        raise ValueError(
            "Independent sampling needs a seed, stochastic play and complete worker groups"
        )
    if eval_batch_size < 0 or (
        eval_batch_size
        and (
            not deterministic
            or ready_first
            or (rolling and (limit < 2 * width or limit % width or next_reset_seeds is not None))
        )
    ):
        raise ValueError(
            "Independent evaluation batches need deterministic play and enough slots for "
            "all games or two or more complete batches"
        )
    if async_actor_readback and not (
        device.type == "cuda"
        and (
            (greedy_graphs and eval_batch_size)
            or (
                sample_batch_size
                and packed_actor_readback
                and isinstance(sampler, PackedGraphInference)
            )
        )
    ):
        raise ValueError("Asynchronous readback requires grouped packed CUDA inference")
    if next_reset_seeds is not None and (workers is None or len(next_reset_seeds) != limit):
        raise ValueError("Next reset seeds must name one seed per persistent slot")
    omit_renderer = omit_renderer or bool(parallel_fields)
    if workers is not None and (match_library, command_actions, omit_renderer, parallel_fields) != (
        workers.match_library,
        workers.command_actions,
        workers.omit_renderer,
        workers.parallel_fields,
    ):
        raise ValueError("Conflicting match configuration in persistent worker group")
    with (
        closing(
            CompetitiveWorkers(
                limit,
                match_library,
                command_actions,
                omit_renderer=omit_renderer,
                parallel_fields=parallel_fields,
            )
        )
        if workers is None
        else workers.batch() as group,
        _sampling_streams(device, sample_seed)
        if sample_seed is not None
        else nullcontext() as select_stream,
    ):

        def environment(slot: int, i: int) -> StrongholdTacticalEnv:
            controls = seats if opponents[i] is not None else learner_seats
            return group.environment(slot, mode, controls, start_round)

        slots = {i: i for i in range(limit)}
        envs = {i: environment(i, i) for i in slots}
        pool = group.pool
        active = {}

        def accept_reset(i: int, result: tuple[NDArray[np.uint8], int, dict[str, Any]]) -> None:
            frame, seat, reset = result
            actual = int(reset["start_round"])
            if reset["seed"] != seeds[i] or (
                actual != start_round and not (allow_r1_fallback and actual == 1)
            ):
                raise ValueError(f"Did not reach the requested start for seed {seeds[i]}")
            games[i].start_round = actual
            active[i] = (frame, seat)

        def record_decision(i: int, action: NDArray[np.int64], scores: list[float]) -> None:
            frame, seat = active[i]
            if record_actions:
                games[i].replay.append((seat, int(action[0]), int(action[1]), int(action[2])))
            games[i].decisions += 1
            if collect and seat in learner_seats:
                tr = games[i].trajectories.setdefault(seat, Trajectory())
                tr.frames.append(frame)
                tr.actions.append(action)
                tr.logp.append(scores[0])
                tr.survival_values.append(scores[1])
                tr.share_values.append(scores[2])
                tr.rounds.append(round(float(frame[:4].view("<f4")[0]) * 15))
                tr.nonforced += int(nonforced(frame, int(action[0])))

        ready: list[int] = []
        pending: dict[int, Any] = {i: group.reset(i, envs[i], seeds[i]) for i in range(limit)}
        next_game = limit
        while active or pending:
            groups: dict[tuple[int, StrongholdTacticalPolicy], list[int]] = defaultdict(list)
            for i in sorted(ready):
                _, seat = active[i]
                actor = policy if seat in learner_seats else opponents[i]
                assert actor is not None
                # Preserve the same batch, row order and opponent split as
                # separate calls. Merging ready groups can break numerical ties.
                groups[i // width, actor].append(i)
            for (index, actor), ids in groups.items():
                if select_stream is not None:
                    select_stream(index)
                selected = (
                    group.greedy_sampler(actor, bf16)
                    if greedy_graphs
                    else sampler
                    if actor is policy and not deterministic
                    else None
                )
                frames = [active[i][0] for i in ids]
                if async_actor_readback and isinstance(selected, PackedGraphInference):
                    # Every group advances together, even after recycling physical
                    # slots. Only workers for this group read its pinned result.
                    transfer = selected._enqueue_group(frames, device, slots[ids[0]] // width)
                    for j, i in enumerate(ids):
                        pending[i] = pool.submit(transfer.step, envs[i], j)
                    continue
                actions, values = _decide(
                    actor,
                    frames,
                    device,
                    selected,
                    deterministic=deterministic or actor is not policy,
                    collect=collect,
                    packed=collect and packed_actor_readback and device.type == "cuda",
                    bf16=bf16,
                )
                for j, i in enumerate(ids):
                    action = actions[j]
                    pending[i] = pool.submit(envs[i].step, *(int(v) for v in action))
                    record_decision(i, action, values[j] if values else [])
            if ready_first:
                finished, _ = wait(pending.values(), return_when=FIRST_COMPLETED)
                resolved = [i for i, f in pending.items() if f in finished]
            elif width < len(seeds):
                resolved = _ready_batches(pending, width)
            else:
                resolved = list(pending)
            ready = []
            for i in resolved:
                result = pending.pop(i).result()
                if i not in active:
                    accept_reset(i, result)
                    ready.append(i)
                    continue
                if isinstance(result, _AsyncTurn):
                    record_decision(i, result.action, result.scores)
                    result = result.result
                frame, next_seat, _, done, info = result
                actor_seat = active[i][1]
                if collect and actor_seat in learner_seats:
                    tr = games[i].trajectories[actor_seat]
                    tr.legacy_survival.append(float(info["coop_reward"]))
                    tr.legacy_comp.append(float(info["comp_reward"]))
                if not info["exec_ok"]:
                    raise ValueError(
                        f"Rejected masked action in seed {games[i].seed}: {info['exec_error']}"
                    )
                if done:
                    _, actor_seat = active.pop(i)
                    games[i].terminal_round = int(info["round"])
                    games[i].boss_round_reached = bool(frame[4:8].view("<f4")[0])
                    games[i].outcomes = score_terminal(frame, actor_seat, info, mode.num_seats)
                    for s, tr in games[i].trajectories.items():
                        if s != actor_seat:
                            tr.legacy_survival[-1] += info["seat_coop_terminal_rewards"][
                                f"seat_{s}"
                            ]
                            tr.legacy_comp[-1] += info["seat_comp_terminal_rewards"][f"seat_{s}"]
                    games[i].victory = bool(info["victory"])
                    if next_game < len(games):
                        # A new inference batch can reuse the slots of a finished
                        # batch, but it must start together with its original rows.
                        first = i - i % width if rolling else i
                        released = range(first, first + (width if rolling else 1))
                        if rolling and any(j in active or j in pending for j in released):
                            continue
                        for old in released:
                            slot = slots.pop(old)
                            del envs[old]
                            if next_game < len(games):
                                slots[next_game] = slot
                                envs[next_game] = environment(slot, next_game)
                                pending[next_game] = group.reset(
                                    slot, envs[next_game], seeds[next_game]
                                )
                                next_game += 1
                    elif next_reset_seeds is not None:
                        slot = slots[i]
                        seed = next_reset_seeds[slot]
                        group.prepared[slot] = (seed, pool.submit(envs[i].reset, seed))
                else:
                    active[i] = (frame, next_seat)
                    ready.append(i)
    return games


def nonforced(frame: NDArray[np.uint8], primary: int) -> bool:
    ne = tac.TACTICAL_NUM_EQUIP * tac.TACTICAL_NUM_PLACE_UNITS
    nt = tac.TACTICAL_NUM_TILES * tac.TACTICAL_NUM_PLACE_UNITS
    masks = frame[-(tac.TACTICAL_NUM_PRIMARY + nt + ne) :]
    if masks[: tac.TACTICAL_NUM_PRIMARY].sum() > 1 or tac.is_place_primary(primary):
        return True  # Each legal placement also has four facings.
    if tac.is_equip_primary(primary):
        targets = masks[-ne:].reshape(tac.TACTICAL_NUM_EQUIP, -1)
        return bool(targets[primary - tac.TACTICAL_EQUIP_BASE].sum() > 1)
    return False
