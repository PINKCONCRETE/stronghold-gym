"""Batched visible-policy inference over independent, complete frozen Node matches."""

from __future__ import annotations

from collections import defaultdict
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import closing, contextmanager
from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np
import torch
from numpy.typing import NDArray

from ash_core import tactical_schema as tac
from ash_core.config import DEFAULT_GAME_VERSION, ModeConfig, TeammateVisibility
from ash_rl.personal_outcome import PersonalOutcome, score_terminal
from ash_rl.run_manifest import encoding_hash
from ash_rl.tactical_eval import evaluation_mode, rule_fingerprint
from ash_rl.tactical_model import StrongholdTacticalPolicy
from ash_sim.tactical_env import StrongholdTacticalEnv


def pinned_competitive_mode() -> tuple[ModeConfig, str, str]:
    mode = evaluation_mode(DEFAULT_GAME_VERSION)
    rules = rule_fingerprint(mode)
    encoding = encoding_hash()
    if rules != "1e710934f7574fa996f9d412178f8c30916812c8e130f7fa55a85d20047e664f":
        raise ValueError("Competitive rules differ from the accepted 4d90293 Node referee")
    if encoding != "4307070f5a848711aeb405664289340ed30bc7c6a2ccaf2cba108b7be4f52bf9":
        raise ValueError("Competitive observations or tactical action encoding changed")
    return mode, rules, encoding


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

    def sample(self, raw: NDArray[np.uint8], device: torch.device):
        count = len(raw)
        capacity = 1 << (count - 1).bit_length()
        if capacity != count:
            raw = np.concatenate((raw, np.repeat(raw[-1:], capacity - count, axis=0)))
        obs = tac.unpack_tactical_binary_batch(raw, device)
        if capacity not in self.cache:
            # Each graph owns its inputs. Disable autocast's parameter cache so the
            # cast from live FP32 parameters is replayed after every optimizer step.
            with torch.autocast(
                "cuda", dtype=torch.bfloat16, enabled=self.bf16, cache_enabled=False
            ):
                stream = torch.cuda.Stream(device=device)
                stream.wait_stream(torch.cuda.current_stream(device))
                with torch.random.fork_rng(devices=[device]), torch.cuda.stream(stream):
                    self.actor(obs)
                torch.cuda.current_stream(device).wait_stream(stream)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    out = self.actor(obs)
            self.cache[capacity] = (graph, obs, out)
        graph, static, out = self.cache[capacity]
        if static is not obs:
            for key, tensor in static.items():
                tensor.copy_(obs[key])
        graph.replay()
        return out[0][:count], out[1][:count], out[3][:count], out[4][:count]


class CompetitiveWorkers:
    """Own exact workers between complete on-policy batches."""

    def __init__(self, size: int) -> None:
        self.size = size
        self.pool = ThreadPoolExecutor(max_workers=size)
        self.envs: dict[int, tuple[ModeConfig, tuple[int, ...], int, StrongholdTacticalEnv]] = {}

    def environment(
        self, index: int, mode: ModeConfig, seats: tuple[int, ...], start_round: int
    ) -> StrongholdTacticalEnv:
        current = self.envs.get(index)
        if current is not None:
            if current[:3] == (mode, seats, start_round):
                return current[3]
            current[3].close()
        env = StrongholdTacticalEnv(
            mode,
            controlled_seats=seats,
            wait_full_match=True,
            exact_engine=True,
            start_round=start_round,
        )
        self.envs[index] = (mode, seats, start_round, env)
        return env

    def close(self) -> None:
        self.pool.shutdown(wait=True, cancel_futures=True)
        for _, _, _, env in self.envs.values():
            env.close()
        self.envs.clear()

    @contextmanager
    def batch(self):
        try:
            yield self
        except Exception:
            # Drain every outstanding step before any slot can be reset again.
            self.close()
            self.pool = ThreadPoolExecutor(max_workers=self.size)
            raise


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
    bf16: bool = False,
    record_actions: bool = False,
    workers: CompetitiveWorkers | None = None,
    ready_first: bool = False,
    sampler: InferenceSampler | None = None,
    env_workers: int = 0,
) -> list[Game]:
    """Other seats run their native bot, or the supplied frozen tactical opponent."""
    if mode.teammate_visibility != TeammateVisibility.VISIBLE or not seeds:
        raise ValueError("Expected visible complete-match inputs")
    device = next(policy.parameters()).device
    games = [Game(s, learner_seats) for s in seeds]
    seats = tuple(range(mode.num_seats))
    if not learner_seats or not set(learner_seats) <= set(seats):
        raise ValueError("Invalid learner seats")
    if len(seeds) != len(opponents) or env_workers < 0:
        raise ValueError("Invalid worker count or opponent list")
    limit = min(env_workers or len(seeds), len(seeds))
    with closing(CompetitiveWorkers(limit)) if workers is None else workers.batch() as group:

        def environment(slot: int, i: int) -> StrongholdTacticalEnv:
            controls = seats if opponents[i] is not None else learner_seats
            return group.environment(slot, mode, controls, start_round)

        slots = {i: i for i in range(limit)}
        envs = {i: environment(i, i) for i in slots}
        pool = group.pool
        active = {}

        def accept_reset(i, result):
            frame, seat, reset = result
            if reset["seed"] != seeds[i] or reset["start_round"] != start_round:
                raise ValueError(f"Did not reach the requested start for seed {seeds[i]}")
            active[i] = (frame, seat)

        for i, result in enumerate(pool.map(lambda j: envs[j].reset(seeds[j]), range(limit))):
            accept_reset(i, result)
        ready = list(active)
        pending: dict[int, Any] = {}
        next_game = limit
        while active or pending:
            groups: dict[StrongholdTacticalPolicy, list[int]] = defaultdict(list)
            for i in sorted(ready):
                _, seat = active[i]
                actor = policy if seat in learner_seats else opponents[i]
                assert actor is not None
                groups[actor].append(i)
            for actor, ids in groups.items():
                raw = np.stack([active[i][0] for i in ids])
                if sampler is not None and actor is policy and not deterministic:
                    a, lp, vs, vd = sampler.sample(raw, device)
                else:
                    obs = tac.unpack_tactical_binary_batch(raw, device)
                    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=bf16):
                        a, lp, _, vs, vd, _, _ = actor(
                            obs, deterministic=deterministic or actor is not policy
                        )
                actions = a.cpu().numpy()
                values = torch.stack((lp, vs, vd), dim=-1).float().cpu().tolist() if collect else []
                for j, i in enumerate(ids):
                    frame, seat = active[i]
                    action = actions[j]
                    if record_actions:
                        games[i].replay.append(
                            (seat, int(action[0]), int(action[1]), int(action[2]))
                        )
                    pending[i] = pool.submit(envs[i].step, *(int(v) for v in action))
                    games[i].decisions += 1
                    if collect and seat in learner_seats:
                        tr = games[i].trajectories.setdefault(seat, Trajectory())
                        tr.frames.append(frame)
                        tr.actions.append(action)
                        tr.logp.append(values[j][0])
                        tr.survival_values.append(values[j][1])
                        tr.share_values.append(values[j][2])
                        tr.rounds.append(round(float(frame[:4].view("<f4")[0]) * 15))
                        tr.nonforced += int(nonforced(frame, int(action[0])))
            if ready_first:
                finished, _ = wait(pending.values(), return_when=FIRST_COMPLETED)
                resolved = [i for i, f in pending.items() if f in finished]
            else:
                resolved = list(pending)
            ready = []
            for i in resolved:
                result = pending.pop(i).result()
                if i not in active:
                    accept_reset(i, result)
                    ready.append(i)
                    continue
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
                    games[i].outcomes = score_terminal(frame, actor_seat, info, mode.num_seats)
                    for s, tr in games[i].trajectories.items():
                        if s != actor_seat:
                            tr.legacy_survival[-1] += info["seat_coop_terminal_rewards"][
                                f"seat_{s}"
                            ]
                            tr.legacy_comp[-1] += info["seat_comp_terminal_rewards"][f"seat_{s}"]
                    games[i].victory = bool(info["victory"])
                    if next_game < len(games):
                        slot = slots.pop(i)
                        del envs[i]
                        slots[next_game] = slot
                        envs[next_game] = environment(slot, next_game)
                        pending[next_game] = pool.submit(envs[next_game].reset, seeds[next_game])
                        next_game += 1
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
