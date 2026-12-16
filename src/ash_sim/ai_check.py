"""Verify complete games against the unaccelerated referee and measure steady throughput."""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import tempfile
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np

from ash_core import tactical_schema as tac
from ash_sim.ai_env import Observation, Scenario, StrongholdEnv, encode_action
from ash_sim.tactical_env import TacticalNodeBackend


def baseline(obs: Observation) -> int:
    """Exercise buying, gear and placement with a small deterministic policy."""
    legal = obs["primary_mask"]
    offers = np.flatnonzero(legal[tac.TACTICAL_PICK_OPTION_BASE :])
    if offers.size:
        return encode_action(tac.TACTICAL_PICK_OPTION_BASE + int(offers[0]))

    tiles = obs["tile_tokens"]
    empty = tiles[:, 21] == 0
    # Visible geometry only. Route and wave details are masked for this agent.
    placement = obs["place_tile_mask"][: tac.TACTICAL_NUM_BENCH]
    units, targets = np.nonzero(placement & empty)
    if units.size:
        best = int(np.argmin(abs(tiles[targets, 1] - 0.5)))
        return encode_action(tac.TACTICAL_PLACE_BASE + int(units[best]), int(targets[best]), 1)

    items, targets = np.nonzero(obs["equip_target_mask"][:, tac.TACTICAL_NUM_BENCH :])
    if items.size:
        return encode_action(
            tac.TACTICAL_EQUIP_BASE + int(items[0]), tac.TACTICAL_NUM_BENCH + int(targets[0])
        )
    if legal[tac.TACTICAL_USE_COMMAND]:
        return encode_action(tac.TACTICAL_USE_COMMAND)
    if legal[tac.TACTICAL_UPGRADE]:
        return encode_action(tac.TACTICAL_UPGRADE)
    slots = np.flatnonzero(legal[: tac.TACTICAL_NUM_SHOP])
    if slots.size:
        shop = obs["shop_tokens"][slots]
        best = int(np.argmax(shop[:, 1] + shop[:, 4] + 2 * shop[:, 18]))
        return encode_action(int(slots[best]))
    if legal[tac.TACTICAL_READY]:
        return encode_action(tac.TACTICAL_READY)
    return int(np.flatnonzero(obs["action_mask"])[0])


def _digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, allow_nan=False, sort_keys=True).encode()).hexdigest()


def _play(
    env: StrongholdEnv, seed: int, *, audit: bool
) -> tuple[dict[str, Any], list[tuple[str, ...]]]:
    # The policy sees only player observations. Keep privileged diagnostic reads
    # off the timed path and out of the trace (only their hashes are retained).
    obs, info = env.reset(seed=seed)
    if info["seed"] != seed or info["start_round"] != 1:
        raise RuntimeError(f"Wrong initial state for seed {seed}")
    trace: list[tuple[str, ...]] = []
    nonforced = 0
    previous: int | None = None
    reward = 0.0
    done = False
    for step in range(4096):
        receipt: tuple[str, ...] = (
            hashlib.sha256(env._frame.data).hexdigest(),
            hashlib.sha256(obs["action_mask"].data).hexdigest(),
            _digest((previous, reward, done, info)),
        )
        if audit:
            if not env.observation_space.contains(obs):
                raise RuntimeError(f"Bad observation for seed {seed} step {step}")
            receipt += (_digest(env._game.decision_state()),)
        trace.append(receipt)
        if done:
            return {
                "seed": seed,
                "decisions": step,
                "nonforced": nonforced,
                "round": info["round"],
                "victory": info["victory"],
                "team_boss_damage": info["team_boss_damage"],
                "sha256": _digest(trace),
            }, trace
        previous = baseline(obs)
        if not obs["action_mask"][previous]:
            raise RuntimeError(f"Invalid proposal for seed {seed} step {step}")
        nonforced += int(np.count_nonzero(obs["action_mask"]) > 1)
        obs, reward, done, truncated, info = env.step(previous)
        if truncated or not info["exec_ok"]:
            raise RuntimeError(
                f"Unfinished or rejected step {step}, seed {seed}, "
                f"action {previous}, error {info['exec_error']}"
            )
    raise RuntimeError(f"Missing terminal result for seed {seed}")


def _compare(
    seed: int,
    expected: list[tuple[str, ...]],
    actual: list[tuple[str, ...]],
) -> None:
    names = ("observation", "legal actions", "action, reward or info", "referee state")
    for step, (left, right) in enumerate(zip(expected, actual, strict=False)):
        if len(left) != len(right):
            raise ValueError(f"Different audit fields at seed {seed}, step {step}")
        if left != right:
            errors = [name for name, a, b in zip(names, left, right, strict=False) if a != b]
            raise ValueError(f"Mismatch at seed {seed}, step {step}: {', '.join(errors)}")
    if len(expected) != len(actual):
        raise ValueError(f"Different terminal steps for seed {seed}")


def _work_summary(reference: dict[str, int], fast: dict[str, int]) -> dict[str, Any]:
    for key in ("battle_steps", "enemy_updates", "ally_attacks"):
        if reference[key] != fast[key]:
            raise ValueError(f"Changed simulation work: {key}")
    if reference["battle_steps"] <= 0 or reference.keys() != fast.keys():
        raise ValueError("Incomplete work counters")
    # These two operations both copy ONE reference into a scratch array.
    # Never aggregate disparate units such as calls, frames and copies.
    for values in (reference, fast):
        values["snapshot_entries"] = (
            values["buff_snapshot_entries"] + values["hook_snapshot_entries"]
        )
    return {
        "reference": reference,
        "fast": fast,
        "fraction_removed": {
            name: 1 - fast[name] / value if value else None for name, value in reference.items()
        },
    }


def verify(
    scenario: Scenario,
    seats: tuple[int, ...],
    seeds: range,
    *,
    repeats: int = 0,
    field_threads: int | None = None,
    protocol_root: Path | None = None,
    count_work: bool = False,
) -> dict[str, Any]:
    """Audit both engines, then time identical games in alternating order."""
    if not seeds or repeats < 0:
        raise ValueError("Expected at least one seed and nonnegative repeats")
    if count_work:
        if repeats or field_threads:
            raise ValueError("Collect software work counts separately, without timing or threads")
        field_threads = 0
    with ExitStack() as stack:
        reference = stack.enter_context(
            StrongholdEnv(
                scenario, controlled_seats=seats, runtime="reference", protocol_root=protocol_root
            )
        )
        fast = stack.enter_context(
            StrongholdEnv(
                scenario,
                controlled_seats=seats,
                field_threads=field_threads,
                protocol_root=protocol_root,
            )
        )
        workers = {"reference": reference, "fast": fast}
        cold: dict[str, float] = {}
        outputs: dict[str, Path] = {}
        if count_work:
            directory = Path(stack.enter_context(tempfile.TemporaryDirectory()))
            for name, env in workers.items():
                backend = env._game._backend
                if not isinstance(backend, TacticalNodeBackend):
                    raise RuntimeError("Work counts require the exact Node engine")
                outputs[name] = directory / f"{name}.json"
                backend.work_report = outputs[name]
        else:
            for name, env in workers.items():
                t0 = perf_counter()
                env.reset(seed=seeds[0])
                cold[name] = perf_counter() - t0
        results, traces = [], {}
        for seed in seeds:
            game, expected = _play(reference, seed, audit=True)
            _, actual = _play(fast, seed, audit=True)
            _compare(seed, expected, actual)
            results.append(game)
            traces[seed] = [x[:3] for x in expected]
        if fast.runtime_info["rules_sha256"] != reference.runtime_info["rules_sha256"]:
            raise RuntimeError("Referees loaded different rules")
        if not fast.runtime_info["steps"] or reference.runtime_info["steps"]:
            raise RuntimeError("Wrong runtime profile")
        report: dict[str, Any] = {
            "scenario": scenario,
            "runtime": fast.runtime_info,
            "paired_games": results,
            "decisions": sum(g["decisions"] for g in results),
            "nonforced": sum(g["nonforced"] for g in results),
        }
        if count_work:
            for env in workers.values():
                env.close()
            report["work"] = _work_summary(
                json.loads(outputs["reference"].read_bytes()),
                json.loads(outputs["fast"].read_bytes()),
            )
            return report
        report["startup_and_reset_s"] = cold
        if not repeats:
            return report
        timings: dict[str, list[float]] = {name: [] for name in workers}
        for repeat in range(repeats):
            for name in tuple(workers) if repeat % 2 == 0 else tuple(reversed(workers)):
                t0 = perf_counter()
                observed = [_play(workers[name], seed, audit=False) for seed in seeds]
                timings[name].append(perf_counter() - t0)
                for seed, (_, trace) in zip(seeds, observed, strict=True):
                    _compare(seed, traces[seed], trace)
        for name, times in timings.items():
            seconds = statistics.median(times)
            report[name] = {
                "seconds": times,
                "median_s": seconds,
                "games_per_s": len(seeds) / seconds,
                "decisions_per_s": report["decisions"] / seconds,
                "nonforced_per_s": report["nonforced"] / seconds,
            }
        report["speedup"] = report["reference"]["median_s"] / report["fast"]["median_s"]
        return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", choices=("solo", "alliance"), default="solo")
    parser.add_argument("--seats", type=int, nargs="+", default=[0])
    parser.add_argument("--start", type=int, default=57)
    parser.add_argument("--games", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=0, help="Timing pairs after verification")
    parser.add_argument("--field-threads", type=int, choices=(0, 2, 4))
    parser.add_argument(
        "--count-work", action="store_true", help="Audit serial operation counts without timing"
    )
    parser.add_argument("--protocol-root", type=Path)
    args = parser.parse_args()
    if args.count_work and (args.repeats or args.field_threads):
        parser.error("--count-work requires zero repeats and serial fields")
    report = verify(
        args.scenario,
        tuple(args.seats),
        range(args.start, args.start + args.games),
        repeats=args.repeats,
        field_threads=args.field_threads,
        protocol_root=args.protocol_root,
        count_work=args.count_work,
    )
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
