"""Compare two native builds on archived openings, including snapshots and alternative moves."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from types import ModuleType
from typing import Any

from audit_native_openings import SEATS, check_seeds, read
from bench_fields import extension

from ash_core.tactical_schema import (
    TACTICAL_EQUIP_BASE,
    TACTICAL_FREEZE,
    TACTICAL_PLACE_BASE,
    TACTICAL_READY,
    TACTICAL_REFRESH,
    is_place_primary,
)
from ash_rl.competitive_rollout import pinned_competitive_mode

# Zero-based offsets in the policy tape. Sample multiple seats before and after deployment.
OFFSETS = (6, 8, 13, 15, 20, 22, 27, 28)
TILES = (*range(36), 36, 90)


def advance(game: Any, step: int, action: list[int]) -> Any:
    primary, slot, direction = action
    try:
        if step < len(SEATS):
            return game.draft_step(json.loads(game.observation())["active"], primary)
        seat = game.prep_seat()
        if primary < TACTICAL_REFRESH:
            return game.buy(seat, primary)
        if primary == TACTICAL_REFRESH:
            return game.refresh(seat)
        if primary == TACTICAL_FREEZE:
            return game.freeze(seat)
        if primary == TACTICAL_READY:
            result = game.ready(seat)
            return game.finish_round() if result is None else result
        if is_place_primary(primary):
            return game.place(seat, primary - TACTICAL_PLACE_BASE, slot, direction)
        target = slot if TACTICAL_EQUIP_BASE <= primary < TACTICAL_PLACE_BASE else 0
        return game.inventory_action(seat, primary, target)
    except ValueError as error:
        return str(error)


def placements(
    modules: list[ModuleType],
    origin: bytes,
    seed: int,
    step: int,
    counts: Counter[str],
) -> None:
    game = modules[0].NativeMatchOpening.from_snapshot(origin)
    state = json.loads(game.purchase_state())
    hand = state["hand"]
    sources = [i for i, piece in enumerate(hand) if piece]
    # Board sources are compact UID ranks, independent of the occupied tile indices.
    sources.extend(range(len(hand), len(hand) + sum(bool(piece) for piece in state["board"])))
    for source in sources:
        forks: list[Any] = []
        for tile in TILES:
            if not forks:
                forks = [m.NativeMatchOpening.from_snapshot(origin) for m in modules]
            action = [TACTICAL_PLACE_BASE + source, tile, (seed + source + tile) % 4]
            left, right = [advance(fork, step, action) for fork in forks]
            a, b = [fork.save_state() for fork in forks]
            if left != right or a != b:
                raise AssertionError(f"Placement mismatch at {seed=}, {step=}, {action=}")
            if isinstance(left, str):
                if a != origin:
                    raise AssertionError(f"Failed move mutated {seed=}, {step=}, {action=}")
                counts[left] += 1
            else:
                counts["accepted"] += 1
                forks = []


def compare(
    modules: list[ModuleType], cases: list[dict[str, Any]], branch_seeds: int
) -> dict[str, Any]:
    check_seeds([case["seed"] for case in cases])
    digest = hashlib.sha256()
    branches: Counter[str] = Counter()
    accepted = failures = states = 0
    mode = "mode_multi_abyss"
    for index, case in enumerate(cases):
        seed = case["seed"]
        games = [m.NativeMatchOpening(mode, seed, len(SEATS)) for m in modules]
        tape = case["tape"]
        expected = case["verifiedSteps"]
        if len(tape) != expected + int(not case["reachedR2"]):
            raise ValueError(f"Invalid archived boundary at {seed=}")
        # Compare the initial state and each transition, including the first unsupported one.
        for step in range(len(tape) + 1):
            if step == 0:
                outcomes = [g.visible_wire() for g in games]
            else:
                outcomes = [advance(g, step - 1, tape[step - 1]) for g in games]
            if outcomes[0] != outcomes[1]:
                raise AssertionError(f"Transition mismatch at {seed=}, {step=}")
            if step > expected:
                if outcomes[0] != case["firstUnsupported"] or not isinstance(outcomes[0], str):
                    raise AssertionError(f"Different unsupported transition at {seed=}, {step=}")
                failures += 1
            elif isinstance(outcomes[0], str):
                raise AssertionError(f"Failed verified step at {seed=}, {step=}, {outcomes[0]}")
            elif step:
                accepted += 1
            left, right = [g.save_state() for g in games]
            if left != right:
                raise AssertionError(f"Snapshot mismatch at {seed=}, {step=}")
            digest.update(len(left).to_bytes(4, "little"))
            digest.update(left)
            states += 1
            if index < branch_seeds and step in OFFSETS and step < expected:
                placements(modules, left, seed, step, branches)
    return dict(
        seeds=len(cases),
        accepted=accepted,
        failures=failures,
        states=states,
        digest=digest.hexdigest(),
        branch_seeds=min(branch_seeds, len(cases)),
        offsets=OFFSETS,
        tiles=TILES,
        branches=branches,
        branch_count=branches.total(),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--candidate", required=True, type=Path)
    parser.add_argument("--openings", required=True, type=Path, nargs="+")
    parser.add_argument("--branch-seeds", type=int, default=0, help="First N seeds per panel")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    paths = [args.reference, args.candidate]
    modules = [extension(p) for p in paths]
    hashes = [hashlib.sha256(p.read_bytes()).hexdigest() for p in paths]
    if hashes[0] == hashes[1] or modules[0].NativeMatchOpening is modules[1].NativeMatchOpening:
        parser.error("Expected two distinct native builds")
    if args.branch_seeds < 0:
        parser.error("Use a nonnegative number of seeds")
    _, rules, encoding = pinned_competitive_mode()
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("x", encoding="utf-8") as log:
        for path in args.openings:
            panel = read(path)
            if (panel["rules"], panel["encoding"]) != (rules, encoding):
                parser.error("Opening rules or encoding differ from this checkout")
            result = compare(modules, panel["cases"], args.branch_seeds)
            row = dict(
                panel=path.name,
                input=hashlib.sha256(path.read_bytes()).hexdigest(),
                reference=hashes[0],
                candidate=hashes[1],
                **result,
            )
            print(json.dumps(row), file=log, flush=True)
            print(path.name, result["states"], result["branch_count"], result["digest"], flush=True)


if __name__ == "__main__":
    main()
