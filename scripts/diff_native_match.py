"""Replay complete policy tapes through the frozen and mixed-language match runners in lockstep."""

import argparse
import hashlib
import json
from contextlib import ExitStack, closing
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from ash_core import tactical_schema as tac
from ash_rl.competitive_rollout import pinned_competitive_mode
from ash_rl.personal_outcome import score_terminal
from ash_rl.run_manifest import encoding_hash
from ash_rl.stronghold_bench import _legal
from ash_sim.tactical_env import StrongholdTacticalEnv


def first_difference(a, b, key):
    if isinstance(a, dict) and isinstance(b, dict):
        for field in sorted(a.keys() | b.keys()):
            path = f"{key}.{field}"
            if field not in a or field not in b:
                return path
            if a[field] != b[field]:
                return first_difference(a[field], b[field], path)
    if isinstance(a, list) and isinstance(b, list):
        for i, (x, y) in enumerate(zip(a, b, strict=False)):
            if x != y:
                return first_difference(x, y, f"{key}[{i}]")
        return f"{key}.length"
    return key


def compare(record, library, failure, witness=None):
    commands = record["encoding"] == encoding_hash(True)
    mode, rules, encoding = pinned_competitive_mode(commands)
    if (record["rules"], record["encoding"]) != (rules, encoding):
        raise ValueError("Incompatible tape")
    actions = record["actions"]
    seed = record["seed"]
    prefix = record.get("prefix_only", False)
    if not prefix and (not actions or len(actions) != record["decisions"]):
        raise ValueError("Incomplete tape")
    applied = 0

    def check(ok, field):
        if not ok:
            failure.parent.mkdir(parents=True, exist_ok=True)
            failure.write_text(
                json.dumps(
                    dict(
                        seed=seed,
                        start_round=record.get("start_round", 1),
                        requested_start_round=record.get(
                            "requested_start_round", record.get("start_round", 1)
                        ),
                        field=field,
                        applied=applied,
                        actions=actions[:applied],
                        prefix_only=True,
                        expected_end=record.get("expected_end", record.get("decisions")),
                        next_action=actions[applied]
                        if applied < len(actions)
                        else record.get("next_action"),
                        seats=record.get("seats"),
                        victory=record.get("victory"),
                        controlled_seats=record["controlled_seats"],
                        rules=rules,
                        encoding=encoding,
                    )
                ),
                encoding="utf8",
            )
            raise ValueError(f"seed {seed}, after {applied} actions: {field}")

    with ExitStack() as stack:
        envs = [
            stack.enter_context(
                closing(
                    StrongholdTacticalEnv(
                        mode,
                        controlled_seats=record["controlled_seats"],
                        exact_engine=True,
                        start_round=record.get(
                            "requested_start_round", record.get("start_round", 1)
                        ),
                        wait_full_match=True,
                        match_library=lib,
                        command_actions=commands,
                    )
                )
            )
            for lib in (None, library)
        ]
        states = [env.reset(seed) for env in envs]
        for _, _, info in states:
            check(info["start_round"] == record.get("start_round", 1), "start_round")
        while True:
            ref, mixed = states
            mismatch = np.flatnonzero(ref[0] != mixed[0])
            if mismatch.size:
                check(False, f"wire_byte[{mismatch[0]}]")
            check(ref[1] == mixed[1], "active_seat")
            a, b = [env.decision_state() for env in envs]
            for key in ("own", "stats", "settlement", "digest"):
                if a[key] != b[key]:
                    check(False, first_difference(a[key], b[key], key))
            if witness is not None:
                row = dict(
                    seed=seed,
                    boundary=applied,
                    seat=ref[1],
                    observation=hashlib.sha256(ref[0]).hexdigest(),
                    state=hashlib.sha256(json.dumps(a, sort_keys=True).encode()).hexdigest(),
                    action=actions[applied] if applied < len(actions) else None,
                    reward=ref[2] if applied else None,
                )
                if not applied:
                    row["initial_decision_state"] = a
                print(json.dumps(row), file=witness)
            if applied:
                check(ref[2:4] == mixed[2:4], "reward_or_termination")
                check(all(s[-1]["exec_ok"] for s in states), "exec_ok")
                check(
                    ref[3] == (applied == record.get("expected_end", len(actions))),
                    "tape_termination",
                )
                if ref[3]:
                    for s in states:
                        rows = score_terminal(s[0], actions[applied - 1][0], s[-1], mode.num_seats)
                        check([asdict(r) for r in rows] == record["seats"], "terminal_seats")
                        check(s[-1]["victory"] == record["victory"], "victory")
                    break
            if prefix and applied == len(actions):
                if record.get("next_action"):
                    seat, *act = record["next_action"]
                    check(seat == ref[1] and _legal(ref[0], tuple(act)), "tape_action")
                break
            seat, *act = actions[applied]
            check(seat == ref[1] and _legal(ref[0], tuple(act)), "tape_action")
            states = [env.step(*act) for env in envs]
            applied += 1
    return dict(seed=seed, actions=applied, compared_boundaries=applied + 1)


def generate(seed, path, commands=False):
    """Uniform legal primary, then legal target/direction, using an isolated frozen referee."""
    mode, rules, encoding = pinned_competitive_mode(commands)
    seats = [0, 1, 2, 3]
    rng = np.random.default_rng(seed)
    actions = []
    with closing(
        StrongholdTacticalEnv(
            mode,
            controlled_seats=seats,
            exact_engine=True,
            wait_full_match=True,
            command_actions=commands,
        )
    ) as env:
        obs, seat, _ = env.reset(seed)
        while True:
            fields = tac.unpack_tactical_binary_batch(obs[None], torch.device("cpu"))
            primary = int(rng.choice(np.flatnonzero(fields["primary_mask"][0].numpy())))
            slot = direction = 0
            if tac.is_equip_primary(primary):
                mask = fields["equip_target_mask"][0, primary - tac.TACTICAL_EQUIP_BASE]
                slot = int(rng.choice(np.flatnonzero(mask.numpy())))
            elif tac.is_place_primary(primary):
                mask = fields["place_tile_mask"][0, primary - tac.TACTICAL_PLACE_BASE]
                slot = int(rng.choice(np.flatnonzero(mask.numpy())))
                direction = int(rng.integers(tac.TACTICAL_NUM_DIRS))
            actions.append([seat, primary, slot, direction])
            obs, seat, _, done, info = env.step(primary, slot, direction)
            if not info["exec_ok"]:
                raise ValueError(f"Oracle rejected visible action {actions[-1]}")
            if done:
                break
    rows = score_terminal(obs, actions[-1][0], info, mode.num_seats)
    record = dict(
        seed=seed,
        rules=rules,
        encoding=encoding,
        controlled_seats=seats,
        decisions=len(actions),
        actions=actions,
        seats=[asdict(r) for r in rows],
        victory=info["victory"],
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf8") as stream:
        stream.write(json.dumps(record) + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tape", type=Path)
    p.add_argument("--library", required=True, type=Path)
    p.add_argument("--failure", type=Path, default=Path("runs/native-diff-failure.json"))
    p.add_argument("--limit", type=int)
    p.add_argument("--witness", type=Path, help="Save state and wire hashes at each boundary")
    p.add_argument(
        "--generate-seed", type=int, help="Create a new four-seat legal action tape first"
    )
    p.add_argument("--command-actions", action="store_true", help="Generate a command-profile tape")
    args = p.parse_args()
    if args.generate_seed is not None:
        generate(args.generate_seed, args.tape, args.command_actions)
    lines = args.tape.read_text(encoding="utf8").splitlines()
    if not lines or (args.limit is not None and args.limit <= 0):
        p.error("positive number of games required")
    with ExitStack() as stack:
        stream = (
            stack.enter_context(args.witness.open("x", encoding="utf8")) if args.witness else None
        )
        for line in lines[: args.limit]:
            print(
                json.dumps(compare(json.loads(line), args.library, args.failure, stream)),
                flush=True,
            )


if __name__ == "__main__":
    main()
