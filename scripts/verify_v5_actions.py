"""Enumerate every legal policy tuple on complete tapes and fork actual actions at small menus."""

import argparse
import hashlib
import json
from contextlib import ExitStack, closing
from pathlib import Path

import numpy as np
import psutil
import torch

from ash_core import tactical_schema as schema
from ash_rl.competitive_rollout import pinned_competitive_mode
from ash_sim.tactical_env import StrongholdTacticalEnv


def legal_tuples(frame):
    data = schema.unpack_tactical_binary_batch(frame[None], torch.device("cpu"))
    actions = []
    for p in data["primary_mask"][0].nonzero().flatten().tolist():
        if schema.is_place_primary(p):
            tiles = data["place_tile_mask"][0, p - schema.TACTICAL_PLACE_BASE]
            for tile in tiles.nonzero().flatten().tolist():
                actions.extend((p, tile, d) for d in range(schema.TACTICAL_NUM_DIRS))
        elif schema.is_equip_primary(p):
            targets = data["equip_target_mask"][0, p - schema.TACTICAL_EQUIP_BASE]
            actions.extend((p, t, 0) for t in targets.nonzero().flatten().tolist())
        else:
            actions.append((p, 0, 0))
    return actions


def verify(record, dll, stream):
    seed = record["seed"]
    mode, rules, encoding = pinned_competitive_mode()
    assert (record["rules"], record["encoding"]) == (rules, encoding)
    with ExitStack() as stack:
        envs = [
            stack.enter_context(
                closing(
                    StrongholdTacticalEnv(
                        mode,
                        controlled_seats=record["controlled_seats"],
                        exact_engine=True,
                        start_round=record.get("requested_start_round", record["start_round"]),
                        wait_full_match=True,
                        match_library=library,
                    )
                )
            )
            for library in (None, dll)
        ]

        def reset():
            states = [env.reset(seed) for env in envs]
            assert all(s[-1]["start_round"] == record["start_round"] for s in states)
            for env in envs:
                env.decision_state()
            return states

        def apply(action):
            pair = [env.step(*action) for env in envs]
            a, b = pair
            assert a[1:4] == b[1:4] and a[-1]["exec_ok"] and b[-1]["exec_ok"], (seed, action)
            assert np.array_equal(a[0], b[0]), (seed, action)
            return pair

        menu = None
        states = reset()
        for i, (seat, *action) in enumerate(record["actions"]):
            assert states[0][1] == states[1][1] == seat
            oracle, hybrid = [legal_tuples(s[0]) for s in states]
            assert oracle == hybrid and tuple(action) in oracle, (seed, i, action)
            packed = np.array(oracle, dtype=np.uint8).tobytes()
            print(
                json.dumps(
                    dict(
                        seed=seed,
                        boundary=i,
                        legal=len(oracle),
                        tuple_sha256=hashlib.sha256(packed).hexdigest(),
                    )
                ),
                file=stream,
                flush=True,
            )
            if menu is None and 2 <= len(oracle) <= 6:
                menu = i, oracle, hashlib.sha256(states[0][0]).digest()
            states = apply(action)
        assert states[0][3] and states[1][3]
        if menu is None:
            return
        i, actions, start_hash = menu
        for branch in actions:
            states = reset()
            for _, *action in record["actions"][:i]:
                states = apply(action)
            assert all(hashlib.sha256(s[0]).digest() == start_hash for s in states)
            states = apply(branch)
            oracle, hybrid = [env.decision_state() for env in envs]
            for key in ("own", "stats", "settlement", "digest"):
                assert oracle[key] == hybrid[key], (seed, i, branch, key)
            print(
                json.dumps(
                    dict(
                        seed=seed,
                        boundary=i,
                        executed=branch,
                        done=states[0][3],
                        reward=states[0][2],
                        next_observation=hashlib.sha256(states[0][0]).hexdigest(),
                        state=oracle["digest"],
                    )
                ),
                file=stream,
                flush=True,
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tapes", type=Path)
    parser.add_argument("library", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cpus", nargs="+", type=int)
    args = parser.parse_args()
    if args.cpus:
        psutil.Process().cpu_affinity(args.cpus)
    with args.out.open("x", encoding="utf8") as stream:
        for line in args.tapes.read_bytes().splitlines():
            verify(json.loads(line), args.library, stream)


if __name__ == "__main__":
    main()
