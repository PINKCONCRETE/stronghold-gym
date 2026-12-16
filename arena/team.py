"""Open 32 quick checks and Frozen 256 season 1 with four independent policy seats."""

import argparse
import json
import runpy
import tempfile
from contextlib import closing, contextmanager
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from panel import SEATS, decide
from suites import BONDS, LEGACY_PINS, OFFICIAL, PANELS, PROTOCOL
from verify import check, unique

from ash_core import tactical_schema as tac
from ash_rl.competitive_rollout import pinned_competitive_mode
from ash_rl.personal_outcome import score_terminal
from ash_rl.stronghold_bench import _legal
from ash_sim.tactical_env import StrongholdTacticalEnv

ALL = tuple(range(SEATS))
PATH = Path(__file__).resolve().parent
LIMIT = 4096 * SEATS


@contextmanager
def instrumented(profile="fast", *, replay_pins=None):
    """Read the worker's phase counters without adding observations to the policy input."""
    mode, rules, encoding = pinned_competitive_mode()
    if replay_pins is not None:
        check(replay_pins in ((rules, encoding), *LEGACY_PINS), "Unknown or mixed rule pins")
    with tempfile.TemporaryDirectory(prefix="open32-") as folder:
        events = Path(folder) / "phases.jsonl"
        with closing(
            StrongholdTacticalEnv(
                mode,
                controlled_seats=ALL,
                wait_full_match=True,
                runtime=profile,
                parallel_fields=2 if profile == "fast" else 0,
                arena_events=events,
                arena_legacy_drafts=replay_pins in LEGACY_PINS,
            )
        ) as env:
            yield env, events, rules, encoding


def make_seat(policy):
    if policy == "custom":
        module = runpy.run_path(str(PATH / "agent.py"))
        if "reset" in module:
            module["reset"]()
        return module["act"]
    return lambda obs: decide(obs, policy)


def checked(action):
    a = tuple(action)
    check(
        len(a) == 3 and all(type(n) is int or isinstance(n, np.integer) for n in a),
        "Expect exactly three integer action fields",
    )
    p, slot, direction = map(int, a)
    check(0 <= p < 128 and 0 <= slot < 36 and 0 <= direction < 4, "Bad action range")
    return p, slot, direction


def read_events(events, seed):
    check(events.exists(), "Node worker did not supply round counters")
    timeline = [json.loads(s) for s in events.read_bytes().splitlines()]
    check(timeline and all(t["seed"] == seed for t in timeline), "Invalid phase log")
    for t in timeline:
        if t["kind"] == "boss":
            check(len(t["active"]) == len(t["byBond"]) == SEATS, "Missing player layers")
            for total, bonds in zip(t["active"], t["byBond"], strict=True):
                if total is None:
                    check(bonds is None, "Eliminated seat has layers")
                    continue
                check(isinstance(bonds, dict) and set(bonds) <= set(BONDS), "Unknown bond")
                check(all(type(v) is int and v >= 0 for v in bonds.values()), "Bad bond count")
                check(sum(bonds.values()) == total, "Per-bond sum mismatch")
            check(sum(x for x in t["active"] if x is not None) == t["gate"], "Wrong layer total")
        if "seconds" in t:
            check(t["seconds"] > 0 and len(t["damage"]) == 4, "Missing battle time")
            t["seconds"] = round(t["seconds"], 6)
        del t["seed"]
    return timeline


def play(runtime, seed, lineup=None, actions=None, protocol=PROTOCOL):
    env, events, rules, encoding = runtime
    events.write_bytes(b"")
    frame, actor, info = env.reset(seed)
    check(info["seed"] == seed and info["start_round"] == 1, "Bad start")
    agents = [make_seat(p) for p in lineup] if lineup else []
    log = []
    for i in range(LIMIT):
        if actions is not None:
            check(i < len(actions) and actions[i][0] == actor, f"{seed}:{i} wrong actor")
            action = checked(actions[i][1:])
        else:
            fields = tac.unpack_tactical_binary_batch(frame[None], torch.device("cpu"))
            obs = {k: v[0].numpy().copy() for k, v in fields.items()}
            action = checked(agents[actor](obs))
        check(_legal(frame, action), f"{seed}:{i} masked action")
        log.append([actor, *action])
        frame, next_actor, _, done, info = env.step(*action)
        check(info["exec_ok"], f"{seed}:{i} execution failed")
        if done:
            check(actions is None or len(log) == len(actions), "Trailing actions")
            seats = [asdict(o) for o in score_terminal(frame, actor, info, SEATS)]
            phases = read_events(events, seed)
            final = next((p for p in phases if p["kind"] == "bossEnd"), None)
            check(bool(final and final["killed"]) == info["victory"], "Inconsistent victory")
            return dict(
                protocol=protocol,
                seed=seed,
                rules=rules,
                encoding=encoding,
                controlled_seats=list(ALL),
                actions=log,
                seats=seats,
                victory=info["victory"],
                phases=phases,
            )
        actor = next_actor
    raise ValueError("Decision limit exceeded")


def read(path):
    size = path.stat().st_size
    check(size <= 128 * 1024 * 1024, "Max 128 MiB")
    with path.open("rb") as stream:
        return read_lines(stream, size)


def read_lines(stream, size):
    rows = {}
    panel = None
    expected = set()
    for line in stream:
        check(0 < len(line) <= 1024 * 1024, "Max 1 MiB per record")
        row = json.loads(line, object_pairs_hook=unique)
        seed = row["seed"]
        if panel is None:
            panel = row["protocol"]
            check(isinstance(panel, str) and panel in PANELS, "Unknown panel")
            expected = set(PANELS[panel])
            check(size <= len(expected) * 512 * 1024, "Panel file too large")
        seats = row["controlled_seats"]
        check(
            row["protocol"] == panel and seats == list(ALL) and all(type(n) is int for n in seats),
            "Wrong panel or seats",
        )
        check(type(seed) is int and seed in expected and seed not in rows, "Wrong seed")
        check(isinstance(row["actions"], list) and 1 <= len(row["actions"]) <= LIMIT, "Wrong size")
        for a in row["actions"]:
            check(
                isinstance(a, list) and len(a) == 4 and type(a[0]) is int and a[0] in ALL,
                "Wrong actor",
            )
            checked(a[1:])
        rows[seed] = row
    check(bool(expected) and rows.keys() == expected, "Need the complete seed panel")
    return rows


def verify(path, profile="fast"):
    rows = read(path)
    pins = {(r["rules"], r["encoding"]) for r in rows.values()}
    check(len(pins) == 1, "Unknown or mixed rule pins")
    with instrumented(profile, replay_pins=pins.pop()) as runtime:
        for seed, record in sorted(rows.items()):
            result = play(runtime, seed, actions=record["actions"], protocol=record["protocol"])
            # Older Open 32 logs predate per-bond counters. Compare their original fields.
            if record["protocol"] == PROTOCOL:
                for actual, claimed in zip(result["phases"], record["phases"], strict=True):
                    if "byBond" not in claimed:
                        actual.pop("byBond", None)

            # The exact pair was checked once for the whole panel above.
            # Never rewrite either the historical or the measured fingerprints.
            def payload(row):
                game = {k: v for k, v in row.items() if k not in ("rules", "encoding")}
                return json.dumps(game, sort_keys=True, allow_nan=False)

            check(
                payload(result) == payload(record),
                f"{seed}: receipt mismatch",
            )
            print(seed, "verified", flush=True)
    return list(rows.values())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--verify", type=Path)
    g.add_argument("--policy", choices=["scan", "center", "mixed", "custom"])
    p.add_argument(
        "--panel",
        choices=("quick", "official"),
        help="quick: Open 32 (default), official: Frozen 256 S01",
    )
    p.add_argument("--runtime", choices=("fast", "reference"), default="fast")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    if args.verify:
        if args.smoke or args.out or args.panel:
            p.error("Use --verify by itself")
        rows = verify(args.verify, args.runtime)
        print(f"Verified {len(rows)} complete teams, {sum(r['victory'] for r in rows)} wins")
        return
    if not args.out:
        p.error("--policy requires --out")
    lineup = ["center", "scan"] * 2 if args.policy == "mixed" else [args.policy] * SEATS
    protocol = OFFICIAL if args.panel == "official" else PROTOCOL
    seeds = PANELS[protocol]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with (
        instrumented(args.runtime) as runtime,
        args.out.open("x", encoding="utf-8", newline="\n") as f,
    ):
        for seed in seeds[:1] if args.smoke else seeds:
            result = play(runtime, seed, lineup, protocol=protocol)
            print(json.dumps(result, separators=(",", ":"), allow_nan=False), file=f, flush=True)
            print(
                seed,
                len(result["actions"]),
                result["victory"],
                result["phases"][-1],
                flush=True,
            )


if __name__ == "__main__":
    main()
