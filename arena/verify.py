"""Validate and independently replay 32 public episodes. Never loads a policy."""

import argparse
import hashlib
import json
from contextlib import closing
from dataclasses import asdict
from pathlib import Path

from panel import GAMES, SEATS, START

from ash_rl.competitive_rollout import pinned_competitive_mode
from ash_rl.personal_outcome import score_terminal
from ash_rl.stronghold_bench import _legal
from ash_sim.tactical_env import StrongholdTacticalEnv


def check(condition, message):
    if not condition:
        raise ValueError(message)


def unique(pairs):
    obj = dict(pairs)
    check(len(pairs) == len(obj), "Duplicate JSON key")
    return obj


def validate(raw, rules, encoding):
    rows = {}
    schema = set(
        [
            "seed",
            "learner_seat",
            "opponent",
            "seats",
            "victory",
            "decisions",
            "actions",
            "controlled_seats",
            "rules",
            "encoding",
        ]
    )
    for line in raw.decode("utf-8").splitlines():
        check(0 < len(line) <= 128 * 1024, "Unexpected record size")
        row = json.loads(line, object_pairs_hook=unique)
        check(isinstance(row, dict) and set(row) == schema, "Unexpected record fields")
        seed = row["seed"]
        check(type(seed) is int and START <= seed < START + GAMES, "Wrong panel")
        check(seed not in rows, f"Duplicate seed {seed}")
        seat = (seed - START) % SEATS
        check(
            type(row["learner_seat"]) is int
            and row["learner_seat"] == seat
            and row["controlled_seats"] == [seat]
            and type(row["controlled_seats"][0]) is int,
            f"{seed}: wrong seat",
        )
        check(
            row["opponent"] == "bot" and row["encoding"] == encoding and row["rules"] == rules,
            f"{seed}: incompatible engine",
        )
        actions = row["actions"]
        check(
            isinstance(actions, list)
            and type(row["decisions"]) is int
            and 1 <= len(actions) == row["decisions"] <= 4096,
            f"{seed}: size",
        )
        for i, a in enumerate(actions):
            check(
                isinstance(a, list)
                and len(a) == 4
                and all(type(n) is int for n in a)
                and a[0] == seat
                and 0 <= a[1] < 128
                and 0 <= a[2] < 36
                and 0 <= a[3] < 4,
                f"{seed}/{i}: bad action",
            )
        check(
            type(row["victory"]) is bool
            and isinstance(row["seats"], list)
            and len(row["seats"]) == SEATS,
            f"{seed}: bad result",
        )
        rows[seed] = row
    check(len(rows) == GAMES, f"Expected exactly {GAMES} distinct seeds")
    return rows


def replay(env, row):
    seed, seat = row["seed"], row["learner_seat"]
    frame, actor, info = env.reset(seed)
    check(info["seed"] == seed and info["start_round"] == 1, f"{seed}: bad start")
    done = False
    for i, (expected, *action) in enumerate(row["actions"]):
        check(
            not done and actor == expected and _legal(frame, tuple(action)),
            f"{seed}/{i}: unexpected decision",
        )
        frame, actor, _, done, info = env.step(*action)
        check(info["exec_ok"], f"{seed}/{i}: failed execution")
    check(done, f"{seed}: incomplete match")
    outcomes = score_terminal(frame, seat, info, SEATS)
    check(
        json.dumps([asdict(o) for o in outcomes], sort_keys=True)
        == json.dumps(row["seats"], sort_keys=True, allow_nan=False)
        and info["victory"] == row["victory"],
        f"{seed}: settlement mismatch",
    )
    result = outcomes[seat]
    return dict(
        seed=seed,
        seat=seat,
        alive=result.alive,
        boss=result.reached_boss,
        damage=result.damage,
        total=result.total_damage,
        win=row["victory"],
        actions=len(row["actions"]),
    )


def verify(path):
    mode, rules, encoding = pinned_competitive_mode()
    with path.open("rb") as f:
        raw = f.read(4 * 1024 * 1024 + 1).replace(b"\r\n", b"\n")
        check(len(raw) <= 4 * 1024 * 1024 and not f.read(1), "File exceeds 4 MiB")
    rows = validate(raw, rules, encoding)
    games = []
    for seat in range(SEATS):
        with closing(
            StrongholdTacticalEnv(
                mode, controlled_seats=(seat,), exact_engine=True, wait_full_match=True
            )
        ) as env:
            for seed in range(START + seat, START + GAMES, SEATS):
                games.append(replay(env, rows[seed]))
                print(f"{len(games):02}/{GAMES}  {seed} OK", flush=True)
    games.sort(key=lambda game: game["seed"])
    return dict(sha256=hashlib.sha256(raw).hexdigest(), rules=rules, encoding=encoding, games=games)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path)
    parser.add_argument("--out", type=Path, help="Save a verified summary to a new file")
    args = parser.parse_args()
    report = verify(args.receipt)
    games = report["games"]
    share = sum(
        g["damage"] / g["total"] for g in games if g["total"] and g["alive"] and g["boss"]
    ) / len(games)
    print(
        f"Alive {sum(g['alive'] for g in games)}/{GAMES}, "
        f"mean share {share:.4%}, team wins {sum(g['win'] for g in games)}/{GAMES}"
    )
    print(f"SHA256 (LF) {report['sha256']}")
    if args.out:
        with args.out.open("x", encoding="utf-8", newline="\n") as f:
            print(json.dumps(report, indent=2), file=f)


if __name__ == "__main__":
    main()
