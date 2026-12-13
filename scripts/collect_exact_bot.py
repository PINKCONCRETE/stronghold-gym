"""Export complete frozen-Node Bot matches with visible masks and personal R2 critic targets."""

import argparse
import json
import subprocess
import tempfile
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path

import numpy as np

from ash_core.shard_metadata import COMMAND_ENCODING, CONTENT_IDS, TACTICAL_ENCODING
from ash_core.tactical_schema import TACTICAL_BIN_BYTES
from ash_rl.competitive_ppo import EVAL_SEED_START
from ash_rl.competitive_rollout import pinned_competitive_mode
from ash_rl.human_replay_import import _factors
from ash_rl.run_manifest import encoding_hash, file_hash
from ash_rl.tactical_eval import rule_fingerprint

WORKER = Path(__file__).with_name("exact_bot_match.mjs")


def simulate(request):
    packet = subprocess.run(
        ["node", str(WORKER)],
        input=json.dumps(request).encode(),
        stdout=subprocess.PIPE,
        check=True,
    ).stdout
    header, raw = packet.split(b"\n", 1)
    game = json.loads(header)
    if len(raw) != len(game["rows"]) * TACTICAL_BIN_BYTES:
        raise ValueError("Frame count differs from the action count")
    return game, raw


def simulate_games(seeds, request, workers, verify):
    """Keep at most one ready binary match per worker, ordered by seed."""

    def collect(seed):
        job = request | {"seed": seed, "record": True}
        game, raw = simulate(job)
        if verify:
            control, _ = simulate(job | {"record": False})
            for field in ("settlement", "rng"):
                if game[field] != control[field]:
                    raise ValueError(f"Recorder changes {field} in seed {seed}")
        return seed, game, raw

    seeds = iter(seeds)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending = deque()
        for seed in seeds:
            pending.append(pool.submit(collect, seed))
            if len(pending) == workers:
                yield pending.popleft().result()
        while pending:
            yield pending.popleft().result()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--games", type=int, default=4)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument(
        "--extended-actions",
        action="store_true",
        help="Verify the command target and capture explicit offer and personal choices",
    )
    p.add_argument("--seed", type=int, default=88001)
    p.add_argument("--rehearsal", type=int, default=2)
    p.add_argument(
        "--verify-teacher",
        action="store_true",
        help="Replay without recording and compare settlement and RNG",
    )
    p.add_argument(
        "--command-actions",
        action="store_true",
        help="Collect the separately versioned legal command macro",
    )
    args = p.parse_args()
    if args.command_actions:
        args.extended_actions = True
    if not (
        0 < args.seed < args.seed + args.games <= EVAL_SEED_START
        and 0 <= args.rehearsal <= 8
        and args.workers > 0
    ):
        p.error("Invalid game count, seed range or rehearsal count")
    if args.out.exists():
        p.error("Choose a new output directory")
    mode, competitive_rules, encoding = pinned_competitive_mode()
    mode = mode.model_copy(
        update={"teammate_strategies": ("legacy",), "mode_id": "mode_multi_abyss"}
    )
    metadata = dict(
        source="bot",
        teacher="legacy",
        rehearsal=args.rehearsal,
        schema_version=COMMAND_ENCODING if args.command_actions else TACTICAL_ENCODING,
        rules=rule_fingerprint(mode),
        competitive_rules=competitive_rules,
        encoding=encoding_hash(True) if args.command_actions else encoding,
        visibility="visible",
        objective="personal_v1_R2",
        gamma=1,
        mode=mode.model_dump(mode="json"),
        content_ids=[[mode.game_version, CONTENT_IDS[mode.game_version]]],
        collector_sha256=file_hash(WORKER),
        teacher_sha256=file_hash(WORKER.with_name("teacher_match.mjs")),
        extended_actions=args.extended_actions,
        verified_control=args.verify_teacher,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.out.parent) as tmp:
        shard = Path(tmp) / "shard"
        shard.mkdir()
        with ExitStack() as stack:
            files = {
                name: stack.enter_context((shard / name).open("wb"))
                for name in (
                    "obs_bin.u8",
                    "actions.i64",
                    "ret_coop.f32",
                    "ret_comp.f32",
                    "rows.jsonl",
                    "matches.jsonl",
                )
            }
            offset = 0
            request = dict(
                mode=metadata["mode"],
                loadout=mode.resolved_loadout(),
                diy=mode.resolved_diy(),
                rehearsal=args.rehearsal,
                extended_actions=args.extended_actions,
                command_actions=args.command_actions,
            )
            for seed, game, raw in simulate_games(
                range(args.seed, args.seed + args.games), request, args.workers, args.verify_teacher
            ):
                result = game["settlement"]
                seats = {r["seat"]: r for r in result["players"]}
                total_damage = sum(r["stats"]["bossDamage"] for r in seats.values())
                actions, survival, shares = [], [], []
                rows = game.pop("rows")
                for i, (seat, rnd, *action) in enumerate(rows):
                    frame = memoryview(raw)[i * TACTICAL_BIN_BYTES : (i + 1) * TACTICAL_BIN_BYTES]
                    actions.append(_factors(action, frame))
                    outcome = seats[seat]
                    survival.append(float(outcome["alive"]))
                    shares.append(
                        outcome["stats"]["bossDamage"] / total_damage
                        if outcome["alive"] and total_damage
                        else 0.0
                    )
                    provenance = dict(match_id=f"bot:{seed}", source="bot", seat=seat, round=rnd)
                    files["rows.jsonl"].write(json.dumps(provenance).encode() + b"\n")
                files["obs_bin.u8"].write(raw)
                for name, values, dtype in (
                    ("actions.i64", actions, "<i8"),
                    ("ret_coop.f32", survival, "<f4"),
                    ("ret_comp.f32", shares, "<f4"),
                ):
                    files[name].write(np.asarray(values, dtype=dtype).tobytes())
                game.update(seed=seed, start=offset, count=len(rows))
                offset += len(rows)
                files["matches.jsonl"].write(json.dumps(game).encode() + b"\n")
                print(
                    f"seed={seed} labels={len(rows)} rounds={result['roundsPassed']} "
                    f"victory={result['victory']}",
                    flush=True,
                )
        metadata.update(seed_start=args.seed, games=args.games, total_samples=offset)
        (shard / "meta.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        shard.rename(args.out)


if __name__ == "__main__":
    main()
