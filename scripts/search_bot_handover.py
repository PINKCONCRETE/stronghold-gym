"""Evaluate a public-board rotation in the original exact match after Bot handover."""

import argparse
import base64
import json
import random
from contextlib import closing
from pathlib import Path
from typing import Any

import torch
from search_pilot import Worker, policy_choice, search

from ash_core import tactical_schema as tac
from ash_core.config import MatchFormat, ModeConfig
from ash_core.shard_metadata import CONTENT_IDS, TACTICAL_ENCODING
from ash_rl.run_manifest import file_hash
from ash_rl.stronghold_bench import UnreachedRoundError, _advance_wave, _legal, capture, replay
from ash_rl.tactical_model import load_tactical_policy


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--round", type=int, choices=range(1, 10), default=3)
    parser.add_argument("--seed-start", type=int, default=52001)
    parser.add_argument("--seeds", type=int, default=8)
    args = parser.parse_args()
    if args.seeds <= 0 or not 1 <= args.seed_start <= 0xFFFFFFFF - args.seeds + 1:
        parser.error("Expected a nonempty range of positive uint32 seeds")
    torch.set_num_threads(2)
    model = load_tactical_policy(args.checkpoint, torch.device("cpu")).eval()
    mode = ModeConfig(
        match_format=MatchFormat.SOLO_STANDARD,
        mode_id="mode_single_5",
        num_seats=1,
        loadout_preset="default",
    )
    rows: list[dict[str, Any]] = []
    rng = random.Random(8021)
    with closing(Worker()) as worker:
        for seed in range(args.seed_start, args.seed_start + args.seeds):
            try:
                point = capture(mode, seed, (0,), args.round, [])
            except UnreachedRoundError:
                rows.append(dict(seed=seed, skipped="did not reach requested round"))
                continue
            with closing(point.environment()) as env:
                # The referee owns the private seed and digest. The teacher gets
                # only map, round, and the operator fields displayed to the player.
                _, _, reset = env.reset(seed)
                obs, seat = replay(env, point)
                own = env.decision_state()["own"]
                units = own["board"]
                if (
                    not units
                    or len(units) > 8
                    or any(u["kind"] != "chess" or u["items"] for u in units)
                ):
                    rows.append(dict(seed=seed, skipped="requires 1 to 8 unequipped operators"))
                    continue
                focus = units[0]
                board = dict(
                    stage=reset["stage_id"],
                    round=args.round,
                    units=[{k: u[k] for k in ("id", "row", "col", "dir")} for u in units],
                )
                teacher = search(worker, "facing", 4, board)
                index = sorted(u["uid"] for u in units).index(focus["uid"])
                tile = (focus["row"] - 9) * 9 + focus["col"] - 2
                primary = tac.TACTICAL_PLACE_BASE + tac.TACTICAL_NUM_BENCH + index
                choices = [[primary, tile, d] for d in range(tac.TACTICAL_NUM_DIRS)]
                assert all(_legal(obs, (p, s, d)) for p, s, d in choices)
                actions = dict(
                    search=teacher["action"][2],
                    bot_previous=("RIGHT", "UP", "DOWN", "LEFT").index(focus["dir"]),
                    random=rng.randrange(4),
                    ppo=policy_choice(model, base64.b64encode(obs.tobytes()).decode(), choices)[2],
                )
                outcomes = {}
                for direction in sorted(set(actions.values())):
                    replay(env, point)
                    before = env.decision_state()["stats"][seat]
                    new, _, _, done, info = env.step(primary, tile, direction)
                    if not info["exec_ok"]:
                        raise RuntimeError(info["exec_error"])
                    _advance_wave(env, new, done, info, args.round)
                    after = env.decision_state()["stats"][seat]
                    outcomes[direction] = dict(
                        lp_loss=after["lpLost"] - before["lpLost"],
                        leaks=after["leaks"] - before["leaks"],
                    )
                rows.append(
                    dict(
                        point=point.model_dump(mode="json"),
                        board=board,
                        choices=choices,
                        actions=actions,
                        estimates=teacher,
                        outcomes={k: outcomes[v] for k, v in actions.items()},
                    )
                )
    result = dict(
        content=CONTENT_IDS[mode.game_version],
        encoding=TACTICAL_ENCODING,
        checkpoint_sha256=file_hash(args.checkpoint),
        round=args.round,
        seed_start=args.seed_start,
        seeds=args.seeds,
        training_allowed=False,
        cases=rows,
    )
    args.out.write_text(
        json.dumps(result, separators=(",", ":"), allow_nan=False) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
