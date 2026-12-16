"""Stronghold Gym public 32-game panel. Run with the pinned CPU environment."""

import argparse
import json
from contextlib import closing
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from ash_core import tactical_schema as tac
from ash_rl.competitive_rollout import pinned_competitive_mode
from ash_rl.personal_outcome import score_terminal
from ash_rl.stronghold_bench import _legal
from ash_sim.tactical_env import StrongholdTacticalEnv

START = 2_061_216_000
GAMES = 32
SEATS = 4


def decide(obs, formation):
    """Two policies with the same shop and equipment rules, different placement.
    Your policy receives only the current public observation. Indices are zero-based.
    """
    legal = np.flatnonzero(obs["primary_mask"]).tolist()
    g = obs["global_vec"]
    cards = obs["shop_tokens"]
    units = obs["unit_tokens"]
    tiles = obs["tile_tokens"]
    choices = obs["choice_tokens"]
    # Required strategy, event and reward choices. 127 can also be a sixth shop slot.
    picks = [i for i in legal if i >= 64 and (g[30] or not g[6])]
    if picks:

        def value(i):
            row = choices[i - 64]
            return row[7] - row[9] + row[14] + row[15] + row[11] / 4 - row[10]

        return max(picks, key=value), 0, 0

    # Use an empty legal tile. Both policies face right, one fills the first
    # available tile, the other places melee slightly ahead of ranged units.
    for p in legal:
        if 37 <= p < 47:
            allowed = np.flatnonzero(obs["place_tile_mask"][p - 37]).tolist()
            empty = [tile for tile in allowed if not tiles[tile, 21]]
            if empty:
                if formation == "scan":
                    return p, empty[0], 0
                x = 2 if units[p - 37, 16] else 4
                tile = min(empty, key=lambda t: abs(t % 9 - x) + abs(t // 9 - 1.5))
                return p, tile, 0

    for p in legal:
        if 32 <= p < 37:
            targets = np.flatnonzero(obs["equip_target_mask"][p - 32]).tolist()
            board = [i for i in targets if i >= 10]
            if board:
                return p, max(board, key=lambda i: units[i, 21] + units[i, 6]), 0

    # Complete promotions, fill the formation, then upgrade and look for pairs.
    offers = [i for i in legal if i < 5 and cards[i, 1]]
    upgrades = [i for i in offers if cards[i, 19]]
    if upgrades:
        return upgrades[0], 0, 0
    if 6 in legal and g[19] >= 0.5:
        return 6, 0, 0
    if offers and (g[19] < g[20] or any(cards[i, 18] > 0 for i in offers)):
        best = max(offers, key=lambda i: 3 * cards[i, 18] + cards[i, 20] + cards[i, 13])
        return best, 0, 0
    if 6 in legal:
        return 6, 0, 0
    for i in legal:
        if i < 5 and cards[i, 2] and g[22] < 0.6:
            return i, 0, 0
    if 5 in legal and g[10] >= 0.08 and g[28] < 0.6:
        return 5, 0, 0
    return (63 if 63 in legal else legal[0]), 0, 0


def episode(env, seed, seat, rules, encoding, policy):
    frame, actor, info = env.reset(seed)
    if info["seed"] != seed or info["start_round"] != 1:
        raise ValueError("Expected an exact R1 start")
    if policy == "custom":
        import agent

        if hasattr(agent, "reset"):
            agent.reset()
    actions = []
    for _ in range(4096):
        fields = tac.unpack_tactical_binary_batch(frame[None], torch.device("cpu"))
        obs = {k: v[0].numpy() for k, v in fields.items()}
        if policy == "custom":
            candidate = tuple(agent.act(obs))
            if len(candidate) != 3 or not all(
                type(n) is int or isinstance(n, np.integer) for n in candidate
            ):
                raise ValueError("Expected three integer action fields")
            action = tuple(map(int, candidate))
            if not (0 <= action[1] < 36 and 0 <= action[2] < 4):
                raise ValueError("slot or direction out of bounds")
        else:
            action = decide(obs, policy)
        if actor != seat or not _legal(frame, action):
            raise RuntimeError((seed, actor, action, "not in action mask"))
        actions.append([actor, *action])
        frame, actor, _, done, info = env.step(*action)
        if not info["exec_ok"]:
            raise RuntimeError((seed, action, info.get("exec_error")))
        if done:
            outcomes = score_terminal(frame, seat, info, SEATS)
            return dict(
                seed=seed,
                learner_seat=seat,
                opponent="bot",
                seats=[asdict(o) for o in outcomes],
                victory=info["victory"],
                decisions=len(actions),
                actions=actions,
                controlled_seats=[seat],
                rules=rules,
                encoding=encoding,
            )
    raise RuntimeError("Decision limit exceeded")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", choices=["center", "scan", "custom"], default="center")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true", help="One match, not eligible for ranking")
    args = parser.parse_args()
    mode, rules, encoding = pinned_competitive_mode()
    args.out.parent.mkdir(exist_ok=True, parents=True)
    with args.out.open("x", encoding="utf-8", newline="\n") as stream:
        for seat in range(1 if args.smoke else SEATS):
            with closing(
                StrongholdTacticalEnv(
                    mode, controlled_seats=(seat,), exact_engine=True, wait_full_match=True
                )
            ) as env:
                for offset in range(seat, 1 if args.smoke else GAMES, SEATS):
                    record = episode(env, START + offset, seat, rules, encoding, args.policy)
                    print(
                        json.dumps(record, separators=(",", ":"), allow_nan=False),
                        file=stream,
                        flush=True,
                    )
                    row = record["seats"][seat]
                    print(
                        record["seed"],
                        seat,
                        record["decisions"],
                        row["alive"],
                        row["damage"],
                        record["victory"],
                        flush=True,
                    )


if __name__ == "__main__":
    main()
