"""Official Stronghold-Protocol sp-ai/1 stdio external AI adapter for live browser watching.

Launch Stronghold-Protocol's live PixiJS/Spine browser server with our RL policy in seat 1:

    $env:SP_BOT_STRATEGY_SEATS = '1:external'
    $env:SP_EXTERNAL_AI_TRANSPORT = 'stdio'
    $env:SP_EXTERNAL_AI_MODE = 'direct'
    $env:SP_EXTERNAL_AI_COMMAND = '["uv","run","ash-serve-ai","--checkpoint","runs/latest.pt"]'
    npm.cmd start
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ash_core.actions import (
    ACTION_AUTO_EQUIP,
    ACTION_DEPLOY_BENCH_BASE,
    ACTION_DESTROY_EQUIP_BASE,
    ACTION_END_PREP_READY,
    ACTION_FREEZE,
    ACTION_PICK_OPTION_BASE,
    ACTION_REFRESH,
    ACTION_SELL_BENCH_BASE,
    ACTION_SELL_BOARD_BASE,
    ACTION_UPGRADE,
    BOND_FEAT_DIM,
    CHOICE_FEAT_DIM,
    GLOBAL_DIM,
    NUM_BOND_SLOTS,
    NUM_CHOICE_SLOTS,
    NUM_GLOBAL_IDS,
    NUM_RICH_ACTIONS,
    NUM_SHOP_SLOTS,
    NUM_TEAMMATE_SLOTS,
    NUM_UNIT_SLOTS,
    SHOP_FEAT_DIM,
    TEAMMATE_FEAT_DIM,
    UNIT_FEAT_DIM,
)
from ash_rl.baselines import HeuristicStrongholdPolicy, RichPolicy
from ash_rl.live_state import hash_entity_id
from ash_rl.visualizer import _TorchCheckpointPolicy

_OPTION_TYPES = {"g.band", "g.choice", "g.reward", "g.offer", "g.commandChoice"}


def _encode_sp_observation(
    obs: dict[str, Any],
) -> tuple[dict[str, NDArray[Any]], dict[int, dict[str, Any]]]:
    """Convert an sp-ai/1 observation into our v2 122-token entity dict + action_id->intent map."""
    pub = obs.get("public") or {}
    own = obs.get("private") or {}
    digest = obs.get("digest") or {}
    ctx = obs.get("context") or {}
    kind = str(ctx.get("kind") or "prep")
    actions: list[dict[str, Any]] = list(digest.get("actions") or [])

    global_vec = np.zeros(GLOBAL_DIM, dtype=np.float32)
    global_ids = np.zeros(NUM_GLOBAL_IDS, dtype=np.int64)
    bond_tokens = np.zeros((NUM_BOND_SLOTS, BOND_FEAT_DIM), dtype=np.float32)
    bond_ids = np.zeros(NUM_BOND_SLOTS, dtype=np.int64)
    bond_mask = np.zeros(NUM_BOND_SLOTS, dtype=np.int8)
    shop_tokens = np.zeros((NUM_SHOP_SLOTS, SHOP_FEAT_DIM), dtype=np.float32)
    shop_ids = np.zeros(NUM_SHOP_SLOTS, dtype=np.int64)
    shop_mask = np.zeros(NUM_SHOP_SLOTS, dtype=np.int8)
    unit_tokens = np.zeros((NUM_UNIT_SLOTS, UNIT_FEAT_DIM), dtype=np.float32)
    unit_ids = np.zeros(NUM_UNIT_SLOTS, dtype=np.int64)
    unit_mask = np.zeros(NUM_UNIT_SLOTS, dtype=np.int8)
    choice_tokens = np.zeros((NUM_CHOICE_SLOTS, CHOICE_FEAT_DIM), dtype=np.float32)
    choice_ids = np.zeros(NUM_CHOICE_SLOTS, dtype=np.int64)
    choice_mask = np.zeros(NUM_CHOICE_SLOTS, dtype=np.int8)
    teammate_tokens = np.zeros((NUM_TEAMMATE_SLOTS, TEAMMATE_FEAT_DIM), dtype=np.float32)
    teammate_ids = np.zeros(NUM_TEAMMATE_SLOTS, dtype=np.int64)
    teammate_mask = np.zeros(NUM_TEAMMATE_SLOTS, dtype=np.int8)
    action_mask = np.zeros(NUM_RICH_ACTIONS, dtype=np.int8)
    intent_map: dict[int, dict[str, Any]] = {}

    round_idx = max(1, int(pub.get("round") or 1))
    gold = max(0, int(own.get("funds") or 0))
    shop = own.get("shop") or {}
    shop_level = max(1, min(6, int(shop.get("level") or 1)))
    upgrade_cost = max(0, int(shop.get("upgradePrice") or 0))
    hp = max(0, int(own.get("lp") or 0))
    board = [u for u in (own.get("board") or []) if u]
    hand = [u for u in (own.get("hand") or []) if u]

    global_vec[0] = round_idx / 15.0
    global_vec[1] = 1.0 if round_idx >= 14 else 0.0
    global_vec[2] = 1.0
    global_vec[3] = 1.0 if len(pub.get("players") or []) > 1 else 0.0
    global_vec[4] = 1.0 if kind == "band" else 0.0
    global_vec[5] = 1.0 if kind == "card" else 0.0
    global_vec[6] = 1.0 if kind == "prep" else 0.0
    global_vec[10] = min(2.0, gold / 50.0)
    global_vec[11] = shop_level / 6.0
    global_vec[12] = min(2.0, upgrade_cost / 15.0)
    global_vec[16] = min(2.0, hp / 45.0)
    global_vec[19] = len(board) / 8.0
    global_vec[20] = max(1, int(own.get("deployCap") or 8)) / 8.0
    global_vec[21] = len(hand) / 10.0

    for idx, b in enumerate((own.get("bonds") or [])[:NUM_BOND_SLOTS]):
        if not b:
            continue
        bond_mask[idx] = 1
        bond_tokens[idx, 0] = 1.0
        bond_tokens[idx, 3] = min(1.0, float(b.get("count") or 0) / 9.0)
        bond_tokens[idx, 4] = min(1.0, float(b.get("tier") or 0) / 4.0)

    option_actions = [a for a in actions if (a.get("intent") or {}).get("t") in _OPTION_TYPES]
    for idx, act in enumerate(option_actions[:NUM_CHOICE_SLOTS]):
        act_id = ACTION_PICK_OPTION_BASE + idx
        action_mask[act_id] = 1
        intent_map[act_id] = dict(act["intent"])
        choice_mask[idx] = 1
        choice_tokens[idx, 0] = 1.0
        choice_tokens[idx, 23] = 1.0

    if kind == "prep":
        for act in actions:
            intent = act.get("intent") or {}
            t = str(intent.get("t") or "")
            if t == "g.buy":
                slot = int(intent.get("slot", -1))
                if 0 <= slot < NUM_SHOP_SLOTS:
                    action_mask[slot] = 1
                    intent_map[slot] = dict(intent)
                elif slot == NUM_SHOP_SLOTS and not option_actions:
                    aid = ACTION_PICK_OPTION_BASE + NUM_CHOICE_SLOTS - 1
                    action_mask[aid] = 1
                    intent_map[aid] = dict(intent)
            elif t == "g.refresh":
                action_mask[ACTION_REFRESH] = 1
                intent_map[ACTION_REFRESH] = dict(intent)
            elif t == "g.levelUp":
                action_mask[ACTION_UPGRADE] = 1
                intent_map[ACTION_UPGRADE] = dict(intent)
            elif t == "g.freeze":
                action_mask[ACTION_FREEZE] = 1
                intent_map[ACTION_FREEZE] = dict(intent)
            elif t == "g.equip" and ACTION_AUTO_EQUIP not in intent_map:
                action_mask[ACTION_AUTO_EQUIP] = 1
                intent_map[ACTION_AUTO_EQUIP] = dict(intent)
            elif t == "g.ready":
                action_mask[ACTION_END_PREP_READY] = 1
                intent_map[ACTION_END_PREP_READY] = dict(intent)

        for idx, s in enumerate((shop.get("slots") or [])[: NUM_SHOP_SLOTS + 1]):
            if not s or s.get("sold"):
                continue
            price = int(s.get("price") or 0)
            tier = int(s.get("tier") or 1)
            if idx == NUM_SHOP_SLOTS:
                if not option_actions:
                    choice_mask[-1] = 1
                    choice_ids[-1] = hash_entity_id(s.get("id"))
                    choice_tokens[-1, [0, 10, 11, 14, 23]] = [
                        1,
                        price / 10,
                        tier / 6,
                        1,
                        action_mask[-1],
                    ]
                continue
            shop_mask[idx] = 1
            shop_tokens[idx, 0] = 1.0
            shop_tokens[idx, 1] = 1.0 if s.get("kind") == "item" else 0.0
            shop_tokens[idx, 2] = 1.0 if s.get("frozen") else 0.0
            shop_tokens[idx, 3] = tier / 6.0
            shop_tokens[idx, 4] = price / 6.0
            shop_tokens[idx, 5] = 1.0 if price <= gold else 0.0
            shop_tokens[idx, 27] = float(action_mask[idx])

        for idx, p in enumerate((own.get("hand") or [])[:10]):
            if not p:
                continue
            unit_mask[idx] = 1
            unit_tokens[idx, 0] = 1.0
            unit_tokens[idx, 1] = 1.0
            unit_tokens[idx, 4] = 1.0 if p.get("kind") == "chess" else 0.0
            uid = p.get("uid")
            for act in actions:
                intent = act.get("intent") or {}
                if intent.get("uid") != uid:
                    continue
                if (
                    intent.get("t") in {"g.sell", "g.destroy"}
                    and (ACTION_SELL_BENCH_BASE + idx) not in intent_map
                ):
                    action_mask[ACTION_SELL_BENCH_BASE + idx] = 1
                    intent_map[ACTION_SELL_BENCH_BASE + idx] = dict(intent)
                elif (
                    idx < 5
                    and intent.get("t") == "g.move"
                    and (intent.get("to") or {}).get("area") == "board"
                    and (ACTION_DEPLOY_BENCH_BASE + idx) not in intent_map
                ):
                    action_mask[ACTION_DEPLOY_BENCH_BASE + idx] = 1
                    intent_map[ACTION_DEPLOY_BENCH_BASE + idx] = dict(intent)

        for idx, p in enumerate((own.get("board") or [])[:8]):
            if not p:
                continue
            slot = 10 + idx
            unit_mask[slot] = 1
            unit_tokens[slot, 0] = 1.0
            unit_tokens[slot, 2] = 1.0
            unit_tokens[slot, 4] = 1.0
            uid = p.get("uid")
            for act in actions:
                intent = act.get("intent") or {}
                if (
                    intent.get("uid") == uid
                    and intent.get("t") == "g.sell"
                    and (ACTION_SELL_BOARD_BASE + idx) not in intent_map
                ):
                    action_mask[ACTION_SELL_BOARD_BASE + idx] = 1
                    intent_map[ACTION_SELL_BOARD_BASE + idx] = dict(intent)

        for idx, p in enumerate((own.get("temp") or [])[:5]):
            if not p:
                continue
            slot = 18 + idx
            unit_mask[slot] = 1
            unit_tokens[slot, 0] = 1.0
            unit_tokens[slot, 3] = 1.0
            uid = p.get("uid")
            for act in actions:
                intent = act.get("intent") or {}
                if (
                    intent.get("uid") == uid
                    and intent.get("t") == "g.destroy"
                    and (ACTION_DESTROY_EQUIP_BASE + idx) not in intent_map
                ):
                    action_mask[ACTION_DESTROY_EQUIP_BASE + idx] = 1
                    intent_map[ACTION_DESTROY_EQUIP_BASE + idx] = dict(intent)

    own_pid = own.get("playerId")
    others = [pl for pl in (pub.get("players") or []) if pl.get("playerId") != own_pid]
    for idx, pl in enumerate(others[:NUM_TEAMMATE_SLOTS]):
        teammate_mask[idx] = 1
        teammate_tokens[idx, 0] = 1.0
        teammate_tokens[idx, 1] = 1.0 if pl.get("alive") else 0.0
        teammate_tokens[idx, 2] = min(2.0, float(pl.get("lp") or 0) / 45.0)
        teammate_tokens[idx, 4] = float(pl.get("level") or 1) / 6.0
        teammate_tokens[idx, 5] = float(pl.get("deployCount") or 0) / 8.0

    if not np.any(action_mask):
        action_mask[ACTION_END_PREP_READY] = 1

    packed: dict[str, NDArray[Any]] = {
        "global_vec": global_vec,
        "global_ids": global_ids,
        "bond_tokens": bond_tokens,
        "bond_ids": bond_ids,
        "bond_mask": bond_mask,
        "shop_tokens": shop_tokens,
        "shop_ids": shop_ids,
        "shop_mask": shop_mask,
        "unit_tokens": unit_tokens,
        "unit_ids": unit_ids,
        "unit_mask": unit_mask,
        "choice_tokens": choice_tokens,
        "choice_ids": choice_ids,
        "choice_mask": choice_mask,
        "teammate_tokens": teammate_tokens,
        "teammate_ids": teammate_ids,
        "teammate_mask": teammate_mask,
        "action_mask": action_mask,
    }
    return packed, intent_map


def decide_sp_ai(
    obs: dict[str, Any],
    policy: RichPolicy,
    rng: np.random.Generator,
) -> dict[str, Any]:
    """Handle one sp-ai/1 message (hello, plan mode, or direct RL intent mode)."""
    version = str(obs.get("v") or "sp-ai/1")
    req_id = obs.get("id")

    if obs.get("type") == "hello":
        knowledge = obs.get("knowledge") or {}
        return {
            "v": version,
            "id": req_id,
            "type": "hello",
            "knowledgeVersion": knowledge.get("version"),
        }

    ctx = obs.get("context") or {}
    if ctx.get("mode") == "plan":
        actions = (obs.get("digest") or {}).get("actions") or []
        choice = None
        if ctx.get("kind") != "prep":
            for a in actions:
                if (a.get("intent") or {}).get("t") in _OPTION_TYPES:
                    choice = a.get("id")
                    break
        plan: dict[str, Any] = {"economy": {"maxRefreshes": 8, "freezeSearch": False}}
        if choice is not None:
            plan["choice"] = choice
        return {"v": version, "id": req_id, "plan": plan}

    packed, intent_map = _encode_sp_observation(obs)
    act_id = int(policy.select_action(packed, rng))
    chosen_intent = intent_map.get(act_id)
    if chosen_intent is None:
        own = obs.get("private") or {}
        if own.get("canReady"):
            chosen_intent = {"t": "g.ready", "ready": True}
    done = chosen_intent is None or chosen_intent.get("t") == "g.ready"
    return {
        "v": version,
        "id": req_id,
        "intents": [chosen_intent] if chosen_intent is not None else [],
        "done": done,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="ash-serve-ai",
        description="Serve a Stronghold RL policy over Stronghold-Protocol sp-ai/1 stdio NDJSON.",
    )
    parser.add_argument("--policy", choices=["heuristic", "ppo"], default="heuristic")
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--deterministic", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    policy: RichPolicy
    if args.checkpoint is not None:
        if not args.checkpoint.exists():
            msg = f"Checkpoint not found: {args.checkpoint}"
            raise FileNotFoundError(msg)
        policy = _TorchCheckpointPolicy(args.checkpoint, deterministic=args.deterministic)
    else:
        policy = HeuristicStrongholdPolicy()

    rng = np.random.default_rng(args.seed)
    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            obs = json.loads(line)
            reply = decide_sp_ai(obs, policy, rng)
            sys.stdout.write(json.dumps(reply, ensure_ascii=False) + "\n")
            sys.stdout.flush()
        except Exception as exc:
            print(f"[ash-serve-ai] error: {exc}", file=sys.stderr, flush=True)
            sys.exit(1)


if __name__ == "__main__":
    main()
