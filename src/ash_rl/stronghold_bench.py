"""Replay pinned tactical decision points and score one decision on the exact engine."""

from __future__ import annotations

import argparse
import hashlib
import json
from contextlib import closing
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, Field

from ash_core import tactical_schema as tac
from ash_core.config import DEFAULT_GAME_VERSION, ModeConfig
from ash_rl.tactical_eval import rule_fingerprint
from ash_sim.tactical_env import ExactRuntime, StrongholdTacticalEnv, tactical_mode

Action = tuple[int, int, int]
SUITE = Path(__file__).with_name("stronghold_bench.json")


class UnreachedRoundError(ValueError):
    """The Bot opening did not reach the requested handover round."""


class DecisionPoint(BaseModel):
    mode: ModeConfig
    seed: int = Field(ge=1, le=0xFFFFFFFF)
    start_round: int = Field(ge=1, le=14)
    seats: tuple[int, ...]
    prefix: list[tuple[int, int, int, int]]
    rule_fingerprint: str
    state_hash: str

    def environment(self, runtime: ExactRuntime = "fast") -> StrongholdTacticalEnv:
        supported = self.mode.game_version == DEFAULT_GAME_VERSION
        return StrongholdTacticalEnv(
            mode=self.mode,
            exact_engine=True,
            runtime=runtime if supported else None,
            parallel_fields=2 if supported and runtime == "fast" and self.mode.num_seats > 1 else 0,
            controlled_seats=self.seats,
            wait_full_match=True,
            start_round=self.start_round,
        )


def _state_hash(obs: NDArray[np.uint8], state: dict[str, Any]) -> str:
    digest = hashlib.sha256(bytes.fromhex(state["digest"]))
    digest.update(obs.tobytes())
    return digest.hexdigest()


def _legal(obs: NDArray[np.uint8], action: Action) -> bool:
    p, slot, direction = action
    fields = tac.unpack_tactical_observation(obs)
    if not 0 <= p < tac.TACTICAL_NUM_PRIMARY or not fields["primary_mask"][p]:
        return False
    if tac.is_place_primary(p):
        return (
            0 <= direction < tac.TACTICAL_NUM_DIRS
            and 0 <= slot < tac.TACTICAL_NUM_TILES
            and bool(fields["place_tile_mask"][p - tac.TACTICAL_PLACE_BASE, slot])
        )
    if tac.is_equip_primary(p):
        return 0 <= slot < tac.TACTICAL_NUM_PLACE_UNITS and bool(
            fields["equip_target_mask"][p - tac.TACTICAL_EQUIP_BASE, slot]
        )
    return True


def _walk(env: StrongholdTacticalEnv, point: DecisionPoint) -> tuple[NDArray[np.uint8], int]:
    obs, seat, info = env.reset(point.seed)
    if info["seed"] != point.seed:
        raise ValueError("Exact reset did not use the registered seed")
    if info["start_round"] != point.start_round:
        raise UnreachedRoundError("Exact reset did not reach the registered round")
    if point.prefix:
        # The first diagnostic read enables settlement capture in the exact worker.
        # Enable it before a replayed READY can cross into the next round.
        env.decision_state()
    for expected_seat, p, slot, direction in point.prefix:
        if expected_seat != seat or not _legal(obs, (p, slot, direction)):
            raise ValueError("Illegal action prefix or unexpected acting seat")
        obs, seat, _, done, info = env.step(p, slot, direction)
        if done or not info["exec_ok"]:
            raise ValueError("Action prefix did not reach a decision")
    return obs, seat


def capture(
    mode: ModeConfig,
    seed: int,
    seats: tuple[int, ...],
    start_round: int,
    prefix: list[tuple[int, int, int, int]],
) -> DecisionPoint:
    mode = tactical_mode(mode)
    point = DecisionPoint(
        mode=mode,
        seed=seed,
        start_round=start_round,
        seats=seats,
        prefix=prefix,
        rule_fingerprint=rule_fingerprint(mode),
        state_hash="",
    )
    with closing(point.environment()) as env:
        obs, _ = _walk(env, point)
        point.state_hash = _state_hash(obs, env.decision_state())
    return point


def replay(env: StrongholdTacticalEnv, point: DecisionPoint) -> tuple[NDArray[np.uint8], int]:
    if rule_fingerprint(point.mode) != point.rule_fingerprint:
        raise ValueError("Decision point rule fingerprint mismatch")
    obs, seat = _walk(env, point)
    if _state_hash(obs, env.decision_state()) != point.state_hash:
        raise ValueError("Decision point state hash mismatch")
    return obs, seat


def _advance_wave(
    env: StrongholdTacticalEnv, obs: NDArray[np.uint8], done: bool, info: dict[str, Any], rd: int
) -> dict[str, Any]:
    for _ in range(128):
        if done or info["round"] > rd:
            if info.get("match_errors") or info.get("sim_errors") or info.get("handler_errors"):
                raise RuntimeError("Engine fault during scoring")
            return info
        mask = tac.unpack_tactical_observation(obs)["primary_mask"]
        # Clear each remaining seat with READY, resolving mandatory drafts in index order.
        p = tac.TACTICAL_READY if mask[tac.TACTICAL_READY] else int(np.flatnonzero(mask)[0])
        obs, _, _, done, info = env.step(p)
        if not info["exec_ok"]:
            raise RuntimeError(f"Invalid scoring continuation: {info['exec_error']}")
    raise RuntimeError("Scoring continuation did not settle the wave")


def score(
    env: StrongholdTacticalEnv,
    name: str,
    rd: int,
    seat: int,
    obs: NDArray[np.uint8],
    action: Action,
) -> dict[str, Any]:
    if not _legal(obs, action):
        return {"score": None, "valid": False}
    before = env.decision_state()
    p, slot, direction = action
    if name == "r14_equip" and not tac.is_equip_primary(p):
        return {"score": None, "valid": False}
    if name == "facing":
        # Hold the formation fixed. Only a rotation in the carrier's current square is eligible.
        index = p - tac.TACTICAL_PLACE_BASE - tac.TACTICAL_NUM_BENCH
        if not 0 <= index < len(before["own"]["board"]) or not tac.is_place_primary(p):
            return {"score": None, "valid": False}
        pieces = sorted(before["own"]["board"], key=lambda u: (u["kind"] == "token", u["uid"]))
        piece = pieces[index]
        if piece["dir"] == ("RIGHT", "UP", "DOWN", "LEFT")[direction]:
            return {"score": None, "valid": False}
        if slot != (piece["row"] - 9) * 9 + piece["col"] - 2:
            return {"score": None, "valid": False}
    obs, _, _, done, info = env.step(*action)
    if not info["exec_ok"]:
        return {"score": None, "valid": False}
    if name == "economy":
        own = env.decision_state()["own"]
        level = before["own"]["shop"]["level"]
        price = before["own"]["shop"]["upgradePrice"]
        target = before["own"]["funds"] - price
        return {
            "valid": True,
            "score": int(
                p == tac.TACTICAL_UPGRADE
                and own["shop"]["level"] == level + 1
                and own["funds"] >= target
            ),
            "reserve_target": target,
            "funds": own["funds"],
        }
    info = _advance_wave(env, obs, done, info, rd)
    after = env.decision_state()
    if name == "r14_equip":
        return {"valid": True, "score": info["boss_pool_progress"]}
    if name == "facing":
        return {
            "valid": True,
            "score": after["stats"][seat]["dmgDealt"] - before["stats"][seat]["dmgDealt"],
        }
    if name != "alliance_defense":
        raise ValueError(f"Unknown puzzle {name}")
    allies = [i for i in range(len(before["stats"])) if i != seat]
    losses = sum(before["stats"][i]["lp"] - after["stats"][i]["lp"] for i in allies)
    settlement = after["settlement"]
    if not settlement or settlement["round"] != rd:
        raise RuntimeError("Missing exact wave settlement")
    return {"valid": True, "score": -losses, "ally_lp_lost": losses, "unite": settlement["unite"]}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    suite = json.loads(SUITE.read_bytes())
    parser.add_argument("--puzzle", choices=suite)
    parser.add_argument("--runtime", choices=("fast", "reference"), default="fast")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--action", type=int, nargs=3, metavar=("PRIMARY", "SLOT", "DIR"))
    group.add_argument("--checkpoint", type=Path)
    args = parser.parse_args(argv)
    if args.action and not args.puzzle:
        parser.error("--action requires --puzzle")
    model = None
    if args.checkpoint:
        import torch

        from ash_rl.tactical_model import load_tactical_policy

        device = torch.device("cpu")
        model = load_tactical_policy(args.checkpoint, device).eval()
    for name, entry in suite.items():
        if args.puzzle and args.puzzle != name:
            continue
        point = DecisionPoint.model_validate(entry["point"])
        with closing(point.environment(args.runtime)) as env:
            obs, seat = replay(env, point)
            a = args.action or entry["reference"]
            if model is not None:
                with torch.no_grad():
                    outputs = model(
                        tac.unpack_tactical_binary_batch(obs[None], device), deterministic=True
                    )
                a = outputs[0][0].tolist()
            result = score(env, name, point.start_round, seat, obs, (a[0], a[1], a[2]))
        print(
            json.dumps(
                {
                    "puzzle": name,
                    "objective": entry["objective"],
                    "seed": point.seed,
                    "state_hash": point.state_hash,
                    "action": a,
                    **result,
                },
                allow_nan=False,
            )
        )
