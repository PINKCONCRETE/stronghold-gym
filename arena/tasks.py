"""Build static practice results from the bundled StrongholdBench decision points."""

import json
from contextlib import closing

import torch

from ash_core.tactical_schema import unpack_tactical_binary_batch
from ash_rl.stronghold_bench import SUITE, DecisionPoint, replay, score

# Only these actions are compared on the website. This is not an optimality proof.
ACTIONS = {
    "facing": [(p, slot, d) for p, slot in [(48, 10), (47, 2)] for d in (1, 2, 3)],
    "economy": [(p, 0, 0) for p in (0, 5, 6)],
    "alliance_defense": [(p, 0, 0) for p in (63, 55, 56, 57, 58)],
    "r14_equip": [(36, target, 0) for target in range(10, 18)],
}


def capture():
    suite = json.loads(SUITE.read_bytes())
    version = (
        SUITE.parents[2] / "third_party/stronghold-protocol/data/versions/act3autochess-v3_1_1"
    )
    units_by_id = json.loads((version / "chess.json").read_bytes())
    items_by_id = json.loads((version / "items.json").read_bytes())
    result = {}
    for name, actions in ACTIONS.items():
        point = DecisionPoint.model_validate(suite[name]["point"])
        with closing(point.environment()) as env:
            options = []
            for action in actions:
                frame, seat = replay(env, point)
                own = env.decision_state()["own"]
                pieces = sorted(own["board"], key=lambda b: (b["kind"] == "token", b["uid"]))
                units = [
                    dict(
                        slot=(u["row"] - 9) * 9 + u["col"] - 2,
                        name=units_by_id[u["id"]]["name"],
                        gold=u["golden"],
                        direction=u["dir"].lower(),
                    )
                    for u in pieces
                ]
                raw = unpack_tactical_binary_batch(frame[None], torch.device("cpu"))
                layout = "".join(
                    "m" if v[2] else "r" if v[3] else "-" for v in raw["tile_tokens"][0].tolist()
                )
                outcome = score(env, name, point.start_round, seat, frame, action)
                if not outcome["valid"]:
                    raise ValueError((name, action, "invalid action"))
                options.append(
                    dict(action=action, score=outcome["score"], funds=outcome.get("funds"))
                )
        result[name] = dict(
            seed=point.seed,
            state=point.state_hash,
            round=point.start_round,
            seat=seat,
            layout=layout,
            units=units,
            item=items_by_id[own["temp"][4]["id"]]["name"] if name == "r14_equip" else None,
            first_offer=units_by_id[own["shop"]["slots"][0]["id"]]["name"]
            if name == "economy"
            else None,
            funds=own["funds"],
            upgrade=own["shop"]["upgradePrice"],
            options=options,
        )
    return result


if __name__ == "__main__":
    print(json.dumps(capture(), indent=2, allow_nan=False))
