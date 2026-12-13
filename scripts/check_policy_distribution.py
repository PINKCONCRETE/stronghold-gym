"""Enumerate legal joint actions and check the sampled distribution on replay frames."""

import argparse
import json
import math
from collections import Counter
from contextlib import closing
from pathlib import Path

import numpy as np
import torch

from ash_core import tactical_schema as tac
from ash_rl.competitive_rollout import pinned_competitive_mode
from ash_rl.tactical_model import load_tactical_policy
from ash_sim.tactical_env import StrongholdTacticalEnv


def legal_actions(frame):
    obs = tac.unpack_tactical_binary_batch(frame[None], torch.device("cpu"))
    choices = []
    for p in obs["primary_mask"][0].nonzero().flatten().tolist():
        if tac.is_place_primary(p):
            mask = obs["place_tile_mask"][0, p - tac.TACTICAL_PLACE_BASE]
            choices.extend(
                (p, s, d)
                for s in mask.nonzero().flatten().tolist()
                for d in range(tac.TACTICAL_NUM_DIRS)
            )
        elif tac.is_equip_primary(p):
            mask = obs["equip_target_mask"][0, p - tac.TACTICAL_EQUIP_BASE]
            choices.extend((p, s, 0) for s in mask.nonzero().flatten().tolist())
        else:
            choices.append((p, 0, 0))
    return choices


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("policy", type=Path)
    parser.add_argument("replays", type=Path)
    args = parser.parse_args()
    mode, rules, encoding = pinned_competitive_mode()
    device = torch.device("cuda")
    actor = load_tactical_policy(args.policy, device, expected_encoding=encoding).eval()
    row = json.loads(args.replays.read_text().splitlines()[0])
    assert (row["rules"], row["encoding"]) == (rules, encoding)
    frames = []
    with closing(
        StrongholdTacticalEnv(
            mode, controlled_seats=row["controlled_seats"], wait_full_match=True, exact_engine=True
        )
    ) as env:
        frame, seat, info = env.reset(row["seed"])
        for i, (s, *a) in enumerate(row["actions"]):
            assert s == seat
            if i in {0, 5, 15, 30, 60, len(row["actions"]) - 1}:
                frames.append((i, info["round"], frame))
            frame, seat, _, _, info = env.step(*a)
            assert info["exec_ok"]
    for step, rnd, frame in frames:
        actions = legal_actions(frame)
        reference = None
        for precision in ("fp32", "tf32", "bf16", "fp16"):
            torch.manual_seed(2042 + step)
            torch.backends.cuda.matmul.allow_tf32 = precision == "tf32"
            with torch.autocast(
                "cuda",
                enabled=precision in ("bf16", "fp16"),
                dtype=torch.bfloat16 if precision == "bf16" else torch.float16,
            ):
                probs = []
                for start in range(0, len(actions), 128):
                    subset = actions[start : start + 128]
                    obs = tac.unpack_tactical_binary_batch(
                        np.repeat(frame[None], len(subset), axis=0), device
                    )
                    lp = actor(obs, actions=torch.tensor(subset, device=device))[1]
                    probs.extend(lp.double().exp().cpu().tolist())
                p = np.array(probs)
                assert abs(p.sum() - 1) < 0.001 and np.isfinite(p).all()
                if reference is None:
                    reference = p.copy()
                obs = tac.unpack_tactical_binary_batch(np.repeat(frame[None], 128, axis=0), device)
                counts = Counter()
                for _ in range(32):
                    counts.update(map(tuple, actor(obs)[0].cpu().tolist()))
                assert not (counts.keys() - set(actions))
                empirical = np.array([counts[a] / 4096 for a in actions])
                tv = np.abs(empirical - p).sum() / 2
                bound = np.sqrt(p * (1 - np.minimum(p, 1)) / 4096).sum() / 2 + math.sqrt(
                    math.log(100000) / (2 * 4096)
                )
                assert tv <= bound
                print(
                    json.dumps(
                        dict(
                            seed=row["seed"],
                            step=step,
                            round=rnd,
                            precision=precision,
                            legal=len(actions),
                            draws=4096,
                            legal_mass=float(p.sum()),
                            tv_vs_fp32=float(np.abs(reference - p).sum() / 2),
                            sample_tv=float(tv),
                            sampling_bound=float(bound),
                        )
                    ),
                    flush=True,
                )


if __name__ == "__main__":
    main()
