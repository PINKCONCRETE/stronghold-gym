"""Check the native R1 strategy draft through the real Gym and the unchanged Small BC policy."""

import argparse
import hashlib
import json
from collections.abc import Iterable, Iterator
from contextlib import ExitStack, closing
from pathlib import Path
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray

from ash_core.tactical_schema import unpack_tactical_binary_batch
from ash_rl.competitive_rollout import pinned_competitive_mode
from ash_rl.tactical_model import load_tactical_policy
from ash_sim.tactical_env import StrongholdTacticalEnv

Reply = (
    tuple[NDArray[np.uint8], int, dict[str, Any]]
    | tuple[NDArray[np.uint8], int, float, bool, dict[str, Any]]
)


@torch.inference_mode()
def check(checkpoint: Path, seeds: Iterable[int]) -> Iterator[dict[str, Any]]:
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    if digest != "e3642ece3584bfbb96c42095665ce3ba39cbb760229f29f55d91019e222c38fc":
        raise ValueError("expected the accepted Small BC checkpoint")
    device = torch.device("cpu")
    torch.set_num_threads(1)
    mode, rules, encoding = pinned_competitive_mode()
    policy = load_tactical_policy(
        checkpoint, device, expected_encoding=encoding, allow_missing_encoding=True
    ).eval()
    with ExitStack() as stack:

        def env(native: bool) -> StrongholdTacticalEnv:
            return stack.enter_context(
                closing(
                    StrongholdTacticalEnv(
                        mode,
                        controlled_seats=(0, 1, 2, 3),
                        exact_engine=True,
                        native_opening=native,
                    )
                )
            )

        frozen, native = env(False), env(True)
        for seed in seeds:
            left: Reply
            right: Reply
            left, right = frozen.reset(seed), native.reset(seed)
            frame_hashes, actions = [], []
            for i in range(4):
                if left[1:] != right[1:] or not np.array_equal(left[0], right[0]):
                    raise AssertionError(f"Gym difference at seed {seed}, decision {i}")
                frame_hashes.append(hashlib.sha256(right[0].tobytes()).hexdigest())
                obs = unpack_tactical_binary_batch(right[0][None, :], device)
                sampled = policy(obs, deterministic=True)[0][0].tolist()
                actions.append(dict(seat=right[1], action=sampled))
                left = frozen.step(*sampled)
                right = native.step(*sampled)
            if left[1:] != right[1:] or not np.array_equal(left[0], right[0]):
                raise AssertionError(f"first R1 prep differs for seed {seed}")
            prep_action = policy(
                unpack_tactical_binary_batch(right[0][None, :], device), deterministic=True
            )[0][0].tolist()
            left_after, right_after = frozen.step(*prep_action), native.step(*prep_action)
            if left_after[1:] != right_after[1:] or not np.array_equal(
                left_after[0], right_after[0]
            ):
                diff = np.flatnonzero(left_after[0] != right_after[0])
                raise AssertionError(
                    f"post-purchase Gym difference at {seed}, bytes {diff[:25]}, "
                    f"expected {left_after[1:]}, actual {right_after[1:]}"
                )
            first_hash = hashlib.sha256(right_after[0].tobytes()).hexdigest()
            prep_tape = [dict(seat=right[1], action=prep_action)]
            more: list[dict[str, Any]] = []
            shops: list[dict[str, Any]] = []
            next_prep_tape = []
            placements: list[dict[str, Any]] = []
            readies: list[dict[str, Any]] = []
            boundary = None
            while not right_after[3]:
                action = policy(
                    unpack_tactical_binary_batch(right_after[0][None, :], device),
                    deterministic=True,
                )[0][0].tolist()
                is_move = 37 <= action[0] < 55
                if not (0 <= action[0] < 31 or 32 <= action[0] <= 63):
                    break
                acting = right_after[1]
                round_number = right_after[-1]["round"]
                if round_number == 1:
                    prep_tape.append(dict(seat=acting, action=action))
                try:
                    right_after = native.step(*action)
                except (ValueError, NotImplementedError) as exc:
                    if not readies:
                        raise
                    boundary = str(exc)
                    break
                left_after = frozen.step(*action)
                if left_after[1:] != right_after[1:] or not np.array_equal(
                    left_after[0], right_after[0]
                ):
                    raise AssertionError(
                        f"prep difference at seed {seed}, action {action}, "
                        f"bytes {np.flatnonzero(left_after[0] != right_after[0])[:36]}, "
                        f"metadata equal {left_after[1:] == right_after[1:]}"
                    )
                if round_number > 1:
                    next_prep_tape.append(
                        dict(
                            seat=acting,
                            action=action,
                            after=hashlib.sha256(right_after[0].tobytes()).hexdigest(),
                            reply=right_after[1:],
                        )
                    )
                (
                    readies
                    if action[0] == 63
                    else placements
                    if is_move
                    else shops
                    if action[0] in (5, 6, 7)
                    else more
                ).append(
                    dict(
                        seat=acting,
                        action=action,
                        after=hashlib.sha256(right_after[0].tobytes()).hexdigest(),
                    )
                )
            if boundary is None:
                try:
                    native.step(*action)
                except NotImplementedError as exc:
                    boundary = str(exc)
                else:
                    raise AssertionError(
                        "extend the acceptance tape through the supported next action"
                    )
            yield dict(
                seed=seed,
                checkpoint=digest,
                loadout=mode.resolved_loadout(),
                rules=rules,
                encoding=encoding,
                frames=frame_hashes,
                picks=actions,
                nextOracleDecision=left[-1]["decision_kind"],
                firstPrep=hashlib.sha256(right[0].tobytes()).hexdigest(),
                firstPrepAction=prep_action,
                afterPurchase=first_hash,
                subsequentPurchases=more,
                placements=placements,
                shopActions=shops,
                nextPrepTape=next_prep_tape,
                readyTransitions=readies,
                prepTape=prep_tape,
                nextPrepAction=action,
                firstUnsupported=boundary,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--seeds", nargs="+", type=int, default=[97330, 439900, 991337])
    args = parser.parse_args()
    for row in check(args.checkpoint, args.seeds):
        print(json.dumps(row), flush=True)
