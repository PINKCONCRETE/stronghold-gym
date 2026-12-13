"""Measure the supported prefix of consecutive real openings against the frozen Gym."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from collections import Counter
from contextlib import ExitStack, closing
from importlib import import_module
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ash_core.tactical_schema import unpack_tactical_binary_batch
from ash_rl.competitive_rollout import pinned_competitive_mode
from ash_rl.tactical_model import load_tactical_policy
from ash_sim.native_opening import BENCH_SEEDS
from ash_sim.tactical_env import StrongholdTacticalEnv

WEIGHTS = "e3642ece3584bfbb96c42095665ce3ba39cbb760229f29f55d91019e222c38fc"
SEATS = (0, 1, 2, 3)


def read(path: Path) -> dict[str, Any]:
    with gzip.open(path, "rb") as stream:
        data = json.load(stream)
    if not isinstance(data, dict) or not isinstance(data.get("cases"), list):
        raise ValueError("Expected a native opening panel")
    return data


def check_seeds(seeds: list[int]) -> None:
    if not seeds or len(seeds) != len(set(seeds)):
        raise ValueError("Expected distinct opening seeds")
    if any(seed in BENCH_SEEDS or not 0 <= seed < 2**32 for seed in seeds):
        raise ValueError("Invalid or reserved stronghold_bench seed")


@torch.inference_mode()
def sample(
    checkpoint: Path, seeds: list[int], width: int, device: torch.device
) -> list[dict[str, Any]]:
    """Stop each policy on the first round transition or unsupported native step."""
    mode, _, encoding = pinned_competitive_mode()
    if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != WEIGHTS:
        raise ValueError("Expected the frozen Small BC weights")
    torch.set_num_threads(1)
    torch.manual_seed(97330)
    actor = load_tactical_policy(
        checkpoint, device, expected_encoding=encoding, allow_missing_encoding=True
    ).eval()
    cases: list[dict[str, Any]] = []
    with ExitStack() as stack:
        envs = [
            stack.enter_context(
                closing(
                    StrongholdTacticalEnv(
                        mode, controlled_seats=SEATS, exact_engine=True, native_opening=True
                    )
                )
            )
            for _ in range(min(width, len(seeds)))
        ]
        for offset in range(0, len(seeds), width):
            batch = seeds[offset : offset + width]
            actions: list[list[list[int]]] = [[] for _ in batch]
            active = {i: envs[i].reset(seed)[0] for i, seed in enumerate(batch)}
            for _ in range(120):
                if not active:
                    break
                obs = unpack_tactical_binary_batch(np.stack(list(active.values())), device)
                choices = actor(obs, deterministic=True)[0].tolist()
                for i, action in zip(list(active), choices, strict=True):
                    actions[i].append(action)
                    try:
                        wire, _, _, done, info = envs[i].step(*action)
                    except (ValueError, NotImplementedError):
                        del active[i]
                        continue
                    if done or info["round"] > 1:
                        del active[i]
                    else:
                        active[i] = wire
            if active:
                raise RuntimeError(f"Unfinished R1 policy at batch offset {offset}")
            cases.extend(dict(seed=seed, tape=actions[i]) for i, seed in enumerate(batch))
    return cases


def verify(cases: list[dict[str, Any]]) -> list[dict[str, Any]]:
    mode, _, _ = pinned_competitive_mode()
    rows = []
    with ExitStack() as stack:
        oracle, native = [
            stack.enter_context(
                closing(
                    StrongholdTacticalEnv(
                        mode, controlled_seats=SEATS, exact_engine=True, native_opening=use_native
                    )
                )
            )
            for use_native in (False, True)
        ]
        for case in cases:
            seed, tape = case["seed"], case["tape"]
            digest = hashlib.sha256()
            boundary = None
            verified = 0
            success = False
            for position, action in enumerate([None, *tape]):
                # An unsupported action still has to be a genuine Oracle decision.
                expected = oracle.reset(seed) if action is None else oracle.step(*action)
                if action is not None and not expected[-1]["exec_ok"]:
                    raise AssertionError(f"Illegal Oracle action at seed {seed}, step {position}")
                try:
                    actual = native.reset(seed) if action is None else native.step(*action)
                except (ValueError, NotImplementedError) as exc:
                    boundary = str(exc)
                    break
                if expected[1:] != actual[1:] or not np.array_equal(expected[0], actual[0]):
                    indices = np.flatnonzero(expected[0] != actual[0])[:16]
                    raise AssertionError(
                        f"Mismatch at seed {seed}, step {position}, bytes {indices}, "
                        f"metadata equal {expected[1:] == actual[1:]}"
                    )
                digest.update(expected[0].tobytes())
                digest.update(json.dumps(expected[1:], sort_keys=True).encode())
                verified = position
                success = expected[-1]["round"] == 2
                if (
                    position == case.get("verifiedSteps")
                    and digest.hexdigest() != case["verifiedSha256"]
                ):
                    raise AssertionError(f"Previously verified prefix changed at seed {seed}")
            if verified < case.get("verifiedSteps", 0) or (case.get("reachedR2") and not success):
                raise AssertionError(
                    f"Native prefix regressed at seed {seed}, step {verified + 1}: {boundary}"
                )
            if not success and boundary is None:
                raise ValueError(f"Incomplete tape at seed {seed}")
            rows.append(
                dict(
                    seed=seed,
                    tape=tape,
                    verifiedSteps=verified,
                    reachedR2=success,
                    verifiedSha256=digest.hexdigest(),
                    firstUnsupported=boundary,
                )
            )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--checkpoint", type=Path)
    source.add_argument("--replay", type=Path, help="Recheck a previously saved policy panel")
    parser.add_argument("--start", type=int, default=97300)
    parser.add_argument("--count", type=int, default=128)
    parser.add_argument("--width", type=int, default=16)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    _, rules, encoding = pinned_competitive_mode()
    if args.replay:
        fixture = read(args.replay)
        if (fixture["rules"], fixture["encoding"], fixture["checkpoint"]) != (
            rules,
            encoding,
            WEIGHTS,
        ):
            raise ValueError("Policy fixture does not match the frozen configuration")
        cases = fixture["cases"]
        check_seeds([c["seed"] for c in cases])
        width = fixture["policyBatch"]
        policy_device = fixture.get("policyDevice", "cpu")
    else:
        seeds = list(range(args.start, args.start + args.count))
        check_seeds(seeds)
        width = args.width
        if width < 1:
            parser.error("width must be positive")
        policy_device = args.device
        cases = sample(args.checkpoint, seeds, width, torch.device(policy_device))
    rows = verify(cases)
    module = import_module("ash_battle_batch")
    if hasattr(module, "__path__"):
        module = import_module("ash_battle_batch.ash_battle_batch")
    report = dict(
        rules=rules,
        encoding=encoding,
        checkpoint=WEIGHTS,
        policyBatch=width,
        policyDevice=policy_device,
        binarySha256=hashlib.sha256(Path(str(module.__file__)).read_bytes()).hexdigest(),
        matches=len(rows),
        reachedR2=sum(row["reachedR2"] for row in rows),
        verifiedSteps=sum(row["verifiedSteps"] for row in rows),
        minimumSteps=min(row["verifiedSteps"] for row in rows),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps({**report, "cases": rows}, separators=(",", ":")).encode()
    args.output.write_bytes(gzip.compress(payload, mtime=0))
    print(json.dumps(report))
    errors = Counter(
        row["firstUnsupported"].split(" (uid")[0].split(" construction: ")[-1]
        for row in rows
        if row["firstUnsupported"]
    )
    print(errors.most_common(8))


if __name__ == "__main__":
    main()
