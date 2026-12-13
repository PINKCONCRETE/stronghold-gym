"""Time complete handover replays, keeping an independent receipt for each arm."""

import argparse
import hashlib
import json
import os
import time
from contextlib import ExitStack, closing
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

import numpy as np
import psutil

from ash_rl.competitive_rollout import nonforced, pinned_competitive_mode
from ash_rl.personal_outcome import score_terminal
from ash_rl.run_manifest import file_hash
from ash_rl.stronghold_bench import _legal
from ash_sim.tactical_env import StrongholdTacticalEnv


def replay(env, record):
    h = hashlib.sha256()
    started = time.perf_counter()
    frame, seat, info = env.reset(record["seed"])
    reset_s = time.perf_counter() - started
    if info["start_round"] != record["start_round"] or info["seed"] != record["seed"]:
        raise ValueError("Handover mismatch")
    step_ms = []
    nonforced_count = 0
    for i, (expected, *action) in enumerate(record["actions"]):
        if seat != expected or not _legal(frame, tuple(action)):
            raise ValueError(f"Illegal action at {i}")
        h.update(frame)
        nonforced_count += nonforced(frame, action[0])
        before = time.perf_counter()
        frame, seat, reward, done, info = env.step(*action)
        step_ms.append((time.perf_counter() - before) * 1000)
        h.update(np.float64(reward).tobytes())
        if not info["exec_ok"] or done != (i + 1 == len(record["actions"])):
            raise ValueError(f"Unexpected decision boundary {i}")
    h.update(frame)
    seconds = time.perf_counter() - started
    outcome = [asdict(s) for s in score_terminal(frame, expected, info, len(record["seats"]))]
    if outcome != record["seats"] or record["victory"] != info["victory"]:
        raise ValueError("Per-seat settlement mismatch")
    return dict(
        seconds=seconds,
        reset_s=reset_s,
        steps_ms=step_ms,
        nonforced=nonforced_count,
        decisions=len(step_ms),
        games_per_s=1 / seconds,
        wire_reward_sha256=h.hexdigest(),
        step_percentiles_ms=np.percentile(step_ms, [50, 95, 99]).tolist(),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tape", type=Path)
    p.add_argument(
        "--arm", action="append", required=True, nargs=2, metavar=("NAME", "DLL_OR_NODE")
    )
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--kernel-arm", help="Use the V5 battle kernels only in this hybrid worker")
    p.add_argument("--spatial-arm", help="Use batched Rust colliders in this hybrid worker")
    p.add_argument("--simd-arm", help="Use native SIMD collider dispatch in this hybrid worker")
    p.add_argument(
        "--skill-arm", help="Use native SP and cast-state transitions in this hybrid worker"
    )
    p.add_argument(
        "--buff-arm", help="Use ordered native status-timer batches in this hybrid worker"
    )
    p.add_argument(
        "--active-fields-arm", help="Split independent headless fields before and after handover"
    )
    p.add_argument("--warmups", type=int, default=1)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--cpus", type=int, nargs="+")
    p.add_argument(
        "--adaptive-fields-arm", help="Compare a second active arm using previous-round tick counts"
    )
    args = p.parse_args()
    if args.repeats < 1 or args.warmups < 0 or len({n for n, _ in args.arm}) != len(args.arm):
        p.error("Require unique arms and positive trial count")
    hybrid_names = {n for n, lib in args.arm if lib != "node"}
    enabled = (
        args.kernel_arm,
        args.spatial_arm,
        args.simd_arm,
        args.skill_arm,
        args.buff_arm,
        args.active_fields_arm,
    )
    if args.adaptive_fields_arm and (
        args.adaptive_fields_arm not in hybrid_names
        or args.adaptive_fields_arm == args.active_fields_arm
    ):
        p.error("Choose a distinct hybrid arm for the adaptive split")
    if any(n not in hybrid_names for n in enabled if n):
        p.error("Select an existing hybrid arm for V5 kernels")
    if args.simd_arm and args.simd_arm == args.spatial_arm:
        p.error("Use separate arms for scalar and SIMD colliders")
    if args.cpus:
        psutil.Process().cpu_affinity(args.cpus)
    record = json.loads(args.tape.read_text(encoding="utf8"))
    mode, rules, encoding = pinned_competitive_mode()
    if (record["rules"], record["encoding"]) != (rules, encoding):
        raise ValueError("Incompatible tape")
    with ExitStack() as stack, args.out.open("x", encoding="utf8") as f:
        arms = []
        for name, backend in args.arm:
            lib = None if backend == "node" else Path(backend)
            env = StrongholdTacticalEnv(
                mode,
                controlled_seats=record["controlled_seats"],
                start_round=record.get("requested_start_round", record["start_round"]),
                exact_engine=True,
                wait_full_match=True,
                match_library=lib,
            )
            arms.append((name, file_hash(lib) if lib else None, stack.enter_context(closing(env))))
        receipt = None
        for i in range(args.warmups + args.repeats):
            for name, binary, env in arms if i % 2 == 0 else reversed(arms):
                field_flags = {}
                if args.active_fields_arm or args.adaptive_fields_arm:
                    active = str(int(name in (args.active_fields_arm, args.adaptive_fields_arm)))
                    field_flags = dict(
                        ASH_V5_HEADLESS=active,
                        ASH_V5_PARALLEL_FIELDS=active,
                        ASH_V5_FIELD_GROUP="adaptive"
                        if name == args.adaptive_fields_arm
                        else "balanced",
                        ASH_V5_LEARNER_FIELDS=active,
                    )
                with patch.dict(
                    os.environ,
                    ASH_V5_BATTLE=str(int(name == args.kernel_arm)),
                    ASH_V5_SKILL=str(int(name == args.skill_arm)),
                    ASH_V5_BUFF=str(int(name == args.buff_arm)),
                    ASH_V5_SPATIAL="simd"
                    if name == args.simd_arm
                    else str(int(name == args.spatial_arm)),
                    **field_flags,
                ):
                    row = replay(env, record)
                if receipt is not None and row["wire_reward_sha256"] != receipt:
                    raise ValueError(f"{name} changed the trajectory")
                receipt = row["wire_reward_sha256"]
                print(
                    json.dumps(
                        dict(
                            arm=name,
                            trial=i,
                            warmup=i < args.warmups,
                            library=binary,
                            affinity=psutil.Process().cpu_affinity(),
                            tape=file_hash(args.tape),
                            **row,
                        )
                    ),
                    file=f,
                    flush=True,
                )


if __name__ == "__main__":
    main()
