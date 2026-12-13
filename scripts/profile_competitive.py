"""Capture a Chrome trace of exact rollout, CPU IPC and CUDA inference intervals."""

import argparse
import gzip
import json
import threading
import time
from concurrent.futures import Future
from functools import wraps
from pathlib import Path

import torch

from ash_core import tactical_schema as schema
from ash_rl import competitive_ppo as ppo
from ash_rl.tactical_model import StrongholdTacticalPolicy
from ash_sim.tactical_env import StrongholdTacticalEnv, TacticalNodeBackend


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("train", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.train[:1] != ["--"]:
        parser.error("Pass trainer options after --")
    events = []
    gpu = []
    anchor = torch.cuda.Event(enable_timing=True)
    anchor.record()
    anchor.synchronize()
    origin = time.perf_counter()

    def wrap(cls, name, label):
        original = getattr(cls, name)

        @wraps(original)
        def invoke(*a, **kwargs):
            start = time.perf_counter()
            extra = {}
            if label == "reset":
                extra["seed"] = a[1]
            if label == "forward":
                extra["batch"] = len(a[1]["global_vec"])
                extra["eval"] = not a[0].training
                begin, end = (
                    torch.cuda.Event(enable_timing=True),
                    torch.cuda.Event(enable_timing=True),
                )
                begin.record()
            result = original(*a, **kwargs)
            if label == "forward":
                end.record()
                gpu.append((begin, end, dict(extra)))
            if label == "step":
                info = result[-1]
                extra.update(
                    round=info.get("round"),
                    ended=result[3],
                    env=id(a[0]),
                    seat=info.get("acting_seat"),
                )
            if label == "save":
                extra["file"] = a[1].name
            if label == "to_cpu" and a[0].device.type != "cuda":
                return result
            if label == "rpc":
                extra.update(command=a[1]["cmd"], bytes=result.get("bin_obs_bytes", 0))
            if label == "rollout":
                extra.update(
                    decisions=[g.decisions for g in result], seeds=[g.seed for g in result]
                )
            events.append(
                dict(
                    name=label,
                    ph="X",
                    pid="CPU",
                    tid=threading.get_ident(),
                    ts=(start - origin) * 1e6,
                    dur=(time.perf_counter() - start) * 1e6,
                    args=extra,
                )
            )
            return result

        setattr(cls, name, invoke)

    for cls, name, label in [
        (StrongholdTacticalEnv, "reset", "reset"),
        (StrongholdTacticalEnv, "step", "step"),
        (TacticalNodeBackend, "rpc_raw", "rpc"),
        (TacticalNodeBackend, "close", "close"),
        (StrongholdTacticalPolicy, "forward", "forward"),
        (schema, "unpack_tactical_binary_batch", "decode"),
        (ppo, "play_batch", "rollout"),
        (ppo, "atomic_save", "save"),
        (ppo, "update_policy", "ppo"),
        (Future, "result", "future_result"),
        (torch.Tensor, "cpu", "to_cpu"),
    ]:
        wrap(cls, name, label)
    ppo.main(args.train[1:])
    torch.cuda.synchronize()
    for start, end, extra in gpu:
        events.append(
            dict(
                name="forward stream interval",
                ph="X",
                pid="CUDA",
                tid=0,
                ts=anchor.elapsed_time(start) * 1000,
                dur=start.elapsed_time(end) * 1000,
                args=extra,
            )
        )
    with gzip.open(args.trace, "wt") as f:
        json.dump({"traceEvents": events}, f, separators=(",", ":"))


if __name__ == "__main__":
    main()
