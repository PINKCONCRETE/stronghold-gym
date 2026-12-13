"""Time frozen Small BC through R13/Boss without an optimizer, with per-worker accounting."""

import argparse
import hashlib
import json
import os
from collections import defaultdict
from contextlib import ExitStack, closing
from dataclasses import asdict
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
import psutil
import torch

from ash_rl.competitive_rollout import CompetitiveWorkers, pinned_competitive_mode, play_batch
from ash_rl.run_manifest import file_hash
from ash_rl.tactical_model import load_tactical_policy
from ash_sim.tactical_env import StrongholdTacticalEnv


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("library", type=Path)
    p.add_argument("--cpus", nargs="+", type=int)
    p.add_argument("--repeats", default=2, type=int)
    args = p.parse_args()
    if args.cpus:
        psutil.Process().cpu_affinity(args.cpus)
    mode, rules, encoding = pinned_competitive_mode()
    actor = load_tactical_policy(
        args.model, torch.device("cuda"), expected_encoding=encoding
    ).eval()
    seeds = [97319, 97320]
    service = defaultdict(float)
    events = []

    def timed(fn):
        def run(env, *a, **kw):
            start = perf_counter()
            try:
                return fn(env, *a, **kw)
            finally:
                service[id(env)] += perf_counter() - start

        return run

    forward = actor.forward

    def infer(*a, **kw):
        begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        begin.record()
        result = forward(*a, **kw)
        end.record()
        events.append((begin, end))
        return result

    ref = None
    previous_cpu = {}
    with ExitStack() as ctx:
        groups = {
            name: ctx.enter_context(closing(CompetitiveWorkers(2, lib)))
            for name, lib in [("node", None), ("v4", args.library), ("v5", args.library)]
        }
        for method in ("reset", "step"):
            ctx.enter_context(
                patch.object(
                    StrongholdTacticalEnv, method, timed(getattr(StrongholdTacticalEnv, method))
                )
            )
        ctx.enter_context(patch.object(actor, "forward", infer))
        for trial in range(args.repeats + 1):
            arms = list(groups)
            for arm in arms[trial % 3 :] + arms[: trial % 3]:
                service.clear()
                events.clear()
                with patch.dict(
                    os.environ,
                    ASH_V5_PARALLEL_FIELDS=str(int(arm == "v5")),
                    ASH_V5_HEADLESS=str(int(arm == "v5")),
                ):
                    t = perf_counter()
                    games = play_batch(
                        actor,
                        mode,
                        seeds,
                        (0,),
                        [None, None],
                        deterministic=True,
                        collect=True,
                        record_actions=True,
                        start_round=13,
                        workers=groups[arm],
                        match_library=groups[arm].match_library,
                    )
                    torch.cuda.synchronize()
                    wall = perf_counter() - t
                work = hashlib.sha256()
                counts = []
                for g in games:
                    assert g.start_round == 13 and g.terminal_round == 14
                    tr = g.trajectories[0]
                    for frame in tr.frames:
                        work.update(frame)
                    work.update(
                        json.dumps(
                            [g.replay, g.victory, [asdict(s) for s in g.outcomes]], sort_keys=True
                        ).encode()
                    )
                    counts.append(tr.nonforced)
                h = work.hexdigest()
                if ref is None:
                    ref = h
                assert ref == h
                gpu = [begin.elapsed_time(end) for begin, end in events]
                worker_resources = []
                for slot, (_, _, _, env) in groups[arm].envs.items():
                    worker = psutil.Process(env._backend._proc.pid)
                    times = worker.cpu_times()
                    total = times.user + times.system
                    worker_resources.append(
                        dict(
                            slot=slot,
                            pid=worker.pid,
                            cpu_s=total - previous_cpu.get(worker.pid, 0),
                            rss_bytes=worker.memory_info().rss,
                        )
                    )
                    previous_cpu[worker.pid] = total
                print(
                    json.dumps(
                        dict(
                            arm=arm,
                            trial=trial,
                            warmup=trial == 0,
                            rules=rules,
                            encoding=encoding,
                            model=file_hash(args.model),
                            seeds=seeds,
                            wall_s=wall,
                            games_s=2 / wall,
                            raw_s=sum(g.decisions for g in games) / wall,
                            nonforced_s=sum(counts) / wall,
                            worker_busy_s=list(service.values()),
                            resources=worker_resources,
                            worker_idle_fraction=1 - sum(service.values()) / (2 * wall),
                            inference_ms=sum(gpu),
                            inference_percentiles=np.percentile(gpu, [50, 95, 99]).tolist(),
                            receipt=h,
                        )
                    ),
                    flush=True,
                )


if __name__ == "__main__":
    main()
