"""Measure catalog sharing and in-place batch reset against the previous native extension."""

import argparse
import importlib.util
import json
from pathlib import Path
from time import perf_counter

import psutil


def load(path):
    spec = importlib.util.spec_from_file_location("ash_battle_batch", path.resolve())
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("previous", type=Path)
    p.add_argument("candidate", type=Path)
    p.add_argument("--pairs", type=int, default=7)
    args = p.parse_args()
    psutil.Process().cpu_affinity([0, 2, 4, 6, 8, 10])
    modules = [load(path) for path in (args.previous, args.candidate)]
    protocol = Path("third_party/stronghold-protocol").resolve()
    scenarios = [(1, 67), (2, 43), (3, 362), (1, 603)]
    for batch in (16, 128, 1024):
        cases = scenarios * (batch // 4)
        for pair in range(args.pairs + 1):
            target = None
            for i in (0, 1) if pair % 2 == 0 else (1, 0):
                t = perf_counter()
                pool = modules[i].BattleBatch(protocol, cases, 6)
                loaded = perf_counter()
                initial = pool.save_state()
                init_bytes = pool.export_state()
                pool.batch_step(727)
                active = pool.export_state()
                pool.batch_rollout()
                end = pool.results()
                start = perf_counter()
                if i == 0:
                    pool.load_state(initial)
                else:
                    pool.reset()
                reset = perf_counter() - start
                if init_bytes != pool.export_state():
                    raise ValueError("Reset changed initial state")
                if target is not None and (active, end) != target:
                    raise ValueError("Catalog sharing changed battle state")
                target = (active, end)
                print(
                    json.dumps(
                        dict(
                            batch=batch,
                            pair=pair,
                            warmup=pair == 0,
                            arm=("previous", "catalog")[i],
                            load_s=loaded - t,
                            reset_s=reset,
                        )
                    ),
                    flush=True,
                )


if __name__ == "__main__":
    main()
