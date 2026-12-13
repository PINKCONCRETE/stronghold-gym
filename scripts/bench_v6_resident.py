"""Mixed independent fields: compare restore, rollout and host receipt across resident backends."""

import argparse
import hashlib
import importlib.util
import json
import time
from pathlib import Path

import ash_battle_batch
import numpy as np
import psutil
import torch

from ash_sim.cuda_fields import CudaFieldBatch


def extension(path):
    spec = importlib.util.spec_from_file_location("ash_battle_batch", path.resolve())
    if spec is None or spec.loader is None:
        raise ValueError(f"Cannot load native extension: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--binary", type=Path, required=True)
    p.add_argument("--extension", type=Path, required=True)
    p.add_argument("--baseline-extension", type=Path, help="Optional separate V5 PyO3 library")
    p.add_argument("--cpus", type=int, nargs="+", default=[0, 2, 4, 6, 8, 10])
    p.add_argument("--repeats", type=int, default=7)
    p.add_argument("--batch", type=int, nargs="+", default=[16, 32, 64, 128, 256, 512, 1024, 4096])
    args = p.parse_args()
    psutil.Process().cpu_affinity(args.cpus)
    baseline = extension(args.baseline_extension) if args.baseline_extension else ash_battle_batch
    if hasattr(baseline.BattleBatch, "export_state"):
        p.error("Provide the pre-V6 field extension with --baseline-extension for the V5 arm")
    native = extension(args.extension)
    fixtures = [(1, 67), (2, 43), (3, 362), (1, 603)]
    protocol = Path(__file__).resolve().parents[1] / "third_party/stronghold-protocol"
    for n in args.batch:
        cases = [fixtures[i % 4] for i in range(n)]
        pools = {
            k: module.BattleBatch(protocol, cases, len(args.cpus))
            for k, module in (("v5_cpu", baseline), ("rust", native))
        }
        pools["cuda"] = CudaFieldBatch(args.binary, cases)
        # Mid-battle checkpoint with combat, movement and pending spawns.
        for pool in pools.values():
            pool.batch_step(727)
        start = {k: pool.save_state() for k, pool in pools.items()}
        expected = pools["rust"].results()
        assert all(pool.results() == expected for pool in pools.values())
        disk = pools["rust"].export_state()
        restored = native.BattleBatch(protocol, cases, len(args.cpus))
        restored.import_state(disk)
        assert restored.export_state() == disk
        branch = pools["cuda"].fork_state()
        for cut in (53, 674, 551, 1320, 300):
            branch.batch_step(cut)
            restored.batch_step(cut)
            assert branch.results() == restored.results()
        assert pools["cuda"].results() == expected
        restored.batch_rollout()
        terminal = restored.results()
        ticks = int(np.frombuffer(terminal, dtype="<u4").reshape(-1, 4)[:, 0].sum()) - n * 727
        names = list(pools)
        times = {k: [] for k in names}
        restore_ms = []
        dump_ms = []
        for rep in range(args.repeats + 1):
            offset = rep % len(names)
            for name in names[offset:] + names[:offset]:
                pool = pools[name]
                before = time.perf_counter()
                pool.load_state(start[name])
                pool.batch_rollout()
                receipt = pool.results()
                elapsed = time.perf_counter() - before
                if receipt != terminal:
                    raise ValueError(f"Incorrect terminal receipt on {name}")
                if rep:
                    times[name].append(elapsed)
            before = time.perf_counter()
            restored.import_state(disk)
            loaded = time.perf_counter()
            output = restored.export_state()
            dumped = time.perf_counter()
            assert output == disk
            if rep:
                restore_ms.append((loaded - before) * 1000)
                dump_ms.append((dumped - loaded) * 1000)
        print(
            json.dumps(
                dict(
                    batch=n,
                    from_tick=727,
                    ticks=ticks,
                    seconds=times,
                    cpu_affinity=args.cpus,
                    threads=len(args.cpus),
                    cpu_extension=hashlib.sha256(args.extension.read_bytes()).hexdigest(),
                    checkpoint_bytes=len(disk),
                    restore_ms=restore_ms,
                    export_ms=dump_ms,
                    gpu_allocated=torch.cuda.memory_allocated(),
                    rss_bytes=psutil.Process().memory_info().rss,
                    terminal_sha256=hashlib.sha256(terminal).hexdigest(),
                    disk_sha256=hashlib.sha256(disk).hexdigest(),
                )
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
