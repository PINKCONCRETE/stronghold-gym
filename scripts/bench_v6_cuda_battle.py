"""Bitwise differential and matched CPU/GPU whole-field timing on frozen early battles."""

import argparse
import hashlib
import json
import statistics
import struct
import subprocess
import time
from pathlib import Path

import ash_battle_batch
import numpy as np
import psutil
import torch

from ash_sim.cuda_fields import compile_field, source_for

KINDS = ["enemy_1007_slime", "enemy_1071_dftman", "enemy_1010_demon", "enemy_1005_yokai"]


def f64(bits):
    return struct.unpack(">d", bytes.fromhex(bits))[0]


def fighter(row):
    return [f64(row[k]) for k in ("hp", "cd", "dmg", "taken")] + [
        row["attacks"],
        f64(row["lastHit"]),
        f64(row["lastAttack"]),
    ]


def packed_trace(trace, n):
    values = [
        trace["tick"],
        trace["killed"],
        trace["leaked"],
        {None: 0, "cleared": 1, "timeout": 2}[trace["reason"]],
        trace["rng"],
        *[f64(trace[k]) for k in ("dp", "sp", "skillLeft", "lastStart")],
        trace["activations"],
        len(trace["enemies"]),
        *fighter(trace["ally"]),
    ]
    values += [KINDS.index(k) for k in trace["leakOrder"]]
    values += [0] * (n - len(trace["leakOrder"]))
    for e in trace["enemies"]:
        values += [
            f64(e["x"]),
            f64(e["y"]),
            f64(e["stand"]),
            e["waypoint"],
            e.get("airLeg", 0),
            e["alive"],
            e["blocked"],
            e["swing"],
            e["moving"],
            e["speedup"],
            *fighter(e["body"]),
        ]
    values += [0] * (17 * (n - len(trace["enemies"])))
    return values


def launch(kernel, out, trace, ticks=0):
    count = len(out)
    kernel(grid=((count + 31) // 32, 1, 1), block=(32, 1, 1), args=[out, trace, count, ticks])


def run(args):
    root = Path(__file__).resolve().parents[1]
    protocol = root / "third_party/stronghold-protocol"
    binary = args.binary.resolve()
    torch.cuda.init()
    if args.cpus:
        psutil.Process().cpu_affinity(args.cpus)
    threads = args.threads
    for rd, seed in ((1, 67), (2, 43), (3, 362), (1, 603)):
        command = [str(binary), "case", str(rd), str(seed)]
        case = json.loads(subprocess.check_output(command))
        source = source_for(case)
        start = time.perf_counter()
        kernel = compile_field(source)["battle"]
        compile_s = time.perf_counter() - start
        raw = subprocess.check_output([str(binary), "trace", str(rd), str(seed)])
        ticks = len(raw.splitlines())
        n = len(case["spawns"])
        reference = np.array(
            [packed_trace(json.loads(line), n) for line in raw.splitlines()], dtype=np.float64
        )
        device_trace = torch.empty(reference.shape, device="cuda", dtype=torch.float64)
        out = torch.empty((1, 4), device="cuda", dtype=torch.int32)
        launch(kernel, out, device_trace, ticks)
        actual = device_trace.cpu().numpy()
        mismatch = np.argwhere(actual.view(np.uint64) != reference.view(np.uint64))
        if mismatch.size:
            t, col = mismatch[0]
            raise ValueError(
                f"R{rd}/{seed} tick {t + 1} column {col}: "
                f"{actual[t, col].hex()} != {reference[t, col].hex()}"
            )
        expected = out.cpu().numpy().tobytes()
        common = dict(
            round=rd,
            seed=seed,
            ticks_per_battle=ticks,
            checked_f64_words=reference.size,
            trace_sha256=hashlib.sha256(reference.tobytes()).hexdigest(),
            source_sha256=hashlib.sha256(source.encode()).hexdigest(),
            compile_s=compile_s,
            gpu=torch.cuda.get_device_name(),
            threads=threads,
            affinity=psutil.Process().cpu_affinity(),
        )
        print(json.dumps(dict(kind="parity", **common)), flush=True)
        if args.parity_only:
            continue
        scratch = torch.empty(0, device="cuda", dtype=torch.float64)
        for size in args.batch:
            pool = ash_battle_batch.BattleBatch(protocol, [(rd, seed)] * size, threads)
            initial = pool.save_state()
            out = torch.empty((size, 4), device="cuda", dtype=torch.int32)
            samples = {"rust": [], "cuda": []}
            kernel_ms = []
            begin, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            for rep in range(args.repeats + 1):
                for arm in ("rust", "cuda") if rep % 2 == 0 else ("cuda", "rust"):
                    start = time.perf_counter()
                    if arm == "rust":
                        pool.load_state(initial)
                        pool.batch_rollout()
                        result = pool.results()
                    else:
                        launch(kernel, out, scratch)
                        result = out.cpu().numpy().tobytes()
                    elapsed = time.perf_counter() - start
                    if result != expected * size:
                        raise ValueError(f"invalid terminal rows for {arm}")
                    if rep:
                        samples[arm].append(elapsed)
                # Device timeline is a separate launch from the endpoint timing.
                begin.record()
                launch(kernel, out, scratch)
                end.record()
                end.synchronize()
                if rep:
                    kernel_ms.append(begin.elapsed_time(end))
            print(
                json.dumps(
                    dict(
                        kind="timing",
                        batch=size,
                        seconds=samples,
                        kernel_ms=kernel_ms,
                        median_battles_per_s={
                            k: size / statistics.median(v) for k, v in samples.items()
                        },
                        **common,
                    )
                ),
                flush=True,
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--binary", type=Path, required=True)
    p.add_argument(
        "--batch", type=int, nargs="+", default=[1, 16, 32, 64, 128, 256, 512, 1024, 4096]
    )
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--cpus", type=int, nargs="+")
    p.add_argument("--repeats", type=int, default=7)
    p.add_argument("--parity-only", action="store_true")
    args = p.parse_args()
    if min(args.threads, args.repeats, *args.batch) < 1:
        p.error("positive batch sizes, thread count and repetitions required")
    run(args)
