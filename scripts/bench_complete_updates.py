"""Pair local full-match PPO updates, including checkpointing, with exact workload receipts."""

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from contextlib import ExitStack, suppress
from pathlib import Path

import psutil


def measured_process(command, path, log, env):
    """Sample the training process tree and the visible GPU on the same clock as the run."""
    observed_cpu = {}
    with ExitStack() as stack:
        smi = shutil.which("nvidia-smi")
        if smi:
            device = env.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0]
            stream = stack.enter_context((path.parent / (path.name + "-gpu.csv")).open("w"))
            gpu = stack.enter_context(
                subprocess.Popen(
                    [
                        smi,
                        "-i",
                        device,
                        "--query-gpu=timestamp,utilization.gpu,memory.used,power.draw",
                        "--format=csv,nounits",
                        "-lms",
                        "1000",
                    ],
                    stdout=stream,
                )
            )
            stack.callback(gpu.terminate)
        child = stack.enter_context(psutil.Popen(command, stdout=log, env=env))
        output = stack.enter_context(
            (path.parent / (path.name + "-cpu.jsonl")).open("w", encoding="utf8")
        )
        while child.poll() is None:
            rss = 0
            try:
                processes = [child, *child.children(recursive=True)]
            except psutil.NoSuchProcess:
                break
            for proc in processes:
                try:
                    mem = proc.memory_info()
                    cpu = proc.cpu_times()
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    continue
                rss += mem.rss
                observed_cpu[proc.pid] = cpu.user + cpu.system
            output.write(
                json.dumps(
                    dict(unix=time.time(), rss_bytes=rss, observed_cpu_s=sum(observed_cpu.values()))
                )
                + "\n"
            )
            with suppress(psutil.TimeoutExpired):
                child.wait(timeout=1)
        status = child.wait()
        if status:
            raise subprocess.CalledProcessError(status, command)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--pairs", type=int, default=3)
    p.add_argument("--games", type=int, default=4)
    p.add_argument("--updates", type=int, default=3)
    p.add_argument("--seed", type=int, default=99331)
    p.add_argument("--init-policy", type=Path)
    p.add_argument("--match-library", type=Path)
    p.add_argument("--learner-seats", type=int, choices=(1, 2, 4), default=4)
    p.add_argument("--handover", type=int, choices=range(2, 15))
    p.add_argument("--cpus", type=int, nargs="+", help="Fixed CPU set inherited by trainers")
    args = p.parse_args()
    if min(args.games, args.pairs) < 1 or args.updates < 2:
        p.error("positive budgets and at least 2 updates")
    args.out.mkdir(parents=True, exist_ok=False)
    if args.cpus:
        psutil.Process().cpu_affinity(args.cpus)
    env = os.environ | dict(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", UV_THREADPOOL_SIZE="1")
    (args.out / "config.json").write_text(
        json.dumps(
            {
                **vars(args),
                "affinity": psutil.Process().cpu_affinity(),
                "env": {
                    k: env.get(k)
                    for k in (
                        "OMP_NUM_THREADS",
                        "MKL_NUM_THREADS",
                        "UV_THREADPOOL_SIZE",
                        "CUDA_VISIBLE_DEVICES",
                    )
                },
            },
            default=str,
            indent=2,
        ),
        encoding="utf8",
    )
    config = [
        "--seed",
        str(args.seed),
        "--device",
        "cuda",
        "--model",
        "small_4m",
        "--minibatch",
        "32",
        "--reward",
        "R2",
        "--epochs",
        "2",
        "--reuse-workers",
        "--learner-seats",
        str(args.learner_seats),
        "--games-per-update",
        str(args.games),
        "--max-updates",
        str(args.updates),
        "--snapshot-every",
        "0",
        "--loss-metrics",
        "--audit-tape",
    ]
    if args.init_policy:
        config += ["--init-policy", str(args.init_policy)]
    if args.match_library:
        config += ["--match-library", str(args.match_library)]
    if args.handover:
        config += ["--handover", str(args.handover), str(args.updates)]
    for pair in range(args.pairs):
        ref = None
        for arm in ("eager", "graph") if pair % 2 == 0 else ("graph", "eager"):
            path = args.out / f"{pair}-{arm}"
            with (args.out / f"{pair}-{arm}.log").open("w", encoding="utf8") as log:
                measured_process(
                    [
                        sys.executable,
                        "-m",
                        "ash_rl.competitive_ppo",
                        "--run-dir",
                        str(path),
                        *config,
                        *(["--training-graph"] if arm == "graph" else []),
                    ],
                    path,
                    log,
                    env,
                )
            rows = [json.loads(s) for s in (path / "metrics.jsonl").read_text().splitlines()]
            work = [(r["tape_sha256"], r["optimizer_samples"], r["matches"]) for r in rows]
            if ref is not None and ref != work:
                raise ValueError(
                    f"Different game or optimizer workload in pair {pair}; inspect original logs"
                )
            ref = work
            for r in rows:
                summary = {
                    k: r[k]
                    for k in (
                        "update",
                        "games_per_s",
                        "nonforced_decisions",
                        "nonforced_decisions_per_s",
                        "elapsed_s",
                        "rollout_s",
                        "update_s",
                        "checkpoint_s",
                        "optimizer_samples",
                        "tape_sha256",
                    )
                }
                with (args.out / "results.jsonl").open("a", encoding="utf8") as f:
                    f.write(json.dumps(dict(pair=pair, arm=arm, **summary)) + "\n")
            print(f"pair {pair} {arm}: {len(rows)} full updates", flush=True)


if __name__ == "__main__":
    main()
