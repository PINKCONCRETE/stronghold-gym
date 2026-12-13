"""Exercise the whole on-policy pipeline for a continuous interval, stopping at a checkpoint."""

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from time import monotonic, sleep

import psutil


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("library", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seconds", type=float, default=1800)
    p.add_argument("--cpus", nargs="+", type=int)
    args = p.parse_args()
    if args.seconds <= 0:
        p.error("Require positive duration")
    if args.cpus:
        psutil.Process().cpu_affinity(args.cpus)
    args.out.mkdir(parents=True, exist_ok=False)
    stop = args.out / "stop"
    run = args.out / "run"
    command = [
        sys.executable,
        "-m",
        "ash_rl.competitive_ppo",
        "--run-dir",
        str(run),
        "--seed",
        "97317",
        "--model",
        "small_4m",
        "--init-policy",
        str(args.model),
        "--device",
        "cuda",
        "--epochs",
        "2",
        "--minibatch",
        "32",
        "--reward",
        "R2",
        "--learner-seats",
        "1",
        "--games-per-update",
        "2",
        "--decisions",
        "100000",
        "--handover",
        "13",
        "10000",
        "--reuse-workers",
        "--lookahead-handover",
        "--training-graph",
        "--exact-graph-inference",
        "--audit-tape",
        "--save-replays",
        "--loss-metrics",
        "--snapshot-every",
        "0",
        "--match-library",
        str(args.library),
        "--stop-file",
        str(stop),
    ]
    env = os.environ | dict(
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        UV_THREADPOOL_SIZE="1",
        ASH_V5_HEADLESS="1",
        ASH_V5_PARALLEL_FIELDS="1",
        ASH_V5_FIELD_GROUP="balanced",
        ASH_V5_LEARNER_FIELDS="1",
        ASH_V5_BATTLE="0",
        ASH_V5_SPATIAL="0",
        ASH_V5_SKILL="0",
        ASH_V5_BUFF="0",
    )
    smi = shutil.which("nvidia-smi")
    since = None
    previous = monotonic()
    child_pids = {}
    with (
        (args.out / "stdout.log").open("x", encoding="utf8") as log,
        (args.out / "resources.jsonl").open("x", encoding="utf8") as trace,
    ):
        proc = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=env)
        root = psutil.Process(proc.pid)
        try:
            while proc.poll() is None:
                now = monotonic()
                if (run / "metrics.jsonl").exists() and (since is None or now - previous > 15):
                    since = now
                previous = now
                resources = []
                for child in [root, *root.children(recursive=True)]:
                    try:
                        native = Path(child.exe()).stem.lower() == "node"
                        if native:
                            child_pids[child.pid] = child
                        resources.append(
                            dict(
                                pid=child.pid,
                                node=native,
                                rss=child.memory_info().rss,
                                threads=child.num_threads(),
                                handles=child.num_handles() if os.name == "nt" else child.num_fds(),
                            )
                        )
                    except (psutil.NoSuchProcess, psutil.ZombieProcess):
                        continue
                used = (
                    int(
                        subprocess.check_output(
                            [
                                smi,
                                "--query-gpu=memory.used",
                                "--format=csv,noheader,nounits",
                                "-i",
                                "0",
                            ],
                            text=True,
                        ).strip()
                    )
                    if smi
                    else None
                )
                elapsed = 0 if since is None else now - since
                print(
                    json.dumps(dict(elapsed_s=elapsed, processes=resources, device_used_mib=used)),
                    file=trace,
                    flush=True,
                )
                if elapsed >= args.seconds and not stop.exists():
                    stop.touch()
                sleep(5)
            if proc.returncode:
                raise RuntimeError(f"PPO exited {proc.returncode}; see {log.name}")
        finally:
            if proc.poll() is None:
                stop.touch(exist_ok=True)
                proc.wait(timeout=180)
    metrics = [json.loads(s) for s in (run / "metrics.jsonl").read_bytes().splitlines()]
    versions = []
    for row in metrics:
        games = [
            json.loads(s)
            for s in (run / f"replays-{row['update']}.jsonl").read_bytes().splitlines()
        ]
        expected = row["update"] - 1
        assert all(g["behavior_update"] == expected for g in games)
        assert [g["seed"] for g in games] == [m["seed"] for m in row["matches"]]
        versions.append(expected)
    assert versions == list(range(len(metrics))) and stop.exists()
    assert not any(p.is_running() for p in child_pids.values())
    print(
        json.dumps(
            dict(
                command=command[1:],
                seconds=elapsed,
                updates=len(metrics),
                games=metrics[-1]["games"],
                steps=metrics[-1]["total_learner_decisions"],
                optimizer_samples=metrics[-1]["total_optimizer_samples"],
                policy_versions=versions,
                retries=sum(m["rollout_retries"] for m in metrics),
                children_reaped=True,
            )
        )
    )


if __name__ == "__main__":
    main()
