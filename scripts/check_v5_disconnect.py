"""Terminate one owned worker during PPO and compare the retried run to a clean receipt."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from threading import Lock
from unittest.mock import patch

import psutil

from ash_rl.competitive_ppo import main as train
from ash_sim.tactical_env import StrongholdTacticalEnv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cpus", nargs="+", type=int)
    args = parser.parse_args()
    if args.cpus:
        psutil.Process().cpu_affinity(args.cpus)
    trial = next(
        r for r in map(json.loads, args.panel.read_bytes().splitlines()) if r["arm"] == "candidate"
    )
    flags = trial["command"][2:].copy()
    i = flags.index("--run-dir") + 1
    clean = flags[i]
    flags[i] = str(args.out)
    hit = []
    lock = Lock()
    step = StrongholdTacticalEnv.step

    def fault(env, *action):
        result = step(env, *action)
        with lock:
            if not hit and not result[3]:
                child = env._backend._proc
                assert child is not None and child.poll() is None
                hit.append(child.pid)
                child.kill()
                child.wait(timeout=15)
        return result

    with (
        patch.dict(
            os.environ,
            ASH_V5_PARALLEL_FIELDS=trial["parallel_fields"],
            ASH_V5_HEADLESS=trial.get("headless", "0"),
            OMP_NUM_THREADS="1",
            MKL_NUM_THREADS="1",
            UV_THREADPOOL_SIZE="1",
        ),
        patch.object(StrongholdTacticalEnv, "step", fault),
    ):
        train(flags)
    metrics = list(map(json.loads, (args.out / "metrics.jsonl").read_bytes().splitlines()))
    assert hit and sum(r["rollout_retries"] for r in metrics) == 1
    result = subprocess.check_output(
        [
            sys.executable,
            str(Path(__file__).with_name("check_ppo_resume.py")),
            clean,
            str(args.out),
        ],
        text=True,
    )
    print(json.dumps(dict(terminated_child=hit[0], complete_batch_retries=1, **json.loads(result))))


if __name__ == "__main__":
    main()
