"""Run a bounded PPO experiment and measure its process tree and physical GPU."""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import psutil


def process_tree_stats(root):
    rss = cpu = descriptors = 0
    node_pids = []
    try:
        for proc in [root, *root.children(recursive=True)]:
            try:
                rss += proc.memory_info().rss
                t = proc.cpu_times()
                cpu += t.user + t.system
                if Path(proc.exe()).stem == "node":
                    node_pids.append(proc.pid)
                    descriptors += proc.num_handles() if os.name == "nt" else proc.num_fds()
            except psutil.NoSuchProcess:
                pass
    except psutil.NoSuchProcess:
        pass
    return {
        "rss": rss,
        "live_cpu_s": cpu,
        "node_pids": sorted(node_pids),
        ("node_handles" if os.name == "nt" else "node_fds"): descriptors,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--gpu", type=int, required=True, help="nvidia-smi physical index")
    parser.add_argument("--updates", type=int, default=4)
    parser.add_argument("train", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.updates < 3 or not args.train or args.train[0] != "--":
        parser.error("Supply 3 or more updates and PPO arguments after --")
    args.out.mkdir(parents=True, exist_ok=False)
    flags = args.train[1:]
    if any(
        f.split("=")[0]
        in {"--run-dir", "--max-updates", "--decisions", "--resume", "--snapshot-every"}
        for f in flags
    ):
        parser.error("The benchmark owns the run directory and budget")
    gpu = ["nvidia-smi", "-i", str(args.gpu), "--format=csv,noheader,nounits"]

    def query(fields):
        raw = subprocess.check_output([*gpu, "--query-gpu=" + fields], text=True)
        return [v.strip() for v in raw.strip().split(",")]

    bus, used, util = query("pci.bus_id,memory.used,utilization.gpu")
    if int(used) > 32 or int(util) > 5:
        raise RuntimeError(f"GPU {args.gpu} currently occupied: {used} MiB, {util}%")
    import torch

    props = torch.cuda.get_device_properties(0)
    if torch.cuda.device_count() != 1 or props.pci_bus_id != int(bus.split(":")[-2], 16):
        raise RuntimeError("Physical GPU differs from CUDA device")
    command = [
        sys.executable,
        "-m",
        "ash_rl.competitive_ppo",
        "--run-dir",
        str(args.out / "train"),
        "--decisions",
        "1000000000",
        "--snapshot-every",
        "0",
        "--max-updates",
        str(args.updates),
        *flags,
    ]
    (args.out / "command.json").write_text(
        json.dumps(
            dict(
                argv=command,
                gpu=args.gpu,
                bus=bus,
                omp=os.environ.get("OMP_NUM_THREADS"),
                cpu_affinity=psutil.Process().cpu_affinity(),
                cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
                start=time.time(),
                torch=torch.__version__,
            )
        )
    )
    with (
        (args.out / "stdout.log").open("w") as log,
        (args.out / "resources.jsonl").open("w") as telemetry,
    ):
        start = time.monotonic()
        proc = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
        root = psutil.Process(proc.pid)
        while proc.poll() is None:
            resources = process_tree_stats(root)
            mem, utilization = query("memory.used,utilization.gpu")
            telemetry.write(
                json.dumps(
                    dict(
                        wall=time.time(),
                        t=time.monotonic() - start,
                        gpu_mib=int(mem),
                        gpu_pct=int(utilization),
                        **resources,
                    )
                )
                + "\n"
            )
            telemetry.flush()
            time.sleep(0.85)
        if proc.returncode:
            raise subprocess.CalledProcessError(proc.returncode, command)


if __name__ == "__main__":
    main()
