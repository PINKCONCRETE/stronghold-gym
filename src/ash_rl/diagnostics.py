"""Hardware & runtime preflight check for local RTX 4060 and multi-GPU (e.g. 4x B20Z) hosts."""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
import sys


def _probe_node() -> str:
    node = shutil.which("node")
    if node is None:
        return "NOT FOUND"
    proc = subprocess.run([node, "--version"], capture_output=True, text=True, check=False)
    return f"{node} ({proc.stdout.strip()})"


def _probe_torch() -> list[str]:
    try:
        import torch
    except ImportError:
        return ["PyTorch: not installed (install with `uv sync --extra rl`)"]

    lines = [
        f"PyTorch: {torch.__version__}",
        f"CUDA available: {torch.cuda.is_available()}",
    ]
    if torch.cuda.is_available():
        count = torch.cuda.device_count()
        lines.append(f"CUDA device count: {count}")
        for idx in range(count):
            props = torch.cuda.get_device_properties(idx)
            vram_gb = props.total_memory / (1024**3)
            lines.append(
                f"  GPU[{idx}]: {props.name} | VRAM={vram_gb:.1f} GiB | "
                f"SM={props.major}.{props.minor}"
            )
    return lines


def main() -> None:
    cpu_count = os.cpu_count() or 1
    recommended_workers = max(1, cpu_count - 2)
    print(f"OS / Arch          : {platform.system()} {platform.release()} ({platform.machine()})")
    print(f"Python             : {sys.version.split()[0]}")
    print(
        f"CPU logical cores  : {cpu_count} "
        f"(est. Node workers cap: {recommended_workers}, ~0.5 GB RAM each)"
    )
    print(f"Node.js            : {_probe_node()}")
    print(f"Git                : {shutil.which('git') or 'NOT FOUND'}")
    for line in _probe_torch():
        print(line)


if __name__ == "__main__":
    main()
