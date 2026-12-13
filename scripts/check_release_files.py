"""Check the Git index, including force-added files, before publishing Gym sources."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
LOCAL_TREES = {"data", "runs", "target", "assets", "human_replays", "checkpoints", "wandb"}
GENERATED_RULES = {
    "crates/ash-sim/src/raw_field/catalog.json",
    "crates/ash-sim/src/opening_catalog.json",
}
BINARY_SUFFIXES = {
    ".png",
    ".jpg",
    ".jpeg",
    ".bmp",
    ".webp",
    ".gif",
    ".mp3",
    ".ogg",
    ".wav",
    ".mp4",
    ".pt",
    ".pth",
    ".ckpt",
    ".onnx",
    ".safetensors",
    ".npz",
    ".npy",
    ".pyd",
    ".dll",
    ".so",
    ".exe",
    ".whl",
    ".zip",
    ".cpuprofile",
    ".profdata",
    ".profraw",
    ".log",
    ".pem",
    ".key",
    ".pfx",
}


def forbidden(name: str) -> bool:
    path = PurePosixPath(name.lower())
    return (
        path.parts[0] in LOCAL_TREES
        or path.as_posix() in GENERATED_RULES
        or bool(set(path.parts) & {".cache", ".venv", "__pycache__", "node_modules"})
        or path.name == ".env"
        or path.name.startswith(".env.")
        or path.suffix in BINARY_SUFFIXES
        or (path.suffix == ".gz" and not path.name.endswith((".json.gz", ".jsonl.gz")))
    )


def main() -> None:
    entries = subprocess.check_output(["git", "ls-files", "-z"], cwd=ROOT).split(b"\0")
    names = [os.fsdecode(raw) for raw in entries if raw]
    rejected = sorted(filter(forbidden, names))
    if rejected:
        raise SystemExit("Files outside the source release scope:\n" + "\n".join(rejected))
    print(f"Checked {len(names)} tracked paths")


if __name__ == "__main__":
    main()
