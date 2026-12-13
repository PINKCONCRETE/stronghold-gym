"""Archive a live input and SHA-256 of each frozen post-drain frame for offline verification."""

import argparse
import gzip
import hashlib
import json
import shutil
from pathlib import Path
from typing import Any


def js_integer(text: str) -> float:
    value = float(text)
    if len(text) > 15 and int(value) != int(text):
        raise ValueError(f"integer outside the exact binary64 domain: {text}")
    return value


def read_numbers(raw: bytes | str) -> Any:
    return json.loads(raw, parse_int=js_integer)


def state_digest(state: object) -> str:
    # Sorting object keys retains array order. Binary64 shortest-roundtrip formatting
    # retains signed zero. JSON booleans, strings and numbers remain distinct.
    payload = json.dumps(state, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode("ascii")).hexdigest()


def result_wire(value: object) -> object:
    if isinstance(value, list):
        return [result_wire(item) for item in value]
    if isinstance(value, dict):
        if value == {"$undefined": True}:
            return None
        return {k: result_wire(v) for k, v in value.items() if v != {"$undefined": True}}
    return value


def archive(source: Path, destination: Path) -> None:
    start = json.loads(gzip.decompress((source / "input.json.gz").read_bytes()))["state"]["tick"]
    manifest = json.loads((source / "manifest.json").read_bytes())
    records = []
    for tick in range(start + 1, manifest["terminalTicks"] + 1):
        frame = read_numbers(gzip.decompress((source / "frames" / f"{tick}.json.gz").read_bytes()))
        if frame["tick"] != tick or frame["lifecycle"]["finished"] != (
            tick == manifest["terminalTicks"]
        ):
            raise ValueError(f"unexpected frame boundary at {tick}")
        records.append(state_digest(frame))
    destination.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source / "input.json.gz", destination / "input.json.gz")
    shutil.copyfile(source / "manifest.json", destination / "manifest.json")
    if (source / "initial.json.gz").is_file():
        shutil.copyfile(source / "initial.json.gz", destination / "initial.json.gz")
    terminal = json.loads(
        gzip.decompress((source / "frames" / f"{manifest['terminalTicks']}.json.gz").read_bytes())
    )
    receipt = {
        "ticks": terminal["tick"],
        "rng": terminal["rng"],
        "result": result_wire(terminal["lifecycle"]["settlement"]["result"]),
    }
    (destination / "result.json.gz").write_bytes(
        gzip.compress(json.dumps(receipt, separators=(",", ":")).encode(), mtime=0)
    )
    (destination / "frame-sha256.json.gz").write_bytes(
        gzip.compress(json.dumps(records).encode(), mtime=0)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    archive(args.source, args.destination)
