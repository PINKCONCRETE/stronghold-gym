"""Compare one real tick or an isolated automatic redeployment with the frozen full state."""

import argparse
import gzip
import json
import os
import subprocess
import tempfile
from pathlib import Path

from check_field import first_difference, runtime_env, verify_guard

ROOT = Path(__file__).resolve().parents[2]
CASES = ROOT / "research/v7/raw/v72"


def verify(path, binary, isolated=False):
    case = json.loads(gzip.decompress(path.read_bytes()))
    entry = case["entry"]
    if "additions" in case:
        state = json.loads(
            gzip.decompress((CASES.parent / "v71/field-1487-input.json.gz").read_bytes())
        )["state"]
        for keys, previous, value in case["additions"]:
            parent = state
            for key in keys[:-1]:
                parent = parent[key]
            key = keys[-1]
            if (previous is None and key in parent) or parent.get(key) != previous:
                raise ValueError(f"archive mismatch at {keys}")
            parent[key] = value
    else:
        state = case["state"]
    payload = json.dumps({"entry": entry, "state": state}, separators=(",", ":")).encode()
    args = ["run", "1"] if entry == "tick" else [entry]
    with tempfile.TemporaryDirectory() as cwd:
        if isolated:
            from windows_isolation import run_isolated

            result = run_isolated(binary, args, payload, cwd, runtime_env(cwd))
        else:
            result = subprocess.run(
                [binary, *args],
                input=payload,
                capture_output=True,
                env=runtime_env(cwd),
                cwd=cwd,
                timeout=30,
            )
    if result.returncode:
        raise ValueError((result.stderr or result.stdout)[-500:].decode())
    row = json.loads(result.stdout)
    if row["at"] != ("frame" if entry == "tick" else entry):
        raise ValueError(f"unexpected boundary {row['at']}")
    if difference := first_difference(case["expected"], row["state"]):
        raise ValueError(f"{path.name}: {difference}")
    return {"tick": state["tick"], "entry": entry, "rng": row["state"]["rng"], "completed": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", nargs="*", type=Path)
    parser.add_argument(
        "--bin",
        type=Path,
        default=ROOT / "target/release" / ("ash-field.exe" if os.name == "nt" else "ash-field"),
    )
    parser.add_argument("--windows-isolated", action="store_true")
    args = parser.parse_args()
    binary = args.bin.resolve()
    guard = (
        verify_guard(binary.parent / "examples/field_isolation_probe.exe")
        if args.windows_isolated
        else None
    )
    for path in args.cases or sorted(CASES.glob("[0-9]*.json.gz")):
        print(json.dumps({**verify(path, binary, args.windows_isolated), "isolation": guard}))


if __name__ == "__main__":
    main()
