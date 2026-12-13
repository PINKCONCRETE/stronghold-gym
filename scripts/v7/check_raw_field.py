"""Verify a single constructor input against frozen full-state digests and the settlement."""

import argparse
import gzip
import hashlib
import json
import subprocess
import tempfile
from pathlib import Path
from typing import IO, TYPE_CHECKING, Any, Never

if TYPE_CHECKING or __package__:
    from .archive_rollout import read_numbers, state_digest
    from .check_field import run_isolated, runtime_env, verify_guard
else:
    from archive_rollout import read_numbers, state_digest
    from check_field import run_isolated, runtime_env, verify_guard


def raw_options(directory: Path, manifest: dict[str, object]) -> bytes:
    options = directory / "initial.json.gz"
    if options.exists():
        return gzip.decompress(options.read_bytes())
    archive = Path(__file__).resolve().parents[2] / "research/v6/raw/r13-fields.json.gz"
    row = json.loads(gzip.decompress(archive.read_bytes()))[manifest["field"]]
    initial = row["initial"]
    initial["seed"] = manifest["fieldSeed"]
    return json.dumps(initial, separators=(",", ":")).encode()


def check(
    directory: Path,
    binary: Path,
    isolated: bool,
    receipt_only: bool = False,
    repro: Path | None = None,
) -> dict[str, Any]:
    binary = binary.resolve()
    manifest = json.loads((directory / "manifest.json").read_bytes())
    raw = raw_options(directory, manifest)
    output = repro or Path("runs/v73/raw-first-difference") / directory.name

    def fail(filename: str, content: bytes, message: str) -> Never:
        output.mkdir(parents=True, exist_ok=True)
        path = output / filename
        path.write_bytes(gzip.compress(content, mtime=0))
        raise ValueError(f"{message}; reproducer: {path}")

    initial_digest = manifest.get("initialStateSha256")
    if not initial_digest:
        oracle = read_numbers(gzip.decompress((directory / "input.json.gz").read_bytes()))
        initial_digest = state_digest(oracle["state"])
    frames = json.loads(gzip.decompress((directory / "frame-sha256.json.gz").read_bytes()))
    expected = json.loads(gzip.decompress((directory / "result.json.gz").read_bytes()))
    if len(frames) != expected["ticks"] or expected["ticks"] != manifest["terminalTicks"]:
        raise ValueError("incomplete Oracle frame archive")
    isolation = (
        verify_guard(binary.parent / "examples/field_isolation_probe.exe") if isolated else None
    )
    with tempfile.TemporaryDirectory() as temp:

        def run(args: list[str], out: IO[bytes]) -> int:
            if isolated:
                proc = run_isolated(binary, args, raw, temp, runtime_env(temp), stdout_sink=out)
            else:
                proc = subprocess.run(
                    [binary, *args],
                    input=raw,
                    stdout=out,
                    stderr=subprocess.PIPE,
                    cwd=temp,
                    env=runtime_env(temp),
                )
            if proc.returncode and not (args[0] == "raw-run" and proc.returncode == 2):
                fail("raw-options.json.gz", raw, proc.stderr.decode() or f"{args[0]} failed")
            out.seek(0)
            return proc.returncode

        with tempfile.TemporaryFile() as out:
            run(["construct"], out)
            initial = out.read()
            if state_digest(read_numbers(initial)) != initial_digest:
                fail("raw-options.json.gz", raw, "raw constructor state differs at Tick 0")
        if not receipt_only:
            with tempfile.TemporaryFile() as out:
                code = run(["raw-run", "terminal"], out)
                previous = None
                for tick, digest in enumerate(frames, start=1):
                    line = out.readline()
                    record = read_numbers(line) if line else {}
                    if (
                        record.get("at") != "frame"
                        or record["state"]["tick"] != tick
                        or state_digest(record["state"]) != digest
                    ):
                        # Reparse just the last good line with typed integers for Rust restore.
                        # The full-state digest normalizes every number to binary64.
                        if previous is None:
                            state = initial
                        else:
                            saved = json.loads(
                                previous, parse_int=lambda s: -0.0 if s == "-0" else int(s)
                            )
                            state = json.dumps(saved["state"], separators=(",", ":")).encode()
                        fail(
                            f"before-tick-{tick}.json.gz",
                            b'{"entry":"tick","state":' + state + b"}",
                            f"first raw field difference at Tick {tick}: "
                            f"{record.get('reason', 'frame digest or clock')}",
                        )
                    previous = line
                if code or out.read(1):
                    fail(
                        "raw-options.json.gz",
                        raw,
                        "native run did not stop at the Oracle terminal tick",
                    )
        with tempfile.TemporaryFile() as out:
            run(["raw-battle"], out)
            if json.load(out) != expected:
                fail("raw-options.json.gz", raw, "raw field terminal receipt differs")
    return {
        "terminalTicks": expected["ticks"],
        "verifiedFrames": 0 if receipt_only else expected["ticks"],
        "rng": expected["rng"],
        "result": manifest["terminal"],
        "initialStateSha256": initial_digest,
        "isolation": isolation,
        "binarySha256": hashlib.sha256(binary.read_bytes()).hexdigest(),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--bin", required=True, type=Path)
    parser.add_argument("--windows-isolated", action="store_true")
    parser.add_argument(
        "--repro", type=Path, help="directory for the last verified input on failure"
    )
    parser.add_argument(
        "--receipt-only", action="store_true", help="Check Tick 0 and terminal receipt only"
    )
    args = parser.parse_args()
    print(
        json.dumps(
            check(args.directory, args.bin, args.windows_isolated, args.receipt_only, args.repro)
        )
    )
