"""Compare uninterrupted native frames to separately captured, post-drain oracle frames."""

import argparse
import gzip
import hashlib
import json
import os
import subprocess
import tempfile
from contextlib import ExitStack
from pathlib import Path

from archive_rollout import read_numbers, state_digest
from check_field import first_difference, read, runtime_env, verify_guard


def check(directory, binary, limit, repro, isolated=False, oracle_frames=None):
    raw = read(directory, "input")
    previous = json.loads(raw)["state"]
    start = previous["tick"]
    if limit != "terminal" and (not limit.isdecimal() or int(limit) < 1):
        raise ValueError("expected a positive tick count or terminal")
    blocker = difference = None
    previous_line = None
    with (
        ExitStack() as files,
        tempfile.TemporaryDirectory() as cwd,
        tempfile.TemporaryFile() as output,
    ):
        archive = directory / "frames.jsonl.gz"
        frames = files.enter_context(gzip.open(archive)) if archive.exists() else None
        digest_file = directory / "frame-sha256.json.gz"
        digests = (
            json.loads(gzip.decompress(digest_file.read_bytes())) if digest_file.exists() else None
        )
        if isolated:
            from windows_isolation import run_isolated

            result = run_isolated(
                binary, ["run", limit], raw, cwd, runtime_env(cwd), stdout_sink=output
            )
        else:
            result = subprocess.run(
                [binary, "run", limit],
                input=raw,
                stdout=output,
                stderr=subprocess.PIPE,
                cwd=cwd,
                env=runtime_env(cwd),
            )
        if result.returncode not in (0, 2):
            raise RuntimeError(result.stderr.decode())
        output.seek(0)
        for line in output:
            row = read_numbers(line) if digests is not None else json.loads(line)
            if row["at"] == "blocked":
                blocker = row["reason"]
                if output.read(1) or result.returncode != 2:
                    raise ValueError("invalid blocked receipt")
                break
            if row["at"] != "frame" or row["state"]["tick"] != previous["tick"] + 1:
                raise ValueError("unexpected continuation boundary")
            if digests is not None:
                tick = int(row["state"]["tick"])
                want = digests[tick - start - 1]
                got = state_digest(row["state"])
                if got != want:
                    difference = {"tick": tick, "expectedSha256": want, "nativeSha256": got}
                    if oracle_frames is not None:
                        frozen = gzip.decompress((oracle_frames / f"{tick}.json.gz").read_bytes())
                        if state_digest(read_numbers(frozen)) != want:
                            raise ValueError(f"Oracle frame {tick} does not match archived digest")
                        difference["field"] = first_difference(
                            json.loads(frozen), json.loads(line)["state"]
                        )
                    break
                # Keep the native transport schema when saving a first-difference input.
                previous_line = line
                previous = row["state"]
                continue
            if frames is not None:
                frame = next(frames, None)
                if frame is None:
                    tick = row["state"]["tick"]
                    raise ValueError(f"missing archived Oracle state for tick {tick}")
                expected = json.loads(frame)
            else:
                oracle = directory / "frames" / f"{row['state']['tick']}.json.gz"
                with gzip.open(oracle) as stream:
                    expected = json.load(stream)
            difference = first_difference(expected, row["state"])
            if difference:
                break
            previous = row["state"]
    if result.returncode == 2 and not (difference or blocker):
        raise ValueError("native exited without blocker")
    complete = not (blocker or difference)
    if complete and previous["lifecycle"]["finished"]:
        manifest = json.loads((directory / "manifest.json").read_bytes())
        if (previous["tick"], previous["rng"]) != (manifest["terminalTicks"], manifest["finalRng"]):
            raise ValueError("terminal clock or RNG differs from the archived battle")
    if (
        complete
        and previous["lifecycle"]["finished"] is not True
        and (limit == "terminal" or previous["tick"] - start != int(limit))
    ):
        raise ValueError("early successful exit")
    receipt = {
        "requested": limit,
        "start": start,
        "verifiedTicks": int(previous["tick"]) - start,
        "lastVerifiedState": int(previous["tick"]),
        "finished": previous["lifecycle"]["finished"],
        "completed": complete,
        "rng": int(previous["rng"]),
    }
    if not complete:
        if previous_line is not None:
            previous = json.loads(previous_line)["state"]
        repro.mkdir(parents=True, exist_ok=True)
        name = f"field-{previous['tick']}-input.json.gz"
        payload = json.dumps({"entry": "tick", "state": previous}, separators=(",", ":")).encode()
        (repro / name).write_bytes(gzip.compress(payload, mtime=0))
        receipt.update(firstFailingTick=previous["tick"], repro=name)
        receipt["blocker" if blocker else "difference"] = blocker or difference
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("limits", nargs="+")
    parser.add_argument(
        "--bin",
        type=Path,
        default=Path("target/release/ash-field" + (".exe" if os.name == "nt" else "")),
    )
    parser.add_argument("--repro", type=Path, required=True)
    parser.add_argument(
        "--oracle-frames",
        type=Path,
        help="expanded frozen frames for detailed hash mismatch diagnosis",
    )
    parser.add_argument("--windows-isolated", action="store_true")
    args = parser.parse_args()
    complete = True
    binary = args.bin.resolve()
    binary_hash = hashlib.sha256(binary.read_bytes()).hexdigest()
    isolation = (
        verify_guard(binary.parent / "examples/field_isolation_probe.exe")
        if args.windows_isolated
        else None
    )
    for limit in args.limits:
        receipt = check(
            args.directory, binary, limit, args.repro, args.windows_isolated, args.oracle_frames
        )
        receipt["isolation"] = isolation
        receipt["binarySha256"] = binary_hash
        print(json.dumps(receipt, ensure_ascii=False))
        complete &= receipt["completed"]
    return 0 if complete else 2


if __name__ == "__main__":
    raise SystemExit(main())
