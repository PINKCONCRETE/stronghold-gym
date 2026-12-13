"""Import one complete multi-field checkpoint and compare each requested FieldRunner sweep."""

import argparse
import gzip
import hashlib
import json
import subprocess
import tempfile
from pathlib import Path
from typing import IO, TYPE_CHECKING, Any

if TYPE_CHECKING or __package__:
    from .archive_rollout import read_numbers, state_digest
    from .check_field import first_difference, run_isolated, runtime_env, verify_guard
else:
    from archive_rollout import read_numbers, state_digest
    from check_field import first_difference, run_isolated, runtime_env, verify_guard


def numbers(raw: bytes) -> Any:
    # Keep integer IDs valid on restore and preserve signed binary64 zero in state comparisons.
    return json.loads(raw, parse_int=lambda token: -0.0 if token == "-0" else int(token))


def check(
    directory: Path, binary: Path, sweeps: int, output: Path, isolated: bool, *, tail: bool = False
) -> dict[str, Any]:
    with gzip.open(directory / ("tail-input.json.gz" if tail else "input.json.gz"), "rb") as fh:
        raw = fh.read()
    checkpoint = numbers(raw)
    start = checkpoint.get("tick", 0)
    checkpoint.setdefault("tick", start)
    checkpoint.setdefault("overtimeApplied", 0)
    digest_file = directory / "sweep-sha256.json"
    digests = json.loads(digest_file.read_bytes()) if digest_file.exists() else []
    if sweeps < 0 or any(
        i > len(digests) and not (directory / f"sweep-{i}.json.gz").is_file()
        for i in range(start + 1, start + sweeps + 1)
    ):
        raise ValueError("Each requested sweep needs a full frame or a frozen full-state digest")
    if len(checkpoint["fields"]) < 2:
        raise ValueError("A coupled capture requires multiple fields")
    out: dict[str, Any] = {
        "start": start,
        "verifiedSweeps": 0,
        "requestedSweeps": sweeps,
        "binarySha256": hashlib.sha256(binary.read_bytes()).hexdigest(),
    }
    if isolated:
        out["isolation"] = verify_guard(binary.parent / "examples/field_isolation_probe.exe")
    with tempfile.TemporaryDirectory() as cwd:

        def run(args: list[str], stream: IO[bytes]) -> subprocess.CompletedProcess[bytes]:
            if isolated:
                return run_isolated(binary, args, raw, cwd, runtime_env(cwd), stdout_sink=stream)
            return subprocess.run(
                [binary, *args],
                input=raw,
                stdout=stream,
                stderr=subprocess.PIPE,
                cwd=cwd,
                env=runtime_env(cwd),
            )

        with tempfile.TemporaryFile() as restored:
            proc = run(["boss-snapshot", "0"], restored)
            if proc.returncode:
                raise RuntimeError(proc.stderr.decode())
            restored.seek(0)
            diff = first_difference(checkpoint, numbers(restored.read()))
            if diff:
                raise ValueError(f"Joint opening import differs at {diff}")
        out["jointImportMatches"] = True
        if sweeps:
            with tempfile.TemporaryFile() as stream:
                proc = run(["boss-run", str(sweeps)], stream)
                if proc.returncode not in (0, 2):
                    raise RuntimeError(proc.stderr.decode())
                stream.seek(0)
                for line in stream:
                    frame = numbers(line)
                    if frame.get("at") == "blocked":
                        out["firstDifference"] = {"reason": frame["reason"]}
                        break
                    t = start + out["verifiedSweeps"] + 1
                    archived = directory / f"sweep-{t}.json.gz"
                    if archived.is_file():
                        with gzip.open(archived, "rb") as fh:
                            diff = first_difference(numbers(fh.read()), frame)
                    else:
                        digest = state_digest(read_numbers(line))
                        diff = first_difference(digests[t - 1], digest, f"sweep[{t}].sha256")
                    if diff:
                        out["firstDifference"] = diff
                        break
                    final_assault = checkpoint.get("finalAssault")
                    checkpoint = {
                        "config": {**checkpoint["config"], "teamLp": frame["teamLp"]},
                        "tick": t,
                        "overtimeApplied": frame["overtimeApplied"],
                        "fields": [{"entry": "tick", "state": f} for f in frame["fields"]],
                    }
                    if final_assault is not None:
                        checkpoint["finalAssault"] = {
                            **final_assault,
                            "players": frame["matchPlayers"],
                        }
                    out["verifiedSweeps"] += 1
                if out["verifiedSweeps"] != sweeps and "firstDifference" not in out:
                    raise ValueError("Native stream ended before the requested live sweep")
    if "firstDifference" in out:
        output.mkdir(parents=True, exist_ok=True)
        file = output / f"before-sweep-{checkpoint['tick'] + 1}.json.gz"
        file.write_bytes(
            gzip.compress(json.dumps(checkpoint, separators=(",", ":")).encode(), mtime=0)
        )
        out["reproducer"] = file.name
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, default=Path("research/v7/raw/v73/hidden-coupled"))
    parser.add_argument("--bin", type=Path, required=True)
    parser.add_argument(
        "--tail", action="store_true", help="resume from the saved pre-terminal sweep"
    )
    parser.add_argument("--sweeps", type=int, default=1)
    parser.add_argument("--repro", type=Path, required=True)
    parser.add_argument("--windows-isolated", action="store_true")
    args = parser.parse_args()
    result = check(
        args.capture,
        args.bin.resolve(),
        args.sweeps,
        args.repro,
        args.windows_isolated,
        tail=args.tail,
    )
    print(json.dumps(result, ensure_ascii=False))
    raise SystemExit(2 if "firstDifference" in result else 0)
