"""Compare native callback and phase boundaries with an independently saved offline oracle."""

import argparse
import gzip
import json
import os
import socket
import struct
import subprocess
import tempfile
from importlib import import_module
from pathlib import Path
from typing import IO, Any


def first_difference(want: object, got: object, path: str = "$") -> dict[str, object] | None:
    if isinstance(want, dict) and isinstance(got, dict):
        for key in dict.fromkeys((*want, *got)):
            child = f"{path}.{key}"
            if key not in want or key not in got:
                return {"path": child, "missing_in": "oracle" if key not in want else "native"}
            if diff := first_difference(want[key], got[key], child):
                return diff
        return None
    if isinstance(want, list) and isinstance(got, list):
        for i, (a, b) in enumerate(zip(want, got, strict=False)):
            if diff := first_difference(a, b, f"{path}[{i}]"):
                return diff
        if len(want) == len(got):
            return None
        return {"path": path + ".length", "oracle": len(want), "native": len(got)}
    number = (int, float)
    if type(want) in number and type(got) in number:
        if isinstance(want, int) and isinstance(got, int):
            same = want == got
        else:
            same = struct.pack("!d", want) == struct.pack("!d", got)
    else:
        same = type(want) is type(got) and want == got
    return None if same else {"path": path, "oracle": want, "native": got}


def read(directory: Path, name: str) -> bytes:
    return gzip.decompress((directory / (name + ".json.gz")).read_bytes())


def runtime_env(isolated: str) -> dict[str, str]:
    keys = {
        "SYSTEMROOT",
        "WINDIR",
        "TMP",
        "TEMP",
        "USERPROFILE",
        "LOCALAPPDATA",
        "APPDATA",
        "PROGRAMDATA",
        "PROGRAMFILES",
        "PROGRAMFILES(X86)",
        "SYSTEMDRIVE",
        "ALLUSERSPROFILE",
        "PUBLIC",
        "HOMEDRIVE",
        "HOMEPATH",
    }
    return {**{k: v for k, v in os.environ.items() if k.upper() in keys}, "PATH": isolated}


def run_isolated(
    binary: Path,
    entry: str | list[str],
    raw: bytes,
    cwd: str,
    env: dict[str, str],
    *,
    stdout_sink: IO[bytes] | None = None,
) -> subprocess.CompletedProcess[bytes]:
    """Load the Win32 implementation only for an explicit isolated run."""
    module = (
        import_module(".windows_isolation", __package__)
        if __package__
        else import_module("windows_isolation")
    )
    process: subprocess.CompletedProcess[bytes] = module.run_isolated(
        binary, entry, raw, cwd, env, stdout_sink=stdout_sink
    )
    return process


def verify_guard(probe: Path) -> dict[str, Any]:
    with tempfile.TemporaryDirectory() as isolated, socket.socket() as server:
        server.bind(("127.0.0.1", 0))
        server.listen(2)
        # Verify the listener is reachable on this host before the negative control.
        with socket.create_connection(server.getsockname(), timeout=2), server.accept()[0]:
            pass
        r = run_isolated(probe, str(server.getsockname()[1]), b"", isolated, runtime_env(isolated))
        server.setblocking(False)
        try:
            unexpected, _ = server.accept()
        except BlockingIOError:
            pass
        else:
            unexpected.close()
            raise RuntimeError("The isolated process reached the listener")
    if r.returncode:
        raise RuntimeError(
            f"Windows isolation probe failed ({r.returncode}): {r.stdout!r} {r.stderr!r}"
        )
    receipt: dict[str, Any] = json.loads(r.stdout)
    return receipt


def check(
    directory: Path,
    binary: Path,
    entry: str,
    oracle: list[dict[str, Any]],
    required: tuple[str, ...] = (),
    guard: bool = False,
) -> dict[str, Any]:
    raw = read(directory, "input" if entry == "tick" else "buff-input")
    expected = oracle if entry == "tick" else [row for row in oracle if row["at"] == "buffs"]
    state = json.loads(raw)["state"]
    with tempfile.TemporaryDirectory() as isolated:
        env = runtime_env(isolated)
        if guard:
            result = run_isolated(binary, entry, raw, isolated, env)
        else:
            result = subprocess.run(
                [binary, entry],
                cwd=isolated,
                env=env,
                input=raw,
                capture_output=True,
                timeout=60,
            )
    if result.returncode not in (0, 2):
        raise RuntimeError(
            f"native import or execution failed ({result.returncode}): {result.stderr.decode()}"
        )
    rows = list(map(json.loads, result.stdout.splitlines()))
    blocked = rows.pop() if rows and rows[-1]["at"] == "blocked" else None
    if (result.returncode == 2) != bool(blocked):
        raise ValueError("native blocked exit and receipt disagree")
    if len(rows) > len(expected):
        raise ValueError("native emitted an extra boundary")
    for n, (want, got) in enumerate(zip(expected, rows, strict=False)):
        if diff := first_difference(want, got):
            raise ValueError(json.dumps({"entry": entry, "boundary": n, "firstDifference": diff}))
    labels = [r["at"] + (f"[{r['seq']}]" if "seq" in r else "") for r in rows]
    if labels[: len(required)] != list(required):
        raise ValueError(f"native regressed before required boundary {required}: {labels}")
    if (
        entry == "tick"
        and not blocked
        and (
            not rows
            or rows[-1]["at"] != "tickEnd"
            or rows[-1]["state"]["tick"] != state["tick"] + 1
        )
    ):
        raise ValueError("incomplete tick reported success")
    if not blocked and len(rows) != len(expected):
        raise ValueError("native completed without all expected boundaries")
    receipt: dict[str, Any] = {
        "entry": entry,
        "checkedBoundaries": labels,
        "completed": blocked is None,
        "unitsAtEntry": len(state["units"]),
        "liveSummonsAtEntry": sum(u["alive"] and u["kind"] == "token" for u in state["units"]),
    }
    if blocked:
        receipt["blocker"] = blocked["reason"]
        if len(rows) < len(expected):
            following = expected[len(rows)]
            receipt["nextOracleBoundary"] = following["at"]
            if "seq" in following:
                receipt["nextOracleSeq"] = following["seq"]
            if (
                rows
                and rows[-1]["state"].keys() == following["state"].keys()
                and ("units" in following["state"] or following.get("seq") == rows[-1].get("seq"))
            ):
                receipt["nextOracleDelta"] = first_difference(following["state"], rows[-1]["state"])
    return receipt


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="+")
    parser.add_argument(
        "--require-complete-tick",
        action="store_true",
        help="exit 2 if any native tick stops at an unimplemented mechanism",
    )
    parser.add_argument(
        "--windows-isolated",
        action="store_true",
        help="require AppContainer, child and dynamic code policies",
    )
    parser.add_argument(
        "--bin",
        type=Path,
        default=Path("target/release/ash-field" + (".exe" if os.name == "nt" else "")),
    )
    args = parser.parse_args()
    binary = args.bin.resolve()
    isolation = (
        verify_guard(binary.parent / "examples/field_isolation_probe.exe")
        if args.windows_isolated
        else None
    )
    incomplete = False
    for directory in args.directory:
        oracle = json.loads(read(directory, "expected"))
        manifest = json.loads((directory / "manifest.json").read_bytes())
        checkpoint = manifest["field"], manifest["fieldSeed"], manifest["tick"]
        reached = {
            (57, 1117291150, 1200): "attackCommit",
            (57, 374291, 1200): "attackCommit",
            (57, 1117291150, 15): "attackCommit",
            (57, 1117291150, 1201): "buffs",
            (56, 1562190710, 960): "attackCommit",
            (53, 935823018, 990): "enter[1]",
        }.get(checkpoint)
        for entry in ("tick", "buffs"):
            required: tuple[str, ...] = ()
            if checkpoint == (57, 1117291150, 1200) and entry == "tick":
                required = tuple(
                    f"{at}[{seq}]" for seq in (1, 3, 4, 9, 2) for at in ("enter", "return")
                )
                required += (
                    "scheduled",
                    "spawnAllocated[76]",
                    "deploy[76]",
                    "enemySpawn[76]",
                    "spawns",
                    "dp",
                    "buffs",
                    "attackCommit",
                )
            if entry == "buffs" and reached:
                required = ("buffs",)
            receipt = check(directory, binary, entry, oracle, required, args.windows_isolated)
            if entry == "tick" and reached and reached not in receipt["checkedBoundaries"]:
                raise ValueError(f"native regressed before {reached} for {checkpoint}")
            incomplete |= entry == "tick" and not receipt["completed"]
            print(
                json.dumps(
                    {**manifest, "isolation": isolation, **receipt},
                    ensure_ascii=False,
                    separators=(",", ":"),
                )
            )
    return 2 if args.require_complete_tick and incomplete else 0


if __name__ == "__main__":
    raise SystemExit(main())
