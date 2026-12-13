"""Verify an ordinary boss runner against both frozen field states and the owning match clock."""

import argparse
import gzip
import hashlib
import json
import subprocess
import tempfile
from pathlib import Path

from archive_rollout import read_numbers, state_digest
from check_field import first_difference, runtime_env, verify_guard


def check(directory, oracle_file, binary, output, isolated, limit):
    def unpack(file):
        return gzip.decompress(file.read_bytes())

    clock = json.loads((directory / "match-clock.json").read_bytes())
    oracle = next(
        g
        for g in json.loads(unpack(oracle_file))
        if g["orderSha256"] == clock["orderSha256"] and g["matchSeed"] == clock["matchSeed"]
    )
    if len(oracle["fields"]) != 1 or clock["fieldIds"] != [oracle["fields"][0]["fieldId"]]:
        raise ValueError("expected the ordinary single-field match capture")
    frozen = oracle["fields"][0]
    limit_ticks = frozen["ticks"] if limit == "terminal" else int(limit)
    if not 1 <= limit_ticks <= frozen["ticks"]:
        raise ValueError("invalid sweep limit")
    start = {"config": clock["config"], "fields": [json.loads(unpack(directory / "input.json.gz"))]}
    context_file = directory / "match-context.json.gz"
    context = json.loads(unpack(context_file)) if context_file.exists() else None
    if context:
        start["finalAssault"] = context["initial"]
    damage_changes = dict(context["damageChanges"]) if context else {}
    players = context["initial"]["players"] if context else []
    damage = [p["bossDamage"] for p in players]
    raw = json.dumps(start, separators=(",", ":")).encode()
    output.mkdir(parents=True, exist_ok=True)
    hashes = json.loads(unpack(directory / "frame-sha256.json.gz"))
    if len(hashes) < limit_ticks:
        raise ValueError("missing Oracle sweep hashes")
    final = unpack(directory / "match-end.json.gz")
    if read_numbers(final)["tick"] != frozen["ticks"]:
        raise ValueError("forceEnd capture does not match recorded match clock")
    if limit_ticks == frozen["ticks"]:
        hashes[limit_ticks - 1] = state_digest(read_numbers(final))
    changes = dict(clock["lpChanges"])
    expected_lp = clock["config"]["teamLp"]
    seat_changes = dict(clock.get("seatLpChanges", ()))
    expected_seats = clock["config"].get("seatEntryLp")
    expected_receipt = {"ticks": frozen["ticks"], "rng": frozen["rng"], "result": frozen["result"]}
    blocker = None
    previous = None
    verified = 0
    guard = verify_guard(binary.parent / "examples/field_isolation_probe.exe") if isolated else None
    with tempfile.TemporaryDirectory() as cwd, tempfile.TemporaryFile() as stdout:

        def execute(args, sink):
            if isolated:
                from windows_isolation import run_isolated

                return run_isolated(binary, args, raw, cwd, runtime_env(cwd), stdout_sink=sink)
            return subprocess.run(
                [binary, *args],
                input=raw,
                stdout=sink,
                stderr=subprocess.PIPE,
                cwd=cwd,
                env=runtime_env(cwd),
            )

        result = execute(["boss-run", limit], stdout)
        if result.returncode not in (0, 2):
            raise RuntimeError(result.stderr.decode())
        stdout.seek(0)
        for line in stdout:
            row = read_numbers(line)
            if row["at"] == "blocked":
                blocker = row["reason"]
                break
            tick = verified + 1
            expected_lp = changes.get(tick, expected_lp)
            expected_seats = seat_changes.get(tick, expected_seats)
            damage = damage_changes.get(tick, damage)
            if (
                row["at"] != "sweep"
                or row["tick"] != tick
                or len(row["fields"]) != 1
                or row["teamLp"] != expected_lp
                or row.get("seatLp") != expected_seats
            ):
                blocker = f"incorrect match clock or team LP at sweep {tick}"
                break
            if context and row.get("matchPlayers") != [
                {**p, "bossDamage": d} for p, d in zip(players, damage, strict=True)
            ]:
                blocker = f"match-level player damage ledger at sweep {tick}"
                break
            field = row["fields"][0]
            pool = field["lifecycle"]["settlement"]
            if (
                row["hp"] != pool["bossHp"]
                or row["shares"] != pool["bossShares"]
                or state_digest(field) != hashes[tick - 1]
            ):
                blocker = f"shared pool or field state at sweep {tick}"
                break
            previous = line
            verified = tick
        if blocker is None and (result.returncode or verified != limit_ticks):
            raise ValueError("unexpected early exit")
        if blocker is None and verified == frozen["ticks"]:
            with tempfile.TemporaryFile() as final_output:
                settled = execute(["boss-battle"], final_output)
                if settled.returncode:
                    raise RuntimeError(settled.stderr.decode())
                final_output.seek(0)
                receipt = json.load(final_output)
            delta = first_difference(expected_receipt, receipt["receipts"][0])
            if (
                delta
                or receipt["hp"] != oracle["finalHp"]
                or receipt["shares"] != oracle["byPlayer"]
                or receipt.get("seatLp") != expected_seats
                or receipt["teamLp"] != expected_lp
                or receipt["ticks"] != verified
                or (context and first_difference(context["outcome"], receipt.get("matchOutcome")))
            ):
                raise ValueError(f"final settlement differs: {delta}")
    answer = {
        "verifiedSweeps": verified,
        "completed": blocker is None,
        "requested": limit,
        "matchSeed": clock["matchSeed"],
        "isolation": guard,
        "binarySha256": hashlib.sha256(binary.read_bytes()).hexdigest(),
    }
    if blocker is not None:
        repro = start
        if previous is not None:
            row = json.loads(previous)
            repro = {
                "config": {**start["config"], "teamLp": row["teamLp"]},
                "tick": verified,
                "overtimeApplied": row["overtimeApplied"],
                "fields": [{"entry": "tick", "state": s} for s in row["fields"]],
            }
            if context:
                repro["finalAssault"] = {**start["finalAssault"], "players": row["matchPlayers"]}
        file = output / f"boss-{verified}-input.json.gz"
        file.write_bytes(gzip.compress(json.dumps(repro, separators=(",", ":")).encode(), mtime=0))
        answer.update(blocker=blocker, repro=file.name)
    elif verified == frozen["ticks"]:
        answer.update(
            finalHp=oracle["finalHp"],
            teamLp=expected_lp,
            seatLp=expected_seats,
            rng=frozen["rng"],
            reason=frozen["result"]["reason"],
            settlementSha256=hashlib.sha256(
                json.dumps(expected_receipt, sort_keys=True, separators=(",", ":")).encode()
            ).hexdigest(),
        )
        if context:
            answer["matchOutcome"] = receipt["matchOutcome"]
    return answer


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--field", type=Path, default=Path("research/v7/raw/v73/ordinary-opening"))
    parser.add_argument(
        "--oracle", type=Path, default=Path("research/v7/raw/v72/boss-ordinary.json.gz")
    )
    parser.add_argument("--bin", type=Path, required=True)
    parser.add_argument("--windows-isolated", action="store_true")
    parser.add_argument("--limit", default="terminal")
    parser.add_argument("--repro", type=Path, required=True)
    args = parser.parse_args()
    receipt = check(
        args.field, args.oracle, args.bin.resolve(), args.repro, args.windows_isolated, args.limit
    )
    print(json.dumps(receipt))
    raise SystemExit(0 if receipt["completed"] else 2)
