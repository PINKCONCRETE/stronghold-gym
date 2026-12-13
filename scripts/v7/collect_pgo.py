"""Collect LLVM profile counts on a fixed subset of the accepted field and opening fixtures."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

from bench_fields import extension
from check_raw_field import raw_options
from profile_panel import ARCHIVE, PGO_FIELDS, PGO_SEED


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("library", type=Path)
    args = parser.parse_args()
    native = extension(args.library.resolve())
    # Single worker keeps instrumentation counters independent of contention.
    pool = native.NativeFieldPool(1)
    for name in PGO_FIELDS:
        directory = ARCHIVE / name
        manifest = json.loads((directory / "manifest.json").read_bytes())
        raw = raw_options(directory, manifest)
        expected = json.loads(gzip.decompress((directory / "result.json.gz").read_bytes()))
        for result in pool.resolve_raw([raw, raw]):
            if json.loads(result) != expected:
                raise ValueError(f"Profile collection diverged in {name}")
        print(f"{name} x 2", flush=True)

    fixtures = ARCHIVE.parent / "v73"
    panel = json.loads(gzip.decompress((fixtures / "policy-normal.json.gz").read_bytes()))
    case = next(c for c in panel["cases"] if c["seed"] == PGO_SEED)
    logs = (fixtures / "native-gym-draft.jsonl").read_text(encoding="utf-8").splitlines()
    tape = next(row for row in map(json.loads, logs) if row["seed"] == PGO_SEED)
    target = tape["readyTransitions"][3]["after"]
    reset = pool.reset_openings(case["mode"], [PGO_SEED] * 4, case["seats"], b"{}", [None] * 4)
    openings = [row[0] for row in reset]

    for row in tape["picks"]:
        draft = pool.step_drafts(openings, [(row["seat"], row["action"][0])] * len(openings))
        if any(isinstance(r, str) for r in draft):
            raise ValueError("Unexpected draft failure")
    for row in tape["prepTape"][:-1]:
        outcomes = pool.step_preparations(openings, [row["action"]] * len(openings))
        if any(isinstance(r, str) for r in outcomes):
            raise ValueError("Unexpected preparation failure")
    for index, match in enumerate(openings):
        if match.ready(tape["prepTape"][-1]["seat"]) is not None:
            raise ValueError("Expected the last Ready")
        if index == 0:
            if json.loads(match.resolve_normal_fields()) != case["receipts"]:
                raise ValueError("Profile collection diverged in normal combat")
            match.resolve_post_combat()
            match.settle_round_one()
            frame = match.advance_prep_wire()
        else:
            frame, settled, seats = match.finish_round()
            if settled != 1 or len(seats) != case["seats"]:
                raise ValueError("Incomplete R1 settlement")
        if hashlib.sha256(frame).hexdigest() != target:
            raise ValueError("Profile collection diverged at R2")
    repeated = pool.reset_openings(case["mode"], [PGO_SEED] * 4, case["seats"], b"{}", openings)
    if any(row[1:] != reset[i][1:] for i, row in enumerate(repeated)):
        raise ValueError("Reset drift after completing R1")
    print(f"Seed {PGO_SEED} through R2 opening x {len(openings)}")


if __name__ == "__main__":
    main()
