"""Verify paired work and hash the portable evidence bundle; text uses canonical LF."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path


def records(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    raw = args.root / "raw"
    pairs = 0
    for panel in sorted(raw.glob("ppo-*/results.jsonl")):
        seen = {}
        reference = None
        for r in records(panel):
            key = r["pair"], r["arm"]
            assert key not in seen and r["equal_work"], (panel, key)
            work = [
                (
                    u["tape_sha256"],
                    u["matches"],
                    u["learner_decisions"],
                    u["nonforced_decisions"],
                    u["optimizer_samples"],
                )
                for u in r["updates"]
            ]
            if reference is None:
                reference = work
            assert work == reference, (panel, key)
            seen[key] = work
        assert seen and all((n, side) in seen for n, _ in seen for side in ("base", "candidate"))
        pairs += len(seen) // 2
    tapes = records(raw / "ppo-r13-tapes.jsonl")
    expected_boundaries = [(t["seed"], len(t["actions"]) + 1) for t in tapes]
    for run in (
        "ppo-diff",
        "active-fields-diff",
        "adaptive-ppo-diff",
        "skill-ppo-diff",
        "buff-skill-ppo-diff",
    ):
        assert [
            (r["seed"], r["compared_boundaries"]) for r in records(raw / (run + ".jsonl"))
        ] == expected_boundaries
    oracle = json.loads((raw / "events-r13-node.json").read_bytes())
    assert len(oracle) == 6
    for f in (
        "events-r13-hybrid.json",
        "skill-events-node.json",
        "skill-events-hybrid.json",
        "buff-events-node.json",
        "buff-events-hybrid.json",
    ):
        assert oracle == json.loads((raw / f).read_bytes()), ("Changed R13/Boss callback order", f)
    hidden = json.loads((raw / "hidden-panel/settlement.json").read_bytes())
    for panel in ("hidden-panel", "hidden-active"):
        for row in records(raw / panel / "results.jsonl"):
            assert row["hash"] == hidden["hash"] and row["labels"] == len(hidden["frame_hashes"])
            assert (
                sum(v["ticks"] for k, v in row["phases"].items() if k != "equipped_skill") == 917161
            )
    legal = records(raw / "legal-tuples.jsonl")
    for tape in tapes:
        visible = [r for r in legal if r["seed"] == tape["seed"] and "legal" in r]
        assert [r["boundary"] for r in visible] == list(range(len(tape["actions"])))
        tested = [r for r in legal if r["seed"] == tape["seed"] and "executed" in r]
        if tested:
            boundary = tested[0]["boundary"]
            assert all(r["boundary"] == boundary for r in tested)
            assert len({tuple(r["executed"]) for r in tested}) == visible[boundary]["legal"]
    witness = records(raw / "ppo-witness.jsonl")
    for r in tapes:
        frames = [s for s in witness if s["seed"] == r["seed"]]
        assert len(frames) == 1 + len(r["actions"])
        assert [s["action"] for s in frames[:-1]] == r["actions"]
        assert [s["boundary"] for s in frames] == list(range(len(frames)))
        assert frames[-1]["action"] is None
    soak = raw / "training-soak"
    with gzip.open(soak / "tapes.jsonl.gz", "rb") as stream:
        metrics = records(soak / "metrics.jsonl")
        for measured, index in zip(metrics, records(soak / "tapes-index.jsonl"), strict=True):
            chunk = [stream.readline() for _ in range(index["games"])]
            assert hashlib.sha256(b"".join(chunk)).hexdigest() == index["replay_file_sha256_lf"]
            assert measured["tape_sha256"] == index["rollout_frame_action_hash"]
            games = [json.loads(line) for line in chunk]
            assert all(g["behavior_update"] == measured["update"] - 1 for g in games)
            assert [g["seed"] for g in games] == [m["seed"] for m in measured["matches"]]
        assert not stream.read(1)
    paths = sorted(
        f for stem in ("raw", "tables") for f in (args.root / stem).rglob("*") if f.is_file()
    )
    lines = []
    for p in paths:
        data = p.read_bytes()
        if p.suffix != ".gz":
            data = data.replace(b"\r\n", b"\n")
        assert data, p
        lines.append(hashlib.sha256(data).hexdigest() + "  " + p.relative_to(args.root).as_posix())
    expected = "\n".join(lines) + "\n"
    sums = args.root / "SHA256SUMS.txt"
    if args.write:
        sums.write_text(expected, encoding="utf8", newline="\n")
    else:
        assert sums.read_text(encoding="utf8") == expected, "Evidence manifest mismatch"
    print(json.dumps(dict(files=len(paths), paired_runs=pairs, ppo_boundaries=len(witness))))


if __name__ == "__main__":
    main()
