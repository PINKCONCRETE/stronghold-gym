"""Verify the V6 artifact index and consistency of complete-match and field receipts."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path


def rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf8").splitlines()]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("--write-index", action="store_true")
    a = p.parse_args()
    root = a.archive.resolve()
    index = root / "SHA256SUMS.txt"

    def file_hash(f):
        data = f.read_bytes()
        if f.suffix.lower() in {".csv", ".json", ".jsonl", ".log", ".md", ".txt"}:
            data = data.replace(b"\r\n", b"\n")
        return hashlib.sha256(data).hexdigest()

    files = sorted(
        (p for p in root.rglob("*") if p.is_file() and p != index),
        key=lambda p: p.relative_to(root).as_posix(),
    )
    manifest = "".join(f"{file_hash(f)}  {f.relative_to(root).as_posix()}\n" for f in files)
    if not a.write_index and manifest != index.read_text(encoding="utf8"):
        raise ValueError("V6 archive bytes or membership changed")
    raw = root / "raw"
    for item in json.loads((raw / "replay-manifest.json").read_bytes())["files"].values():
        if file_hash(root / item["path"]) != item["sha256"]:
            raise ValueError(f"Replay source differs: {item['path']}")
    r13 = rows(raw / "r13-bounty-verified.jsonl")[0]
    baseline = rows(raw / "r13-baseline.jsonl")
    if any(r["wire_reward_sha256"] != r13["wire_reward_sha256"] for r in baseline):
        raise ValueError("R13 wire/reward mismatch")
    hidden = json.loads((raw / "hidden-bounty.json").read_bytes())
    if any(
        r["hash"] != hidden["hash"] or r["labels"] != len(hidden["frame_hashes"])
        for r in rows(raw / "hidden/results.jsonl")
    ):
        raise ValueError("Hidden match differs")

    fields = json.loads(gzip.decompress((raw / "r13-fields.json.gz").read_bytes()))
    for field, receipt in zip(fields, rows(raw / "field-replay.jsonl"), strict=True):
        for key in ("ticks", "terminalSha256"):
            if field[key] != receipt[key]:
                raise ValueError(f"Field {field['fieldId']}: {key}")
    for portable, native in zip(
        rows(raw / "resident.jsonl"), rows(raw / "resident-native.jsonl"), strict=True
    ):
        for key in ("batch", "terminal_sha256", "disk_sha256", "ticks"):
            if portable[key] != native[key]:
                raise ValueError(f"CPU build changed {key}")
    course_records = {}
    for replay in (raw / "courses").glob("*/replays-*.jsonl"):
        for row in rows(replay):
            key = (replay.parent.name, row["seed"])
            if key in course_records:
                raise ValueError("Duplicate curriculum seed")
            course_records[key] = row
    course_receipts = rows(raw / "course-replays.jsonl")
    if len(course_receipts) != len(course_records):
        raise ValueError("Missing curriculum replay")
    for receipt in course_receipts:
        rec = course_records.pop((receipt["course"], receipt["seed"]))
        initial = rows(raw / "course-oracle" / receipt["initial"])
        uses = json.loads((raw / "course-oracle" / receipt["wave_uses"]).read_bytes())
        frozen, native = (receipt["arms"][k] for k in ("frozen", "native-waves"))
        if not (
            len(initial) == 1
            and initial[0]["seed"] == rec["seed"]
            and len(initial[0]["rng"]) == 6
            and uses["setup"] == 1
            and frozen["decisions"] == native["decisions"] == len(rec["actions"])
            and receipt["terminal_seats"] == rec["seats"]
            and frozen["wire_reward_sha256"] == native["wire_reward_sha256"]
        ):
            raise ValueError(f"Invalid replay for {rec['seed']}")
    pairs = 0
    for panel, ref in (("confirm-r13", "ppo-active-strict"), ("confirm-early", "ppo-early")):
        expected = next(
            r["updates"]
            for r in rows(root.parent / "v5" / "raw" / ref / "results.jsonl")
            if r["arm"] == "candidate"
        )
        weights = json.loads((raw / panel / "weights.json").read_bytes())
        if any(w["changed_tensors"] != 0 for w in weights):
            raise ValueError("Different policy within confirmation pair")
        runs = rows(raw / panel / "results.jsonl")
        if len(weights) != 3 or sorted((r["pair"], r["arm"]) for r in runs) != [
            (i, k) for i in range(3) for k in ("packed", "v5")
        ]:
            raise ValueError(f"Missing paired confirmation: {panel}")
        for row in runs:
            for metric, archived in zip(row["updates"], expected, strict=True):
                for k in (
                    "matches",
                    "tape_sha256",
                    "nonforced_decisions",
                    "learner_decisions",
                    "optimizer_samples",
                ):
                    if metric[k] != archived[k]:
                        raise ValueError(f"{panel}: changed {k}")
        pairs += len(weights)
    if a.write_index:
        index.write_text(manifest, encoding="utf8", newline="\n")
    print(
        json.dumps(
            dict(
                files=len(files),
                hidden_frames=len(hidden["frame_hashes"]),
                restored_fields=len(fields),
                ticks=sum(f["ticks"] for f in fields),
                confirmed_ppo_pairs=pairs,
                course_games=len(course_receipts),
            )
        )
    )


if __name__ == "__main__":
    main()
