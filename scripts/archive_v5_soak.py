"""Export portable evidence from a completed training soak, excluding model checkpoints."""

import argparse
import gzip
import hashlib
import json
import shutil
import tempfile
from itertools import pairwise
from pathlib import Path


def records(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def bounds(values):
    return dict(first=values[0], last=values[-1], minimum=min(values), maximum=max(values))


def verify_checkpoint(path, receipt, destination):
    import torch

    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    expected = [receipt[k] for k in ("steps", "games", "updates", "optimizer_samples")]
    assert list(checkpoint["counters"]) == expected and checkpoint["global_step"] == expected[0]
    tensors = list(checkpoint["model_state_dict"].values())
    tensors.extend(
        value
        for state in checkpoint["optimizer"]["state"].values()
        for value in state.values()
        if torch.is_tensor(value)
    )
    assert tensors and all(torch.isfinite(tensor).all().item() for tensor in tensors)
    with path.open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
    destination.write_text(
        json.dumps(dict(sha256=digest, counters=expected, finite_tensors=len(tensors))) + "\n",
        encoding="utf8",
    )


def write_archive(source, receipt_path, dest):
    receipt = json.loads(receipt_path.read_bytes())
    samples = records(source / "resources.jsonl")
    metrics = records(source / "run/metrics.jsonl")
    assert receipt["updates"] == len(metrics) and receipt["children_reaped"]
    assert receipt["seconds"] == samples[-1]["elapsed_s"] and receipt["seconds"] >= 1800
    resets = [
        i for i in range(1, len(samples)) if samples[i]["elapsed_s"] < samples[i - 1]["elapsed_s"]
    ]
    continuous = samples[resets[-1] if resets else 0 :]
    assert max(b["elapsed_s"] - a["elapsed_s"] for a, b in pairwise(continuous)) <= 15
    last_time = (source / "resources.jsonl").stat().st_mtime
    first_time = last_time - continuous[-1]["elapsed_s"]
    in_window = [
        r
        for r in metrics
        if first_time <= r["cycle_started_unix"]
        and r["cycle_started_unix"] + r["elapsed_s"] <= last_time
    ]
    assert len(in_window) >= 1
    dest.mkdir(parents=True, exist_ok=False)
    verify_checkpoint(source / "run/latest.pt", receipt, dest / "checkpoint.json")
    for src, name in (
        (source / "resources.jsonl", "resources.jsonl"),
        (source / "run/metrics.jsonl", "metrics.jsonl"),
        (receipt_path, "receipt.json"),
    ):
        shutil.copyfile(src, dest / name)
    with (
        (dest / "tapes.jsonl.gz").open("xb") as output,
        gzip.GzipFile(filename="", mode="wb", fileobj=output, mtime=0) as compressed,
        (dest / "tapes-index.jsonl").open("x", encoding="utf8") as index,
    ):
        for row in metrics:
            path = source / f"run/replays-{row['update']}.jsonl"
            data = path.read_bytes()
            games = [json.loads(line) for line in data.splitlines()]
            assert [g["seed"] for g in games] == [g["seed"] for g in row["matches"]]
            assert all(g["behavior_update"] == row["update"] - 1 for g in games)
            assert all(len(g["actions"]) == g["decisions"] for g in games)
            for tape, match in zip(games, row["matches"], strict=True):
                assert all(tape[k] == v for k, v in match.items())
            canonical = data.replace(b"\r\n", b"\n")
            print(
                json.dumps(
                    dict(
                        update=row["update"],
                        games=len(games),
                        replay_file_sha256_lf=hashlib.sha256(canonical).hexdigest(),
                        rollout_frame_action_hash=row["tape_sha256"],
                    )
                ),
                file=index,
            )
            compressed.write(canonical)
    workers = {}
    for sample in continuous:
        for worker in sample["processes"]:
            if worker["node"]:
                workers.setdefault(worker["pid"], []).append(worker)
    processes = {
        pid: dict(
            samples=len(rows),
            rss_mib=bounds([s["rss"] / 2**20 for s in rows]),
            handles=bounds([s["handles"] for s in rows]),
            threads=bounds([s["threads"] for s in rows]),
        )
        for pid, rows in workers.items()
    }
    devices = [r["device_used_mib"] for r in continuous if r["device_used_mib"] is not None]
    summary = dict(
        samples_total=len(samples),
        continuity_resets=resets,
        samples_window=len(continuous),
        seconds=receipt["seconds"],
        complete_updates_window=len(in_window),
        window_first_update=in_window[0]["update"],
        window_last_update=in_window[-1]["update"],
        complete_games_window=sum(len(r["matches"]) for r in in_window),
        effective_window=sum(r["nonforced_decisions"] for r in in_window),
        samples_optimized_window=sum(r["optimizer_samples"] for r in in_window),
        node_count=bounds([sum(p["node"] for p in r["processes"]) for r in continuous]),
        device_used_mib=bounds(devices) if devices else None,
        workers=processes,
    )
    (dest / "window.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf8")
    print(json.dumps(summary))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("receipt", type=Path)
    parser.add_argument("dest", type=Path)
    opts = parser.parse_args()
    if opts.dest.exists():
        parser.error("Choose a new archive directory")
    opts.dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=opts.dest.parent) as temp:
        pending = Path(temp) / "verified"
        write_archive(opts.source, opts.receipt, pending)
        pending.rename(opts.dest)


if __name__ == "__main__":
    main()
