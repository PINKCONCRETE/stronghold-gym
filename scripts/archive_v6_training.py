"""Archive PPO receipts and audit paired policy states without duplicating model weights."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--reference", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    ref = next(
        json.loads(line)["updates"]
        for line in args.reference.read_text().splitlines()
        if json.loads(line)["arm"] == "candidate"
    )
    for f in args.source.iterdir():
        if f.is_file() and f.suffix in (".log", ".jsonl", ".csv"):
            shutil.copyfile(f, args.out / f.name)
    rows = []
    for base in sorted(args.source.glob("*-v5")):
        if not base.is_dir():
            continue
        paired = base.with_name(base.name.removesuffix("-v5") + "-packed")
        policies = []
        for folder in (base, paired):
            metrics = folder / "metrics.jsonl"
            data = [json.loads(line) for line in metrics.read_text().splitlines()]
            for r, v in zip(data, ref, strict=True):
                for key in (
                    "tape_sha256",
                    "matches",
                    "learner_decisions",
                    "nonforced_decisions",
                    "optimizer_samples",
                ):
                    if r[key] != v[key]:
                        raise ValueError(f"{folder}: {key} differs from frozen panel")
            shutil.copyfile(metrics, args.out / f"{folder.name}-metrics.jsonl")
            model = torch.load(folder / "latest.pt", map_location="cpu", weights_only=True)
            policies.append(model["model_state_dict"])
        a, b = policies
        if a.keys() != b.keys():
            raise ValueError("Policy names differ")
        diff = [(a[k] - b[k]).abs().max().item() for k in a if not torch.equal(a[k], b[k])]
        digests = []
        for policy in policies:
            digest = hashlib.sha256()
            for k in sorted(policy):
                digest.update(k.encode() + b"\0")
                digest.update(policy[k].contiguous().numpy().tobytes())
            digests.append(digest.hexdigest())
        rows.append(
            dict(
                pair=base.name.split("-")[0],
                baseline_policy_sha256=digests[0],
                packed_policy_sha256=digests[1],
                changed_tensors=len(diff),
                max_abs=max(diff, default=0),
                archived_workload_verified=True,
            )
        )
    (args.out / "weights.json").write_text(json.dumps(rows, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
