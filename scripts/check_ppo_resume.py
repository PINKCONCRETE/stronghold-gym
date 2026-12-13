"""Compare an uninterrupted and a resumed FP32 PPO run on the same audited rollout tape."""

import argparse
import json
from pathlib import Path

import torch


def check_state(left, right):
    if isinstance(left, torch.Tensor):
        torch.testing.assert_close(left, right)
        return (left - right).abs().max().item()
    if isinstance(left, dict):
        if left.keys() != right.keys():
            raise ValueError("Different state keys")
        return max((check_state(v, right[k]) for k, v in left.items()), default=0)
    if isinstance(left, (tuple, list)):
        return max((check_state(a, b) for a, b in zip(left, right, strict=True)), default=0)
    if left != right:
        raise ValueError("Different scalar in checkpoint state")
    return 0


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("uninterrupted", type=Path)
    p.add_argument("resumed", type=Path)
    args = p.parse_args()
    paths = [args.uninterrupted, args.resumed]
    reference, actual = [
        torch.load(d / "latest.pt", map_location="cpu", weights_only=True) for d in paths
    ]
    for key in ("spec", "counters", "history", "curriculum"):
        if reference[key] != actual[key]:
            raise ValueError(f"Different checkpoint {key}")
    report = dict(
        counters=actual["counters"],
        max_abs_weight_delta=check_state(reference["model_state_dict"], actual["model_state_dict"]),
        max_abs_optimizer_delta=check_state(reference["optimizer"], actual["optimizer"]),
        updates=[],
    )
    metrics = [
        [json.loads(s) for s in (d / "metrics.jsonl").read_bytes().splitlines()] for d in paths
    ]
    for a, b in zip(*metrics, strict=True):
        for key in ("update", "tape_sha256", "optimizer_samples", "matches"):
            if a[key] != b[key]:
                raise ValueError(f"Different {key} in update {a['update']}")
        torch.testing.assert_close(torch.tensor(a["approx_kl"]), torch.tensor(b["approx_kl"]))
        report["updates"].append(
            dict(
                update=a["update"],
                tape_sha256=a["tape_sha256"],
                optimizer_samples=a["optimizer_samples"],
                kl=a["approx_kl"],
                resumed_kl=b["approx_kl"],
            )
        )
    if len(report["updates"]) != actual["counters"][2]:
        raise ValueError("Incomplete update log")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
