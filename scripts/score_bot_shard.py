"""Evaluate a BC checkpoint on distinct complete teacher matches, with action-head denominators."""

import argparse
import json
from pathlib import Path, PurePosixPath, PureWindowsPath

import numpy as np
import torch

from ash_core.shard_metadata import COMMAND_ENCODING
from ash_core.tactical_schema import TACTICAL_BIN_BYTES, unpack_tactical_binary_batch
from ash_rl.competitive_rollout import pinned_competitive_mode
from ash_rl.run_manifest import BC_FILES, file_hash
from ash_rl.tactical_bc import _compute_tactical_bc_loss
from ash_rl.tactical_model import load_tactical_policy


def matches(path):
    return {
        json.loads(line)["match_id"] for line in (path / "rows.jsonl").read_bytes().splitlines()
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("test", type=Path)
    p.add_argument("--device", default="cuda")
    p.add_argument("--batch", type=int, default=32)
    p.add_argument(
        "--training-shard",
        action="append",
        type=Path,
        help="Supply relocated training shards in checkpoint order; each file hash must match",
    )
    args = p.parse_args()
    if args.batch < 1:
        p.error("batch must be positive")
    spec = json.loads((args.test / "meta.json").read_bytes())
    _, rules, encoding = pinned_competitive_mode(spec.get("schema_version") == COMMAND_ENCODING)
    if (spec["competitive_rules"], spec["encoding"], spec["visibility"], spec["objective"]) != (
        rules,
        encoding,
        "visible",
        "personal_v1_R2",
    ):
        raise ValueError("Incompatible test shard")
    # Legacy BC config stores a tuple of OS-specific paths. Only their inert path data is needed.
    with torch.serialization.safe_globals(
        [
            (PureWindowsPath, "pathlib.WindowsPath"),
            (PurePosixPath, "pathlib.PosixPath"),
        ]
    ):
        manifest = torch.load(args.checkpoint, map_location="cpu", weights_only=True)[
            "run_manifest"
        ]
    test = matches(args.test)
    training = args.training_shard or list(map(Path, manifest["shard_paths"]))
    for directory, expected in zip(training, manifest["data"]["shards"], strict=True):
        files = BC_FILES if args.training_shard else ("rows.jsonl",)
        if any(file_hash(directory / f) != expected[f] for f in files):
            raise ValueError(f"Registered training data differs: {directory}")
        if test & matches(directory):
            raise ValueError("Test contains training or validation matches")
    device = torch.device(args.device)
    policy = load_tactical_policy(args.checkpoint, device, expected_encoding=encoding).eval()
    raw = np.memmap(args.test / "obs_bin.u8", dtype="u1", mode="r").reshape(-1, TACTICAL_BIN_BYTES)
    action = np.fromfile(args.test / "actions.i64", dtype="<i8").reshape(-1, 3)
    rc = np.fromfile(args.test / "ret_coop.f32", dtype="<f4")
    rd = np.fromfile(args.test / "ret_comp.f32", dtype="<f4")
    sums = {}
    with torch.inference_mode():
        for start in range(0, len(raw), args.batch):
            sl = slice(start, start + args.batch)
            obs = unpack_tactical_binary_batch(raw[sl], device)
            _, stats = _compute_tactical_bc_loss(
                policy,
                obs,
                *[torch.as_tensor(x[sl], device=device) for x in (action, rc, rd)],
                label_smoothing=0.0,
                vf_coef=0.5,
            )
            for k, v in stats.items():
                sums[k] = sums.get(k, 0.0) + float(v) * (
                    len(action[sl]) if k in ("loss", "vf_mse") else 1
                )
    print(
        json.dumps(
            dict(
                checkpoint=file_hash(args.checkpoint),
                test_matches=sorted(test),
                rows=len(raw),
                primary_accuracy=sums["prim_hits"] / len(raw),
                tile_accuracy=sums["tile_hits"] / sums["place_cnt"] if sums["place_cnt"] else None,
                equip_accuracy=sums["equip_hits"] / sums["equip_cnt"]
                if sums["equip_cnt"]
                else None,
                counts=sums,
            ),
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
