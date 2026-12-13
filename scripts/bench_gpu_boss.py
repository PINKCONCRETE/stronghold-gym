"""Compare independent batched Boss hit tapes with the Node-verified Rust component."""

import argparse
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import torch


def simulate(hp, tapes, seats):
    hp = hp.clamp_min(1)
    credit = hp.new_zeros((len(hp), 5))  # column 4 receives anonymous damage
    for damage, seat in zip(tapes, seats, strict=True):
        valid = damage.isfinite() & (damage > 0) & (hp > 0)
        dealt = torch.where(valid, torch.where(hp - damage < 1, hp, damage), 0.0)
        hp = hp - dealt
        credit.scatter_add_(1, seat[:, None], dealt[:, None])
    return torch.cat((hp[:, None], credit[:, :4]), dim=1)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--rows", type=int, default=8192)
    p.add_argument("--hits", type=int, default=12)
    p.add_argument("--repeats", type=int, default=7)
    args = p.parse_args()
    if min(args.rows, args.hits, args.repeats) < 1:
        p.error("positive workload required")
    rng = np.random.default_rng(1801)
    hp = rng.integers(1, 350, size=args.rows).astype("<f8")
    damage = rng.integers(-1, 128, size=(args.rows, args.hits)) * 0.25
    damage[::31, 0] = hp[::31] - 0.5
    damage[1::97, 0] = np.nan
    owners = rng.integers(0, 5, size=damage.shape, dtype=np.uint8)
    dtype = np.dtype([("hp", "<f8"), ("tape", [("damage", "<f8"), ("seat", "u1")], (args.hits,))])
    packed = np.empty(args.rows, dtype)
    packed["hp"], packed["tape"]["damage"], packed["tape"]["seat"] = hp, damage, owners
    ref = subprocess.run(
        [str(args.reference.resolve()), str(args.rows), str(args.hits), str(args.repeats)],
        input=packed.tobytes(),
        capture_output=True,
        check=True,
    )
    expected = np.frombuffer(ref.stdout, "<f8").reshape(-1, 5)

    def upload():
        return (
            torch.from_numpy(hp).cuda(),
            torch.from_numpy(damage.T.copy()).cuda(),
            torch.from_numpy(owners.T.astype(np.int64, order="C")).cuda(),
        )

    resident = upload()
    np.testing.assert_array_equal(simulate(*resident).cpu().numpy(), expected)
    kernel, total = [], []
    for _ in range(args.repeats):
        start = time.perf_counter()
        result = simulate(*resident)
        torch.cuda.synchronize()
        kernel.append(time.perf_counter() - start)
        start = time.perf_counter()
        result = simulate(*upload()).cpu().numpy()
        total.append(time.perf_counter() - start)
        np.testing.assert_array_equal(result, expected)
    print(
        json.dumps(
            dict(
                rows=args.rows,
                hits=args.hits,
                seed=1801,
                gpu=torch.cuda.get_device_name(),
                torch=torch.__version__,
                dtype="float64",
                equal_final_values=expected.size,
                cpu_rust_single_s=json.loads(ref.stderr),
                gpu_resident_wall_s=kernel,
                gpu_with_io_wall_s=total,
            )
        )
    )


if __name__ == "__main__":
    main()
