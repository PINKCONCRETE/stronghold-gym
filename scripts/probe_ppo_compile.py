"""Run Inductor on the real policy forward/backward with a fixed, legal held-out minibatch."""

import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import torch

from ash_core.tactical_schema import TACTICAL_BIN_BYTES, unpack_tactical_binary_batch
from ash_rl.ppo_graph import backward
from ash_rl.tactical_model import StrongholdTacticalPolicy


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("shard", type=Path)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--repeats", type=int, default=5)
    args = p.parse_args()
    if min(args.repeats, args.batch) < 1:
        p.error("positive budgets required")
    raw = np.memmap(args.shard / "obs_bin.u8", dtype="u1", mode="r").reshape(-1, TACTICAL_BIN_BYTES)
    ids = np.random.default_rng(117).choice(len(raw), args.batch, replace=False)
    obs = unpack_tactical_binary_batch(raw[ids], torch.device("cuda"))
    actions = torch.from_numpy(
        np.fromfile(args.shard / "actions.i64", dtype="<i8").reshape(-1, 3)[ids]
    ).cuda()
    target = torch.from_numpy(
        np.stack(
            [
                np.fromfile(args.shard / f, dtype="<f4")[ids]
                for f in ("ret_coop.f32", "ret_comp.f32")
            ],
            1,
        )
    ).cuda()
    torch.manual_seed(117)
    eager = StrongholdTacticalPolicy("small_4m").cuda()
    compiled = copy.deepcopy(eager)
    with torch.no_grad():
        _, old, _, vs, vd, _, _ = eager(obs, actions=actions)
        advantage = (target[:, 0] - vs) + (target[:, 1] - vd)
    result = dict(
        torch=torch.__version__,
        gpu=torch.cuda.get_device_name(),
        batch=args.batch,
        backend="inductor",
        seconds={"eager": [], "compiled": []},
    )
    try:
        compiled.compile(backend="inductor", dynamic=False)
        for rep in range(args.repeats + 1):
            for name, model in (
                [("eager", eager), ("compiled", compiled)]
                if rep % 2 == 0
                else [("compiled", compiled), ("eager", eager)]
            ):
                model.zero_grad(set_to_none=True)
                torch.cuda.synchronize()
                start = time.perf_counter()
                backward(model, obs, actions, old, advantage, target, False, 0.008)
                torch.cuda.synchronize()
                elapsed = time.perf_counter() - start
                if rep:
                    result["seconds"][name].append(elapsed)
                else:
                    result[f"{name}_cold_seconds"] = elapsed
            diffs = []
            for a, b in zip(eager.parameters(), compiled.parameters(), strict=True):
                if a.grad is not None or b.grad is not None:
                    torch.testing.assert_close(a.grad, b.grad, rtol=2e-4, atol=2e-5)
                    diffs.append((a.grad - b.grad).abs().max().item())
            result["max_abs_grad_delta"] = max(diffs)
        result["status"] = "verified"
    except (RuntimeError, ImportError) as e:
        result.update(
            status="unavailable", exception=type(e).__name__, message=str(e).splitlines()[0]
        )
    print(json.dumps(result))


if __name__ == "__main__":
    main()
