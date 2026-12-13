"""Time tactical input transfer, masked inference and action readback on public R1 frames."""

import argparse
import json
import time
from contextlib import closing

import numpy as np
import torch

from ash_core.tactical_schema import unpack_tactical_binary_batch
from ash_rl.competitive_ppo import PRESETS
from ash_rl.competitive_rollout import pinned_competitive_mode
from ash_rl.stronghold_bench import _legal
from ash_rl.tactical_model import StrongholdTacticalPolicy
from ash_sim.tactical_env import StrongholdTacticalEnv


@torch.inference_mode()
def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", choices=PRESETS, default="small_4m")
    p.add_argument("--batches", type=int, nargs="+", default=[1, 8, 32, 64])
    p.add_argument("--repeats", type=int, default=12)
    p.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    p.add_argument("--bf16", action="store_true")
    args = p.parse_args()
    if min([args.repeats, *args.batches]) < 1:
        p.error("Positive batch sizes and repeat count required")
    device = torch.device(args.device)
    if args.bf16 and device.type == "cuda" and not torch.cuda.is_bf16_supported():
        p.error("Selected GPU does not support BF16")
    torch.manual_seed(1209)
    model = StrongholdTacticalPolicy(preset=args.model).eval().to(device)
    mode, rules, encoding = pinned_competitive_mode()
    with closing(StrongholdTacticalEnv(mode, controlled_seats=(0,), exact_engine=True)) as env:
        frames = np.stack([env.reset(seed)[0] for seed in range(10400, 10400 + max(args.batches))])

    def stamp() -> float:
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        return time.perf_counter()

    for batch in args.batches:
        samples = []
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        for i in range(2 + args.repeats):
            start = stamp()
            obs = unpack_tactical_binary_batch(frames[:batch], device)
            ready = stamp()
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=args.bf16):
                actions = model(obs, deterministic=True)[0]
            predicted = stamp()
            output = actions.cpu().tolist()
            finished = stamp()
            if i == 0 and not all(
                _legal(frame, tuple(a)) for frame, a in zip(frames[:batch], output, strict=True)
            ):
                raise ValueError("Policy selected an illegal action")
            if i >= 2:
                samples.append(
                    [ready - start, predicted - ready, finished - predicted, finished - start]
                )
        p50, p95 = np.quantile(samples, [0.5, 0.95], axis=0)
        names = ("unpack_transfer", "masked_forward", "action_readback", "decision_batch")
        print(
            json.dumps(
                dict(
                    rules=rules,
                    encoding=encoding,
                    torch=torch.__version__,
                    model=args.model,
                    parameters=model.param_count(),
                    device=(torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"),
                    bf16=args.bf16,
                    batch=batch,
                    repeats=args.repeats,
                    phase="R1",
                    warmups=2,
                    p50_ms=dict(zip(names, 1000 * p50, strict=True)),
                    p95_ms=dict(zip(names, 1000 * p95, strict=True)),
                    decisions_per_s=batch / p50[-1],
                    peak_allocated_bytes=torch.cuda.max_memory_allocated(device)
                    if device.type == "cuda"
                    else None,
                )
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
