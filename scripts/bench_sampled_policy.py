"""Benchmark sampled conditional actions on real, fixed public frames (CUDA)."""

import argparse
import json
import time
from contextlib import closing

import numpy as np
import torch

from ash_core.tactical_schema import unpack_tactical_binary_batch
from ash_rl.competitive_rollout import pinned_competitive_mode
from ash_rl.stronghold_bench import _legal
from ash_rl.tactical_model import StrongholdTacticalPolicy
from ash_sim.tactical_env import StrongholdTacticalEnv


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True)
    p.add_argument("--backend", choices=["eager", "graph", "compile"], default="eager")
    p.add_argument(
        "--batches", type=int, nargs="+", default=[1, 8, 16, 32, 64, 128, 256, 512, 1024]
    )
    p.add_argument(
        "--precisions",
        nargs="+",
        default=["fp32", "tf32", "bf16", "fp16"],
        choices=["fp32", "tf32", "bf16", "fp16"],
    )
    p.add_argument("--repeats", type=int, default=6)
    args = p.parse_args()
    torch.manual_seed(1209)
    device = torch.device("cuda")
    mode, rules, encoding = pinned_competitive_mode()
    with closing(StrongholdTacticalEnv(mode, controlled_seats=(0,), exact_engine=True)) as env:
        frames = [env.reset(n)[0] for n in range(10400, 10432)]
    model = StrongholdTacticalPolicy(args.model).to(device).eval()
    actor = torch.compile(model, dynamic=False) if args.backend == "compile" else model
    for batch in args.batches:
        raw = np.stack([frames[i % len(frames)] for i in range(batch)])
        static = unpack_tactical_binary_batch(raw, device)
        torch.backends.cuda.matmul.allow_tf32 = False
        ref_action, ref_lp, *_ = model(static, deterministic=True)
        for precision in args.precisions:
            torch.backends.cuda.matmul.allow_tf32 = precision == "tf32"
            cast = precision in {"bf16", "fp16"}
            dtype = torch.bfloat16 if precision == "bf16" else torch.float16
            with torch.autocast("cuda", dtype=dtype, enabled=cast):
                lp = model(static, actions=ref_action)[1]
                diff = float((lp - ref_lp).abs().max())
                if not np.isfinite(diff):
                    raise ValueError("Nonfinite conditional log probability")
                graph = None
                if args.backend == "graph":
                    for _ in range(3):
                        actor(static)
                    torch.cuda.synchronize()
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph):
                        fixed = actor(static)
                torch.cuda.reset_peak_memory_stats()
                for i in range(2 + args.repeats):
                    torch.cuda.synchronize()
                    a = time.perf_counter()
                    obs = unpack_tactical_binary_batch(raw, device)
                    if graph:
                        for k, v in obs.items():
                            static[k].copy_(v)
                    begin, end = (
                        torch.cuda.Event(enable_timing=True),
                        torch.cuda.Event(enable_timing=True),
                    )
                    begin.record()
                    if graph:
                        graph.replay()
                        out = fixed
                    else:
                        out = actor(obs)
                    end.record()
                    actions = out[0].cpu().numpy()
                    values = torch.stack((out[1], out[3], out[4]), dim=-1).float().cpu().numpy()
                    duration = time.perf_counter() - a
                    assert np.isfinite(values).all() and all(
                        _legal(frame, tuple(action))
                        for frame, action in zip(raw, actions, strict=True)
                    )
                    print(
                        json.dumps(
                            dict(
                                model=args.model,
                                parameters=model.param_count(),
                                batch=batch,
                                precision=precision,
                                backend=args.backend,
                                repeat=i,
                                warmup=i < 2,
                                full_s=duration,
                                device_forward_ms=begin.elapsed_time(end),
                                peak_bytes=torch.cuda.max_memory_allocated(),
                                max_logp_delta=diff,
                                rules=rules,
                                encoding=encoding,
                            )
                        ),
                        flush=True,
                    )
                del graph


if __name__ == "__main__":
    main()
