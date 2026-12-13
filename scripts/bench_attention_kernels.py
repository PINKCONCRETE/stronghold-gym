"""Compare installed SDPA kernels with the first block's real masked Q/K/V and gradients."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as fn
from torch.nn.attention import SDPBackend, sdpa_kernel

from ash_core.tactical_schema import TACTICAL_BIN_BYTES, unpack_tactical_binary_batch
from ash_rl.tactical_model import StrongholdTacticalPolicy


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("shard", type=Path)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--repeats", type=int, default=15)
    args = p.parse_args()
    if min(args.repeats, args.batch) < 1:
        p.error("positive budgets required")
    raw = np.memmap(args.shard / "obs_bin.u8", dtype="u1", mode="r").reshape(-1, TACTICAL_BIN_BYTES)
    ids = np.random.default_rng(117).choice(len(raw), size=args.batch, replace=False)
    obs = unpack_tactical_binary_batch(raw[ids], torch.device("cuda"))
    torch.manual_seed(117)
    policy = StrongholdTacticalPolicy("small_4m").cuda().train()
    sdpa = fn.scaled_dot_product_attention
    saved = []

    def record(q, k, v, **kw):
        if not saved:
            saved.extend((q.detach(), k.detach(), v.detach(), kw["attn_mask"]))
        return sdpa(q, k, v, **kw)

    with (
        torch.no_grad(),
        torch.autocast("cuda", dtype=torch.bfloat16),
        patch.object(fn, "scaled_dot_product_attention", record),
    ):
        policy.encode_tokens(obs)
    q, k, v, mask = saved
    grad = torch.randn_like(q)
    methods = dict(
        math=SDPBackend.MATH,
        efficient=SDPBackend.EFFICIENT_ATTENTION,
        flash=SDPBackend.FLASH_ATTENTION,
        cudnn=SDPBackend.CUDNN_ATTENTION,
    )
    results = {}
    ref = None
    samples = {}
    for repeat in range(args.repeats + 1):
        order = list(methods)
        for name in order[repeat % 4 :] + order[: repeat % 4]:
            if name in results and "error" in results[name]:
                continue
            vals = [x.detach().requires_grad_() for x in (q, k, v)]
            try:
                with sdpa_kernel(methods[name]):
                    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
                    start.record()
                    out = sdpa(*vals, attn_mask=mask, dropout_p=0.0)
                    grads = torch.autograd.grad(out, vals, grad)
                    end.record()
                    end.synchronize()
                tensors = [out.detach(), *grads]
                if ref is None:
                    ref = tensors
                if not repeat:
                    results[name] = dict(
                        max_abs=[
                            (x - y).abs().max().item() for x, y in zip(tensors, ref, strict=True)
                        ]
                    )
                    samples[name] = []
                else:
                    samples[name].append(start.elapsed_time(end))
            except RuntimeError as e:
                results[name] = {"error": str(e)}
    for name, values in samples.items():
        if values:
            results[name]["forward_backward_ms"] = values
    print(
        json.dumps(
            dict(
                batch=args.batch,
                shape=list(q.shape),
                dtype=str(q.dtype),
                valid_fraction=mask.float().mean().item(),
                kernel=results,
                torch=torch.__version__,
            )
        )
    )


if __name__ == "__main__":
    main()
