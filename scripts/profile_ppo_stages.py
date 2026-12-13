"""CUDA stream intervals and host preparation times during real fixed-tape PPO updates."""

import argparse
import copy
import hashlib
import json
import time
from collections import defaultdict
from contextlib import ExitStack
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as fn

from ash_rl import competitive_ppo as ppo
from ash_rl import rollout_cache
from ash_rl.competitive_rollout import pinned_competitive_mode, play_batch
from ash_rl.tactical_model import StrongholdTacticalPolicy


class Stages(ExitStack):
    def __init__(self):
        super().__init__()
        self.samples = defaultdict(list)
        self.events = []
        self.transfer_host_ms = 0.0

    def wrap(self, owner, name, label, *, gpu=True, cpu_upload=False, unpack=False):
        original = getattr(owner, name)

        def measured(*args, **kw):
            if cpu_upload:
                dst = kw.get("device", args[1] if len(args) > 1 else None)
                if (
                    args[0].is_cuda
                    or not isinstance(dst, (str, torch.device))
                    or torch.device(dst).type != "cuda"
                ):
                    return original(*args, **kw)
            tic = time.perf_counter_ns()
            transfer = self.transfer_host_ms
            if gpu:
                left = torch.cuda.Event(enable_timing=True)
                right = torch.cuda.Event(enable_timing=True)
                left.record()
            result = original(*args, **kw)
            if gpu:
                right.record()
                self.events.append((label, left, right))
            wall = (time.perf_counter_ns() - tic) / 1e6
            if cpu_upload or label == "pin":
                self.transfer_host_ms += wall
            if unpack:
                wall -= self.transfer_host_ms - transfer
            self.samples[label + "_host_ms"].append(wall)
            return result

        self.enter_context(patch.object(owner, name, measured))

    def instrument(self):
        self.wrap(torch.Tensor, "to", "h2d", cpu_upload=True)
        self.wrap(torch.Tensor, "pin_memory", "pin", gpu=False)
        for module in (ppo, rollout_cache):
            self.wrap(module, "unpack_tactical_binary_batch", "unpack", gpu=False, unpack=True)
        self.wrap(rollout_cache.RolloutCache, "gather", "gather")
        self.wrap(StrongholdTacticalPolicy, "forward", "forward")
        self.wrap(fn, "scaled_dot_product_attention", "attention")
        self.wrap(torch.Tensor, "backward", "backward")
        self.wrap(torch.nn.utils, "clip_grad_norm_", "clip")
        self.wrap(torch.optim.AdamW, "step", "optimizer")

    def results(self):
        torch.cuda.synchronize()
        for label, a, b in self.events:
            self.samples[label + "_stream_ms"].append(a.elapsed_time(b))
        return {
            key: dict(
                n=len(v),
                sum_ms=sum(v),
                p50_ms=np.median(v),
                p95_ms=np.percentile(v, 95),
                p99_ms=np.percentile(v, 99),
            )
            for key, v in self.samples.items()
        }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sizes", type=int, nargs="+", default=[16, 32, 64])
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--seed", type=int, default=2042)
    p.add_argument("--bf16", action="store_true")
    args = p.parse_args()
    if min(*args.sizes, args.repeats) < 1:
        p.error("positive budgets required")
    mode, rules, encoding = pinned_competitive_mode()
    device = torch.device("cuda")
    torch.manual_seed(args.seed)
    initial = StrongholdTacticalPolicy("small_4m").to(device)
    games = play_batch(
        initial.eval(),
        mode,
        [args.seed, args.seed + 1],
        (0, 1, 2, 3),
        [None, None],
        deterministic=False,
        collect=True,
        bf16=args.bf16,
    )
    tape = hashlib.sha256()
    for game in games:
        for seat, tr in sorted(game.trajectories.items()):
            tape.update(np.asarray([game.seed, seat, len(tr.frames)], dtype="<i8").tobytes())
            for field in (tr.frames, tr.actions, tr.logp, tr.survival_values, tr.share_values):
                tape.update(np.asarray(field).tobytes())
    cfg = argparse.Namespace(
        reward="R2",
        shaping_decisions=1_000_000,
        gae_lambda=0.99,
        survival_weight=2.0,
        share_weight=1.0,
        loss_metrics=False,
        entropy=0.008,
        target_kl=0.03,
        epochs=2,
        device_shuffle=False,
        preallocate_gather=False,
    )
    trials = []
    for size in args.sizes:
        cfg.minibatch = size
        for rep in range(args.repeats + 1):
            names = ["stream", "resident", "compact"]
            for arm in names[rep % 3 :] + names[: rep % 3]:
                model = copy.deepcopy(initial)
                optimizer = torch.optim.AdamW(model.parameters(), lr=7.5e-5, eps=1e-5, fused=True)
                cfg.cache_rollout = arm == "resident"
                cfg.compact_tokens = arm == "compact"
                with Stages() as stages:
                    if rep:
                        stages.instrument()
                    metrics = ppo.update_policy(
                        model,
                        optimizer,
                        games,
                        cfg,
                        np.random.default_rng(args.seed),
                        device,
                        args.bf16,
                        0,
                    )
                    result = stages.results()
                if rep:
                    trials.append(
                        dict(batch=size, repeat=rep, arm=arm, metrics=metrics, stages=result)
                    )
                del optimizer, model
    print(
        json.dumps(
            dict(
                rules=rules,
                encoding=encoding,
                tape_sha256=tape.hexdigest(),
                gpu=torch.cuda.get_device_name(),
                torch=torch.__version__,
                bf16=args.bf16,
                trials=trials,
            ),
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
