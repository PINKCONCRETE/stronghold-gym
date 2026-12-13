"""Bounded, synchronous R2 test with two GPU actors and one PPO learner on Linux."""

import argparse
import json
import multiprocessing as mp
import os
import time
from contextlib import closing
from multiprocessing.connection import wait
from pathlib import Path

import numpy as np
import torch

from ash_core.tactical_schema import unpack_tactical_binary_batch
from ash_rl.competitive_ppo import atomic_save, update_policy
from ash_rl.competitive_rollout import CompetitiveWorkers, pinned_competitive_mode, play_batch
from ash_rl.tactical_model import StrongholdTacticalPolicy


class RemoteSampler:
    def __init__(self, conn, version):
        self.conn = conn
        self.version = version

    def sample(self, raw, device):
        self.conn.send(("infer", self.version, raw))
        if not self.conn.poll(300):
            raise TimeoutError("Inference server did not respond")
        return tuple(torch.from_numpy(a) for a in self.conn.recv())


@torch.inference_mode()
def serve(model, conns, version, device):
    live = list(conns)
    shards = {}
    model.eval()
    torch.manual_seed(2042 + version)
    while live:
        pending = {}
        ready = wait(live, timeout=300)
        if not ready:
            raise TimeoutError("No live inference request")
        for conn in ready:
            kind, seen, data = conn.recv()
            if seen != version:
                raise ValueError("Inference policy version mismatch")
            if kind == "done":
                shards[conn] = data
                live.remove(conn)
            elif kind == "infer":
                pending[conn] = data
            else:
                raise ValueError("Unknown actor request")
        if not pending:
            continue
        batch = unpack_tactical_binary_batch(np.concatenate(list(pending.values())), device)
        act, lp, _, vs, vd, _, _ = model(batch)
        result = [x.float().cpu().numpy() for x in (lp, vs, vd)]
        action = act.cpu().numpy()
        start = 0
        for conn, data in pending.items():
            stop = start + len(data)
            conn.send((action[start:stop], *(x[start:stop] for x in result)))
            start = stop
    return [g for conn in conns for g in shards[conn]]


def actor(conn, device_id, cpus, shared, games, central):
    os.sched_setaffinity(0, cpus)
    if not central:
        torch.cuda.set_device(device_id)
    torch.set_num_threads(1)
    mode, _, _ = pinned_competitive_mode()
    device = torch.device("cpu") if central else torch.device("cuda", device_id)
    model = StrongholdTacticalPolicy("small_4m").to(device).eval()
    with conn, closing(CompetitiveWorkers(games)) as workers:
        while (request := conn.recv()) is not None:
            version, seeds = request
            if not central:
                model.load_state_dict(shared)
            torch.manual_seed(2042 + seeds[0])
            matches = play_batch(
                model,
                mode,
                seeds,
                (0, 1, 2, 3),
                [None] * len(seeds),
                deterministic=False,
                collect=True,
                workers=workers,
                ready_first=True,
                sampler=RemoteSampler(conn, version) if central else None,
            )
            conn.send(("done", version, matches))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--actor-devices", type=int, nargs=2, required=True)
    p.add_argument("--games", type=int, default=16)
    p.add_argument(
        "--central-inference",
        action="store_true",
        help="Send actor frames to the learner GPU for batched inference",
    )
    p.add_argument("--updates", type=int, default=4)
    args = p.parse_args()
    if args.games < 2 or args.games % 2 or args.updates < 3:
        p.error("Use two equal-sized actor shards and at least three updates")
    args.out.mkdir(parents=True, exist_ok=False)
    cpus = sorted(os.sched_getaffinity(0))
    if len(cpus) < 2:
        p.error("Need at least two logical CPUs")
    _, rules, encoding = pinned_competitive_mode()
    torch.manual_seed(2042)
    shared = StrongholdTacticalPolicy("small_4m").share_memory()
    device = torch.device("cuda:0")
    model = StrongholdTacticalPolicy("small_4m").to(device)
    model.load_state_dict(shared.state_dict())
    optimizer = torch.optim.AdamW(model.parameters(), lr=7.5e-5, eps=1e-5, fused=True)
    cfg = argparse.Namespace(
        reward="R2",
        shaping_decisions=1000000,
        gae_lambda=0.99,
        survival_weight=2.0,
        share_weight=1.0,
        epochs=2,
        minibatch=256,
        entropy=0.008,
        target_kl=0.03,
        loss_metrics=True,
        cache_rollout=False,
        preallocate_gather=False,
        device_shuffle=False,
    )
    ctx = mp.get_context("spawn")
    conns, processes = [], []
    steps = 0
    try:
        for rank, dev in enumerate(args.actor_devices):
            master, child = ctx.Pipe()
            proc = ctx.Process(
                target=actor,
                args=(
                    child,
                    dev,
                    cpus[rank * len(cpus) // 2 : (rank + 1) * len(cpus) // 2],
                    shared.state_dict(),
                    args.games // 2,
                    args.central_inference,
                ),
            )
            proc.start()
            child.close()
            conns.append(master)
            processes.append(proc)
        with (args.out / "actor-metrics.jsonl").open("w") as f:
            for version in range(args.updates):
                start = time.perf_counter()
                if not args.central_inference:
                    shared.load_state_dict(model.state_dict())
                first = 2042 + args.games * version
                for rank, conn in enumerate(conns):
                    seed = first + rank * args.games // 2
                    conn.send((version, list(range(seed, seed + args.games // 2))))
                sent = time.perf_counter()
                games = []
                if args.central_inference:
                    games = serve(model, conns, version, device)
                else:
                    for conn in conns:
                        if not conn.poll(300):
                            raise TimeoutError("Actor batch did not return")
                        kind, seen, shard = conn.recv()
                        if kind != "done" or seen != version:
                            raise ValueError("Actor version mismatch")
                        games.extend(shard)
                if [g.seed for g in games] != list(range(first, first + args.games)):
                    raise ValueError("Incorrect seed coverage")
                collected = time.perf_counter()
                metrics = update_policy(
                    model,
                    optimizer,
                    games,
                    cfg,
                    np.random.default_rng([2042, version]),
                    device,
                    False,
                    steps,
                )
                steps += metrics["learner_decisions"]
                learned = time.perf_counter()
                atomic_save(
                    dict(
                        version=version + 1,
                        parameters=model.state_dict(),
                        optimizer=optimizer.state_dict(),
                        rules=rules,
                        encoding=encoding,
                        decisions=steps,
                    ),
                    args.out / "latest.pt",
                )
                record = dict(
                    **metrics,
                    version=version,
                    warmup=version == 0,
                    devices=args.actor_devices,
                    central_inference=args.central_inference,
                    games=len(games),
                    transfer_and_rollout_s=collected - sent,
                    broadcast_s=sent - start,
                    ppo_s=learned - collected,
                    elapsed_s=time.perf_counter() - start,
                    trajectory_bytes=sum(
                        frame.nbytes
                        for g in games
                        for tr in g.trajectories.values()
                        for frame in tr.frames
                    ),
                )
                f.write(json.dumps(record) + "\n")
                f.flush()
        for conn in conns:
            conn.send(None)
        for proc in processes:
            proc.join(30)
            if proc.exitcode != 0:
                raise RuntimeError("Actor did not exit cleanly")
    finally:
        for conn in conns:
            conn.close()
        for proc in processes:
            if proc.is_alive():
                proc.terminate()
                proc.join()


if __name__ == "__main__":
    main()
