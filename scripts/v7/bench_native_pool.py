"""Interleave serial and shared field execution on a verified, fixed R1 trajectory."""

import argparse
import hashlib
import json
import statistics
from contextlib import ExitStack, closing
from importlib import import_module
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray

from ash_rl.competitive_rollout import PackedGraphInference, pinned_competitive_mode
from ash_rl.tactical_model import load_tactical_policy
from ash_sim.tactical_env import AsyncTacticalVecEnv, TacticalMatchSpec

ARCHIVE = Path(__file__).resolve().parents[2] / "research/v7/raw/v73/native-gym-draft.jsonl"
SEED = 97330


class FixedSeedBatch(AsyncTacticalVecEnv):
    def _next_seed(self) -> int:
        return SEED


class SeparateOperations:
    """Expose just the previous API on the same extension and Rayon pool."""

    def __init__(self, pool: Any) -> None:
        self.step_preparations = pool.step_preparations
        self.step_drafts = pool.step_drafts

    def resolve_opening(self, opening: Any) -> bytes:
        return bytes(opening.resolve_normal_fields())


@torch.inference_mode()
def trial(
    vector: AsyncTacticalVecEnv,
    actions: list[NDArray[np.int64]],
    target: str,
    sampler: PackedGraphInference | None,
) -> dict[str, float]:
    device = torch.device("cuda")
    indices = range(vector.num_envs)
    reset_start = perf_counter()
    observations = [row[2] for row in vector.reset_all()]
    inference = 0.0
    start = perf_counter()
    for offset, expected in enumerate(actions):
        chosen = expected
        if sampler is not None:
            before = perf_counter()
            output, logp, survival, share = sampler.sample(np.stack(observations), device)
            chosen = output.cpu().numpy()
            torch.stack((logp, survival, share), dim=-1).float().cpu().tolist()
            inference += perf_counter() - before
            if not np.array_equal(chosen, expected):
                index = int(np.flatnonzero((chosen != expected).any(axis=1))[0])
                raise ValueError(
                    f"Small BC divergence at step {offset}, env {index}: "
                    f"expected {expected[index].tolist()}, got {chosen[index].tolist()}"
                )
        dispatch = perf_counter()
        results = vector.step_batch(indices, chosen)
        observations = [result.next_obs_u8 for result in results]
    end = perf_counter()
    if any(
        result.info["round"] != 2
        or hashlib.sha256(result.next_obs_u8.tobytes()).hexdigest() != target
        for result in results
    ):
        raise ValueError("R2 observation differs from the verified trajectory")
    return {
        "reset_s": start - reset_start,
        "total_s": end - start,
        "inclusive_s": end - reset_start,
        "inference_s": inference,
        "last_ready_s": end - dispatch,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, help="Run packed CUDA Graph inference")
    parser.add_argument("--bf16", action="store_true", help="Check BF16 against the FP32 tape")
    parser.add_argument("--cpus", nargs="+", type=int)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument(
        "--compare-handoff",
        action="store_true",
        help="Compare grouped resets and compact settlement against the previous JSON path",
    )
    parser.add_argument("--batches", nargs="+", type=int, default=[1, 4, 16])
    parser.add_argument("--repeats", type=int, default=8)
    args = parser.parse_args()
    if min(args.threads, args.repeats, *args.batches) < 1:
        parser.error("Expected positive thread, batch and repeat counts")
    if args.bf16 and not args.checkpoint:
        parser.error("--bf16 requires --checkpoint")
    process = import_module("psutil").Process()
    if args.cpus:
        process.cpu_affinity(args.cpus)
    torch.set_num_threads(1)
    native = import_module("ash_battle_batch")
    binary = (
        import_module("ash_battle_batch.ash_battle_batch")
        if hasattr(native, "__path__")
        else native
    )
    extension = Path(str(binary.__file__))
    mode, rules, encoding = pinned_competitive_mode()
    spec = TacticalMatchSpec("native", mode, (0, 1, 2, 3), 0.0, 0, 0.0)
    archive = ARCHIVE.read_text(encoding="utf-8").splitlines()
    tape = next(row for row in map(json.loads, archive) if row["seed"] == SEED)
    if tape["rules"] != rules:
        raise ValueError("Trajectory rules differ from this checkout")
    steps = tape["picks"] + tape["prepTape"]
    target = tape["readyTransitions"][3]["after"]
    sampler = None
    if args.checkpoint:
        if hashlib.sha256(args.checkpoint.read_bytes()).hexdigest() != tape["checkpoint"]:
            raise ValueError("Expected the archived Small BC checkpoint")
        model = load_tactical_policy(
            args.checkpoint,
            torch.device("cuda"),
            expected_encoding=encoding,
            allow_missing_encoding=True,
        ).eval()
        sampler = PackedGraphInference(model, args.bf16, deterministic=True)
    pool = native.NativeFieldPool(args.threads)
    pools: dict[str, tuple[Any, Any]] = {"serial": (None, None), "shared": (pool, None)}
    if args.compare_handoff:
        if not hasattr(pool, "reset_openings") or not hasattr(pool, "finish_round"):
            parser.error("Rebuild the extension to compare reset and settlement")
        control = SeparateOperations(pool)
        pools = {"separate": (control, control), "grouped": (None, pool)}
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("w", encoding="utf-8") as log:

        def emit(**row: Any) -> None:
            print(json.dumps(row), file=log, flush=True)

        emit(
            seed=SEED,
            rules=rules,
            cpus=process.cpu_affinity(),
            threads=args.threads,
            steps=len(steps),
            repeats=args.repeats,
            r2=target,
            extension=hashlib.sha256(extension.read_bytes()).hexdigest(),
            compare_handoff=args.compare_handoff,
            checkpoint=tape["checkpoint"] if sampler else None,
            precision=("bf16" if args.bf16 else "fp32") if sampler else None,
            gpu=torch.cuda.get_device_name() if sampler else None,
        )
        for batch in args.batches:
            actions = [
                np.tile(np.array(step["action"], dtype=np.int64), (batch, 1)) for step in steps
            ]
            with ExitStack() as stack:
                vectors = {
                    name: stack.enter_context(
                        closing(
                            FixedSeedBatch(
                                batch,
                                lambda *_: spec,
                                native_opening=True,
                                native_field_pool=field_pool,
                                native_prep_pool=prep_pool,
                            )
                        )
                    )
                    for name, (field_pool, prep_pool) in pools.items()
                }
                samples: dict[str, list[dict[str, float]]] = {name: [] for name in vectors}
                for repeat in range(-1, args.repeats):
                    for name in list(vectors) if repeat % 2 == 0 else reversed(vectors):
                        try:
                            row = trial(vectors[name], actions, target, sampler)
                        except ValueError as error:
                            emit(batch=batch, backend=name, repeat=repeat, error=str(error))
                            raise
                        if repeat >= 0:
                            emit(batch=batch, backend=name, repeat=repeat, **row)
                            samples[name].append(row)
                for name, rows in samples.items():
                    medians = {key: statistics.median(row[key] for row in rows) for key in rows[0]}
                    rate = batch * len(steps) / medians["total_s"]
                    emit(
                        batch=batch,
                        backend=name,
                        median=medians,
                        decisions_s=rate,
                        decisions_with_reset_s=batch * len(steps) / medians["inclusive_s"],
                    )
                    print(batch, name, round(rate, 1), "decisions/s", medians, flush=True)


if __name__ == "__main__":
    main()
