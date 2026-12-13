"""Compare CUDA rollout schedules on verified openings, including the final drain."""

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
from audit_native_openings import check_seeds, read
from bench_native_pool import ARCHIVE, SEED, FixedSeedBatch, SeparateOperations

from ash_rl.competitive_rollout import pinned_competitive_mode
from ash_rl.native_inference import InferenceWindow, PipelinedInference, run_window
from ash_rl.tactical_model import load_tactical_policy
from ash_sim.tactical_env import AsyncTacticalVecEnv, StrongholdTacticalEnv, TacticalMatchSpec


def verify_panel(
    seeds: list[int],
    result: InferenceWindow,
    oracle: StrongholdTacticalEnv,
    checked: dict[tuple[int, bytes], tuple[bytes, tuple[Any, ...]]],
    *,
    through_r2: bool = False,
) -> None:
    """Replay each distinct GPU trajectory once. Time spent here is outside the benchmark."""
    if len(result.final) != len(seeds):
        raise ValueError("Incomplete rollout")
    for index, (seed, row) in enumerate(zip(seeds, result.final, strict=True)):
        tape = result.actions[:, index]
        key = seed, tape.tobytes()
        if key not in checked:
            oracle.reset(seed)
            for step, action in enumerate(tape):
                expected = oracle.step(*action.tolist())
                expected_round = 2 if through_r2 and step + 1 == len(tape) else 1
                if (
                    not expected[-1]["exec_ok"]
                    or expected[3]
                    or expected[-1]["round"] != expected_round
                ):
                    raise ValueError(f"Invalid trajectory for seed {seed} at step {step}")
            checked[key] = hashlib.sha256(expected[0].tobytes()).digest(), expected[1:]
        digest, reply = checked[key]
        info = {k: v for k, v in row.info.items() if k != "env_label"}
        if (
            row.env_idx != index
            or hashlib.sha256(row.next_obs_u8.tobytes()).digest() != digest
            or (row.next_seat, row.reward, row.terminated, info) != reply
        ):
            raise ValueError(f"Oracle mismatch in env {index} at seed {seed}")


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--envs", type=int, default=128)
    parser.add_argument("--group", type=int, default=32)
    parser.add_argument("--threads", type=int, default=16)
    parser.add_argument("--repeats", type=int, default=6)
    parser.add_argument("--precision", choices=["fp32", "fp16", "bf16"], default="fp32")
    parser.add_argument("--compact", action="store_true")
    parser.add_argument("--fused-cuda", action="store_true", help="Freeze a fused FP16 actor")
    parser.add_argument(
        "--include-full",
        action="store_true",
        help="Add the full-size unfused baseline to a fusion comparison",
    )
    parser.add_argument("--token-limit", type=int, help="Add a bounded active-token graph")
    parser.add_argument("--draft-limit", type=int, help="Draft width for indexed variants")
    parser.add_argument("--openings", type=Path, help="Use a verified multi-seed preparation panel")
    parser.add_argument(
        "--r2-seed", type=int, help="Repeat one complete --openings case through the first round"
    )
    parser.add_argument("--horizon", type=int, default=24, help="Steps per --openings seed")
    comparison = parser.add_mutually_exclusive_group()
    comparison.add_argument("--compare-fused", action="store_true", help="Vary only FP16 fusion")
    comparison.add_argument(
        "--compare-handoff",
        action="store_true",
        help="Hold inference and preparation fixed and compare reset and settlement paths",
    )
    comparison.add_argument(
        "--groups", type=int, nargs="+", help="Sweep pipeline group sizes with one prep pool"
    )
    parser.add_argument(
        "--overlap-groups",
        action="store_true",
        help="Overlap native preparation and inference at every size in --groups",
    )
    comparison.add_argument(
        "--compare-overlap",
        action="store_true",
        help="Compare a single-threaded handoff with concurrent native preparation",
    )
    comparison.add_argument(
        "--compare-fields",
        action="store_true",
        help="Compare per-match and shared combat scheduling through R2, with and without overlap",
    )
    comparison.add_argument(
        "--compare-draft",
        action="store_true",
        help="Compare overlapped fixed-width inference with and without draft deduplication",
    )
    parser.add_argument(
        "--coalesce-drafts",
        action="store_true",
        help="Share identical draft observations across environments in all groups",
    )
    comparison.add_argument("--ablate", action="store_true")
    comparison.add_argument(
        "--compare-prep", action="store_true", help="Vary only the Rust prep pool"
    )
    args = parser.parse_args()
    if (args.coalesce_drafts or args.compare_draft) and not args.compact:
        parser.error("Sharing draft inference requires --compact")
    if args.coalesce_drafts and not (args.groups or args.compare_overlap or args.compare_fields):
        parser.error("Use --coalesce-drafts with --groups, --compare-overlap or --compare-fields")
    if args.overlap_groups and not args.groups:
        parser.error("--overlap-groups requires --groups")
    if args.r2_seed is not None and not args.openings:
        parser.error("--r2-seed requires --openings")
    if args.compare_fields and args.openings and args.r2_seed is None:
        parser.error("Use a verified --r2-seed to compare field scheduling")
    if args.draft_limit is not None and not (args.compact and args.token_limit is not None):
        parser.error("Use --compact and --token-limit with --draft-limit")
    if (args.fused_cuda or args.compare_fused) and args.precision != "fp16":
        parser.error("Fusion requires --precision fp16")
    if args.fused_cuda and args.compare_fused:
        parser.error("Use only one fusion option")
    if args.include_full and not args.compare_fused:
        parser.error("--include-full requires --compare-fused")
    widths = args.groups or [args.group]
    if min(args.envs, args.threads, args.repeats, *widths) < 1 or any(
        args.envs % width for width in widths
    ):
        parser.error("Use positive counts and complete groups")
    if len(set(widths)) != len(widths):
        parser.error("Supply distinct group sizes")
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    mode, rules, encoding = pinned_competitive_mode()
    spec = TacticalMatchSpec("native", mode, (0, 1, 2, 3), 0.0, 0, 0.0)
    checkpoint = hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
    seeds: list[int] = []
    if args.openings:
        panel = read(args.openings)
        if (rules, encoding, checkpoint) != (
            panel["rules"],
            panel["encoding"],
            panel["checkpoint"],
        ):
            raise ValueError("Incompatible policy panel")
        if args.r2_seed is not None:
            check_seeds([args.r2_seed])
            matches = [c for c in panel["cases"] if c["seed"] == args.r2_seed and c["reachedR2"]]
            if len(matches) != 1 or matches[0]["verifiedSteps"] != len(matches[0]["tape"]):
                parser.error("Need a single verified R2 transition for --r2-seed")
            cases = matches * args.envs
            seeds = [args.r2_seed] * args.envs
            horizon = len(matches[0]["tape"])
        else:
            cases = panel["cases"][: args.envs]
            seeds = [case["seed"] for case in cases]
            check_seeds(seeds)
            if len(seeds) != args.envs or not 1 <= args.horizon <= min(
                min(c["verifiedSteps"], len(c["tape"]) - 1) for c in cases
            ):
                parser.error("Need a complete verified preparation prefix for every environment")
            horizon = args.horizon
        expected = np.asarray([case["tape"][:horizon] for case in cases], dtype=np.int64).transpose(
            1, 0, 2
        )
        target = None
    else:
        rows = ARCHIVE.read_text(encoding="utf-8").splitlines()
        tape = next(row for row in map(json.loads, rows) if row["seed"] == SEED)
        if checkpoint != tape["checkpoint"] or rules != tape["rules"]:
            raise ValueError("Expected the frozen Small BC weights and rules")
        steps = tape["picks"] + tape["prepTape"]
        horizon = len(steps)
        expected = np.array([step["action"] for step in steps], dtype=np.int64)[:, None, :]
        target = tape["readyTransitions"][3]["after"]

    class PanelBatch(AsyncTacticalVecEnv):
        def _next_seed(self) -> int:
            return seeds[super()._next_seed() % len(seeds)]

    actor = load_tactical_policy(
        args.checkpoint,
        torch.device("cuda"),
        expected_encoding=encoding,
        allow_missing_encoding=True,
    ).eval()
    native = import_module("ash_battle_batch")
    binary = (
        import_module("ash_battle_batch.ash_battle_batch")
        if hasattr(native, "__path__")
        else native
    )
    pool = native.NativeFieldPool(args.threads)
    separate = SeparateOperations(pool) if args.compare_handoff else None
    arms = {"full": (args.envs, False, False), "pipeline": (args.group, True, args.compact)}
    if args.compare_prep:
        arms = {
            "pipeline_workers": (args.group, False, args.compact),
            "pipeline": (args.group, True, args.compact),
        }
    if args.ablate:
        arms["pipeline_workers"] = (args.group, False, False)
        if args.compact:
            arms["pipeline_dense"] = (args.group, True, False)
    if args.compare_overlap or args.compare_fields:
        schedules = ["paired", "overlap"]
        if args.compare_fields:
            schedules.extend(["paired_fields", "overlap_fields"])
        arms = {name: (args.group, True, args.compact) for name in schedules}
    elif args.compare_draft:
        arms = {name: (args.group, True, args.compact) for name in ("overlap", "shared_draft")}
    elif args.compare_handoff:
        if not hasattr(pool, "reset_openings") or not hasattr(pool, "finish_round"):
            parser.error("Rebuild the extension to compare reset and settlement")
        arms = {
            "separate": (args.group, False, args.compact),
            "grouped": (args.group, True, args.compact),
        }
    elif args.compare_fused:
        arms = {name: (args.group, True, args.compact) for name in ("pipeline", "fused")}
        if args.include_full:
            arms["full"] = (args.envs, False, False)
    elif args.groups:
        arms = {f"group_{width}": (width, True, args.compact) for width in widths}
    elif args.token_limit is not None:
        arms["pipeline_indexed"] = (args.group, True, args.compact)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with ExitStack() as stack:
        log = stack.enter_context(args.output.open("w", encoding="utf-8"))

        def emit(**row: Any) -> None:
            print(json.dumps(row), file=log, flush=True)

        emit(
            seed=SEED if not seeds else args.r2_seed,
            reference_device=panel.get("policyDevice", "cpu") if seeds else "cpu",
            panel=seeds,
            token_limit=args.token_limit,
            draft_limit=args.draft_limit,
            rules=rules,
            checkpoint=checkpoint,
            r2=target,
            gpu=torch.cuda.get_device_name(),
            torch=torch.__version__,
            cpus=import_module("psutil").Process().cpu_affinity(),
            extension=hashlib.sha256(Path(str(binary.__file__)).read_bytes()).hexdigest(),
            threads=args.threads,
            envs=args.envs,
            steps=horizon,
            precision=args.precision,
            fused_cuda=args.fused_cuda,
            compare_fused=args.compare_fused,
            compare_handoff=args.compare_handoff,
            compare_overlap=args.compare_overlap,
            compare_draft=args.compare_draft,
            coalesce_drafts=args.coalesce_drafts,
            overlap_groups=args.overlap_groups,
            compare_fields=args.compare_fields,
            repeats=args.repeats,
            group_prep_compact=arms,
        )
        checked: dict[tuple[int, bytes], tuple[bytes, tuple[Any, ...]]] = {}
        oracle = (
            stack.enter_context(
                closing(
                    StrongholdTacticalEnv(mode, controlled_seats=(0, 1, 2, 3), exact_engine=True)
                )
            )
            if seeds
            else None
        )
        vector_type = PanelBatch if seeds else FixedSeedBatch
        pool_keys = {
            name: (prep, name in ("paired_fields", "overlap_fields"))
            for name, (_, prep, _) in arms.items()
        }
        vectors = {
            (prep, shared): stack.enter_context(
                closing(
                    vector_type(
                        args.envs,
                        lambda *_: spec,
                        base_seed=0,
                        native_opening=True,
                        native_prep_pool=pool if prep else separate,
                        native_field_pool=pool if shared else (None if prep else separate),
                    )
                )
            )
            for prep, shared in dict.fromkeys(pool_keys.values())
        }
        configs = {
            name: (
                width,
                compact,
                args.token_limit
                if name != "full"
                and (
                    args.groups
                    or args.compare_fused
                    or args.compare_handoff
                    or args.compare_overlap
                    or args.compare_draft
                    or args.compare_fields
                    or name == "pipeline_indexed"
                )
                else None,
                args.fused_cuda or name == "fused",
            )
            for name, (width, _, compact) in arms.items()
        }
        samplers = {
            (width, compact, limit, fused): stack.enter_context(
                closing(
                    PipelinedInference(
                        actor,
                        width,
                        precision=args.precision,
                        compact=compact,
                        token_limit=limit,
                        draft_limit=args.draft_limit if limit is not None else None,
                        fused_cuda=fused,
                    )
                )
            )
            for width, compact, limit, fused in dict.fromkeys(configs.values())
        }
        samples: dict[str, list[float]] = {name: [] for name in arms}
        inclusive: dict[str, list[float]] = {name: [] for name in arms}
        handoff_reference: tuple[bytes, bytes] | None = None
        group_signatures: dict[str, tuple[bytes, bytes]] = {}
        names = list(arms)
        for repeat in range(-1, args.repeats):
            pivot = repeat % len(names)
            for name in names[pivot:] + names[:pivot]:
                vector = vectors[pool_keys[name]]
                sampler = samplers[configs[name]]
                reset_start = perf_counter()
                frames = [row[2] for row in vector.reset_all()]
                reset_s = perf_counter() - reset_start
                sampler.graph_batches.clear()
                start = perf_counter()
                result = run_window(
                    vector,
                    sampler,
                    frames,
                    horizon,
                    overlap_preparation=args.overlap_groups
                    or name in ("overlap", "overlap_fields", "shared_draft"),
                    coalesce_drafts=args.coalesce_drafts or name == "shared_draft",
                )
                elapsed = perf_counter() - start
                if (
                    args.compare_handoff
                    or args.compare_overlap
                    or args.compare_draft
                    or args.compare_fields
                    or args.groups
                ):
                    signature = (
                        hashlib.sha256(result.actions.tobytes()).digest(),
                        hashlib.sha256(result.scores.tobytes()).digest(),
                    )
                    if args.groups:
                        # A different GEMM shape may have different rounding.
                        # Require stable results within each size, including warmup.
                        if group_signatures.setdefault(name, signature) != signature:
                            raise ValueError(f"Repeated decisions or scores changed for {name}")
                    elif handoff_reference is None:
                        handoff_reference = signature
                    elif signature != handoff_reference:
                        raise ValueError(
                            f"Environment handoff changed the decisions or scores for {name}"
                        )
                differences = np.argwhere((result.actions != expected).any(axis=2))
                if oracle is not None:
                    verify_panel(
                        seeds, result, oracle, checked, through_r2=args.r2_seed is not None
                    )
                elif len(differences):
                    step, index = map(int, differences[0])
                    emit(
                        arm=name,
                        repeat=repeat,
                        step=step,
                        env=index,
                        expected=expected[step, 0].tolist(),
                        actual=result.actions[step, index].tolist(),
                    )
                    raise ValueError(f"Decision mismatch in {name} at step {step} in env {index}")
                elif len(result.final) != args.envs or any(
                    row.env_idx != index
                    or row.info["round"] != 2
                    or hashlib.sha256(row.next_obs_u8.tobytes()).hexdigest() != target
                    for index, row in enumerate(result.final)
                ):
                    raise ValueError("Unverified final observation")
                if repeat >= 0:
                    samples[name].append(elapsed)
                    inclusive[name].append(reset_s + elapsed)
                    emit(
                        arm=name,
                        repeat=repeat,
                        reset_s=reset_s,
                        total_s=elapsed,
                        inference_wait_s=result.wait_s,
                        environment_wait_s=result.environment_wait_s,
                        drain_s=result.drain_s,
                        graph_batches=sampler.graph_batches,
                        draft_unique=result.draft_unique,
                        evaluated_rows=sum(sampler.graph_batches.values()) * sampler.batch,
                        actions_sha256=hashlib.sha256(result.actions.tobytes()).hexdigest(),
                        scores_sha256=hashlib.sha256(result.scores.tobytes()).hexdigest(),
                        tape_differences=len(differences),
                    )
        for name, times in samples.items():
            median = statistics.median(times)
            rate = horizon * args.envs / median
            with_reset = horizon * args.envs / statistics.median(inclusive[name])
            emit(arm=name, median_s=median, decisions_s=rate, decisions_with_reset_s=with_reset)
            print(
                args.precision,
                name,
                round(rate, 1),
                "decisions/s,",
                round(with_reset, 1),
                "including reset",
                flush=True,
            )


if __name__ == "__main__":
    main()
