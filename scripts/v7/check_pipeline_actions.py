"""Compare frozen decisions and greedy GPU actions on identical, teacher-forced observations."""

import argparse
import hashlib
import json
from contextlib import ExitStack, closing
from pathlib import Path
from typing import Literal

import numpy as np
import torch
from audit_native_openings import read
from bench_native_pool import ARCHIVE
from numpy.typing import NDArray

from ash_rl.competitive_rollout import pinned_competitive_mode
from ash_rl.native_inference import PipelinedInference
from ash_rl.stronghold_bench import _legal
from ash_rl.tactical_model import load_tactical_policy
from ash_sim.tactical_env import StrongholdTacticalEnv

Decision = tuple[int, int, NDArray[np.uint8], list[int]]
Precision = Literal["fp32", "fp16", "bf16"]


class _AllEquipmentHeads(PipelinedInference):
    """Keep the same input, mask and autocast while running every equipment head."""

    def _forward(self, mode: str) -> torch.Tensor:
        return super()._forward(mode.removesuffix("_no_equip"))


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--group", type=int, default=32)
    parser.add_argument(
        "--check-fused", action="store_true", help="Require identical FP16 actions and scores"
    )
    parser.add_argument("--openings", type=Path, help="Verified consecutive-seed opening panel")
    parser.add_argument("--token-limits", nargs="+", type=int, default=[])
    parser.add_argument("--draft-limit", type=int, help="Draft width for indexed variants")
    args = parser.parse_args()
    if args.group < 1:
        parser.error("Expected a positive inference group size")
    torch.set_num_threads(1)
    mode, rules, encoding = pinned_competitive_mode()
    digest = hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
    if args.openings:
        audit = read(args.openings)
        if (audit["rules"], audit["encoding"], audit["checkpoint"]) != (rules, encoding, digest):
            raise ValueError("Incompatible policy panel")
        cases = [(row["seed"], row["tape"]) for row in audit["cases"]]
    else:
        cases = []
        for tape in map(json.loads, ARCHIVE.read_text(encoding="utf-8").splitlines()):
            if tape["rules"] != rules or tape["checkpoint"] != digest:
                raise ValueError("Expected the frozen rules and Small BC checkpoint")
            entries = tape["picks"] + tape["prepTape"] + tape["nextPrepTape"]
            if tape["firstUnsupported"].startswith("R2 "):
                entries.append({"action": tape["nextPrepAction"]})
            cases.append((tape["seed"], [entry["action"] for entry in entries]))
    phases: dict[str, list[Decision]] = {"draft": [], "prep": []}
    with closing(
        StrongholdTacticalEnv(
            mode, controlled_seats=(0, 1, 2, 3), native_opening=True, exact_engine=True
        )
    ) as env:
        for seed, actions in cases:
            frame, _, meta = env.reset(seed)
            for index, action in enumerate(actions):
                phase = "prep" if meta["decision_kind"] == "prep" else "draft"
                phases[phase].append((seed, index, frame, action))
                if index + 1 < len(actions):
                    frame, _, _, _, meta = env.step(*action)
    actor = load_tactical_policy(
        args.checkpoint,
        torch.device("cuda"),
        expected_encoding=encoding,
        allow_missing_encoding=True,
    ).eval()
    variants: list[tuple[Precision, bool, int | None]] = []
    precisions: tuple[Precision, ...] = ("fp32", "fp16", "bf16")
    for precision in precisions:
        variants.append((precision, False, None))
        variants.append((precision, True, None))
        variants.extend((precision, True, limit) for limit in args.token_limits)
    reference: dict[tuple[int, int], list[int]] = {}
    dense: dict[tuple[Precision, int, int], list[int]] = {}
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("w", encoding="utf-8") as log:
        for precision, compact, limit in variants:
            differences = []
            against_gpu = 0
            against_dense = 0
            with ExitStack() as stack:
                sampler = stack.enter_context(
                    closing(
                        PipelinedInference(
                            actor,
                            args.group,
                            precision=precision,
                            compact=compact,
                            token_limit=limit,
                            draft_limit=args.draft_limit if limit is not None else None,
                        )
                    )
                )
                unpruned = None
                if limit is not None:
                    unpruned = stack.enter_context(
                        closing(
                            _AllEquipmentHeads(
                                actor,
                                args.group,
                                precision=precision,
                                compact=compact,
                                token_limit=limit,
                                draft_limit=args.draft_limit,
                            )
                        )
                    )
                fused = None
                if args.check_fused and precision == "fp16":
                    fused = stack.enter_context(
                        closing(
                            PipelinedInference(
                                actor,
                                args.group,
                                precision=precision,
                                compact=compact,
                                token_limit=limit,
                                draft_limit=args.draft_limit if limit is not None else None,
                                fused_cuda=True,
                            )
                        )
                    )
                for items in phases.values():
                    for start in range(0, len(items), args.group):
                        part = items[start : start + args.group]
                        frames = [item[2] for item in part]
                        frames.extend([frames[-1]] * (args.group - len(part)))
                        sampler.submit(frames)
                        chosen, scores = sampler.receive()
                        if not np.isfinite(scores).all():
                            raise ValueError("Non-finite inference scores")
                        if unpruned is not None:
                            unpruned.submit(frames)
                            all_actions, all_scores = unpruned.receive()
                            np.testing.assert_array_equal(all_actions, chosen)
                            np.testing.assert_array_equal(all_scores, scores)
                        if fused is not None:
                            fused.submit(frames)
                            fast_actions, fast_scores = fused.receive()
                            np.testing.assert_array_equal(fast_actions, chosen)
                            np.testing.assert_array_equal(fast_scores, scores)
                        for (seed, index, frame, expected), actual in zip(
                            part, chosen[: len(part)].tolist(), strict=True
                        ):
                            if not _legal(frame, tuple(actual)):
                                raise ValueError(f"Illegal action at seed {seed}, decision {index}")
                            against_gpu += int(
                                reference.setdefault((seed, index), actual) != actual
                            )
                            against_dense += int(
                                dense.setdefault((precision, seed, index), actual) != actual
                            )
                            if actual != expected:
                                differences.append(
                                    dict(
                                        seed=seed, decision=index, actual=actual, expected=expected
                                    )
                                )
            print(
                precision,
                compact,
                limit,
                "vs tape",
                len(differences),
                "vs GPU FP32",
                against_gpu,
                "vs dense",
                against_dense,
            )
            print(
                json.dumps(
                    dict(
                        precision=precision,
                        compact=compact,
                        token_limit=limit,
                        draft_limit=args.draft_limit if limit is not None else None,
                        group=args.group,
                        graph_batches=sampler.graph_batches,
                        fused_fp16_verified=fused is not None,
                        equipment_batches_verified=sum(
                            count
                            for name, count in sampler.graph_batches.items()
                            if name.endswith("_no_equip") and unpruned is not None
                        ),
                        checkpoint=digest,
                        rules=rules,
                        states={key: len(values) for key, values in phases.items()},
                        differences=differences,
                        gpu_fp32_mismatches=against_gpu,
                        same_precision_mismatches=against_dense,
                    )
                ),
                file=log,
            )


if __name__ == "__main__":
    main()
