"""Paired full-match evaluation on a fixed Bot or frozen tactical opponent panel."""

from __future__ import annotations

import argparse
import json
import shutil
from contextlib import closing, nullcontext
from dataclasses import asdict
from pathlib import Path
from statistics import mean
from typing import Any

import torch

from ash_rl.competitive_ppo import EVAL_SEED_START
from ash_rl.competitive_rollout import CompetitiveWorkers, Game, pinned_competitive_mode, play_batch
from ash_rl.run_manifest import file_hash, headless_hash, parallel_fields_hash
from ash_rl.tactical_eval import _progress_interval, wilson95
from ash_rl.tactical_model import load_tactical_policy


def summarize(games: list[Game]) -> dict[str, Any]:
    rows = [g.outcomes[g.learner_seats[0]] for g in games]
    reached = [r for r in rows if r.reached_boss]
    ranked = [r for r in reached if r.total_damage]
    return dict(
        games=len(rows),
        survival=mean(r.alive for r in rows),
        survival_ci95=wilson95(sum(r.alive for r in rows), len(rows)),
        boss_reach=mean(r.reached_boss for r in rows),
        unconditional_share=mean(r.competitive_share for r in rows),
        positive_share_rate=mean(r.competitive_share > 0 for r in rows),
        conditional_share=mean(r.share for r in reached) if reached else None,
        monopoly=mean(r.competitive_share == 1 for r in rows),
        first=mean(r.damage > 0 and r.rank == 1 for r in rows),
        mvp=mean(
            g.victory and r.damage > 0 and r.rank == 1 for g, r in zip(games, rows, strict=True)
        ),
        mean_rank_on_scored_boss=mean(r.rank for r in ranked) if ranked else None,
        personal_damage=mean(r.damage for r in rows),
        competitor_elimination=mean(
            mean(not r.alive for seat, r in enumerate(g.outcomes) if seat != g.learner_seats[0])
            for g in games
        ),
        team_win=mean(g.victory for g in games),
        team_damage=mean(r.total_damage for r in rows),
    )


def compare(a: list[Game], b: list[Game], tolerance: float) -> dict[str, Any]:
    if (
        not a
        or [(g.seed, g.learner_seats) for g in a] != [(g.seed, g.learner_seats) for g in b]
        or len({g.seed for g in a}) != len(a)
    ):
        raise ValueError("Expected complete matched pairs with independent seeds")
    if not 0 <= tolerance <= 1:
        raise ValueError("Invalid survival tolerance")
    pairs = [
        (x.outcomes[x.learner_seats[0]], y.outcomes[y.learner_seats[0]])
        for x, y in zip(a, b, strict=True)
    ]
    life = [int(x.alive) - int(y.alive) for x, y in pairs]
    share = [x.competitive_share - y.competitive_share for x, y in pairs]
    # Combine one-sided 97.5% bounds for discordant pair rates (Bonferroni).
    # This retains uncertainty even when a short panel has no discordant pairs.
    pos = wilson95(life.count(1), len(pairs))
    neg = wilson95(life.count(-1), len(pairs))
    survival_ci = (pos[0] - neg[1], pos[1] - neg[0])
    share_ci = _progress_interval(share)
    decision = "HOLD"
    if survival_ci[1] < -tolerance:
        decision = "REJECT"
    elif survival_ci[0] > 0 or (survival_ci[0] >= -tolerance and share_ci[0] > 0):
        decision = "PROMOTE"
    return dict(
        decision=decision,
        pairs=len(pairs),
        survival_delta=mean(life),
        survival_interval=survival_ci,
        tolerance=tolerance,
        unconditional_share_delta=mean(share),
        paired_share_ci95=share_ci,
    )


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("candidate", type=Path)
    p.add_argument("--incumbent", type=Path)
    p.add_argument("--survival-tolerance", type=float)
    p.add_argument("--opponent", action="append", help="Repeat bot or a tactical checkpoint path")
    p.add_argument("--seed", type=int, default=EVAL_SEED_START)
    p.add_argument("--games", type=int, default=200)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument(
        "--parallel-batches",
        type=int,
        default=1,
        help="Overlap this many complete evaluation batches without merging inference requests",
    )
    p.add_argument(
        "--rotate-seats",
        action="store_true",
        help="Cycle through all seats for each fixed opponent",
    )
    p.add_argument(
        "--replays",
        action="store_true",
        help="Include executable seat/action prefixes in match JSONL",
    )
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument(
        "--reuse-workers", action="store_true", help="Keep exact workers between evaluation batches"
    )
    p.add_argument(
        "--exact-graph-inference",
        action="store_true",
        help="Reuse exact workers and replay full-width CUDA graphs at each actual batch size",
    )
    p.add_argument(
        "--async-actor-readback",
        action="store_true",
        help="Let the workers wait for CUDA receipts while other batches run",
    )
    p.add_argument("--match-library", type=Path, help="Use the frozen Node + Rust match backend")
    p.add_argument(
        "--omit-renderer",
        action="store_true",
        help="Skip client-only battle rendering and socket views",
    )
    p.add_argument(
        "--parallel-fields",
        nargs="?",
        const=2,
        default=0,
        type=int,
        choices=(2, 4),
        help="Use two or four headless Node threads per game for independent normal fields",
    )
    p.add_argument(
        "--command-actions", action="store_true", help="Use legal command macro observations"
    )
    args = p.parse_args(argv)
    if args.parallel_fields:
        if args.match_library:
            p.error("--parallel-fields requires pure Node without --match-library")
        args.omit_renderer = True
    if args.exact_graph_inference and torch.device(args.device).type != "cuda":
        p.error("--exact-graph-inference requires a CUDA device")
    if args.async_actor_readback and not (args.exact_graph_inference and args.parallel_batches > 1):
        p.error(
            "--async-actor-readback needs --exact-graph-inference and multiple --parallel-batches"
        )
    if args.incumbent and args.survival_tolerance is None:
        p.error("Set --survival-tolerance for the paired promotion test")
    if (
        min(args.games, args.batch, args.parallel_batches) < 1
        or args.seed < EVAL_SEED_START
        or args.seed + args.games > 2**32
        or (args.survival_tolerance is not None and not 0 <= args.survival_tolerance <= 1)
    ):
        p.error("Invalid evaluation panel or tolerance")
    if args.out.exists() and any(args.out.iterdir()):
        p.error("Use an empty directory for the evaluation receipt")
    args.out.mkdir(parents=True, exist_ok=True)
    mode, rules, encoding = pinned_competitive_mode(args.command_actions)
    device = torch.device(args.device)
    pool = args.opponent or ["bot"]
    opponent_ids = [file_hash(Path(o)) if o != "bot" else o for o in pool]
    opponents = [
        None
        if o == "bot"
        else load_tactical_policy(Path(o), device, expected_encoding=encoding).eval()
        for o in pool
    ]
    if any(o != "bot" and file_hash(Path(o)) != h for o, h in zip(pool, opponent_ids, strict=True)):
        raise ValueError("Opponent checkpoint changed while loading")
    result: dict[str, Any] = dict(
        rules=rules,
        encoding=encoding,
        opponents=opponent_ids,
        learner_seat="rotating" if args.rotate_seats else 0,
        start_round=1,
        seed=args.seed,
    )
    if args.match_library:
        result["match_library_sha256"] = file_hash(args.match_library)
    if args.omit_renderer:
        result["headless_sha256"] = headless_hash()
    if args.parallel_fields:
        result["parallel_normal_fields"] = True
        result["normal_field_threads"] = args.parallel_fields
        result["parallel_sha256"] = parallel_fields_hash()
    reuse_workers = args.reuse_workers or args.exact_graph_inference
    slots = min(args.games, args.batch * args.parallel_batches)
    if args.parallel_batches > 1:
        result.update(batch=args.batch, parallel_batches=args.parallel_batches)
    if args.async_actor_readback:
        result["async_actor_readback"] = True
    if reuse_workers:
        result.update(reuse_workers=True, exact_graph_inference=args.exact_graph_inference)
    rolling = reuse_workers and args.parallel_batches > 1
    if rolling:
        result["rolling_batches"] = True
    panels = []
    for label, path in (("candidate", args.candidate), ("incumbent", args.incumbent)):
        if path is None:
            continue
        checksum = file_hash(path)
        policy = load_tactical_policy(path, device, expected_encoding=encoding).eval()
        panel = []
        with (
            closing(
                CompetitiveWorkers(
                    slots,
                    args.match_library,
                    args.command_actions,
                    omit_renderer=args.omit_renderer,
                    parallel_fields=args.parallel_fields,
                )
            )
            if reuse_workers
            else nullcontext() as workers,
            (args.out / f"{label}.jsonl").open("x", encoding="utf-8") as stream,
        ):
            by_seat: dict[int, list[int]] = {}
            for offset in range(args.games):
                seat = (offset // len(pool)) % mode.num_seats if args.rotate_seats else 0
                by_seat.setdefault(seat, []).append(args.seed + offset)
            window = args.games if rolling else slots
            for seat, seeds in (
                (seat, group[start : start + window])
                for seat, group in by_seat.items()
                for start in range(0, len(group), window)
            ):
                indices = [(s - args.seed) % len(pool) for s in seeds]
                batch = play_batch(
                    policy,
                    mode,
                    seeds,
                    (seat,),
                    [opponents[i] for i in indices],
                    deterministic=True,
                    collect=False,
                    record_actions=args.replays,
                    workers=workers,
                    omit_renderer=args.omit_renderer,
                    parallel_fields=args.parallel_fields,
                    greedy_graphs=args.exact_graph_inference,
                    async_actor_readback=args.async_actor_readback,
                    eval_batch_size=args.batch if args.parallel_batches > 1 else 0,
                    env_workers=slots if rolling else 0,
                    match_library=args.match_library,
                    command_actions=args.command_actions,
                )
                for g, i in zip(batch, indices, strict=True):
                    stream.write(
                        json.dumps(
                            dict(
                                seed=g.seed,
                                learner_seat=seat,
                                opponent=opponent_ids[i],
                                seats=[asdict(r) for r in g.outcomes],
                                victory=g.victory,
                                decisions=g.decisions,
                                **(
                                    dict(
                                        actions=g.replay,
                                        controlled_seats=[seat]
                                        if pool[i] == "bot"
                                        else list(range(mode.num_seats)),
                                        rules=rules,
                                        encoding=encoding,
                                    )
                                    if args.replays
                                    else {}
                                ),
                            )
                        )
                        + "\n"
                    )
                panel.extend(batch)
        if checksum != file_hash(path):
            raise ValueError("Evaluation checkpoint changed during the panel")
        result[label] = dict(sha256=checksum, **summarize(panel))
        panels.append(panel)
    if len(panels) == 2:
        result["comparison"] = compare(panels[0], panels[1], args.survival_tolerance)
        winners = {
            "competitive": "candidate"
            if result["comparison"]["decision"] == "PROMOTE"
            else "incumbent"
        }
        for name, metric in (
            ("survival", "survival"),
            ("damage_share", "unconditional_share"),
            ("mvp", "mvp"),
        ):
            winners[name] = (
                "candidate"
                if result["candidate"][metric] > result["incumbent"][metric]
                else "incumbent"
            )
        for name, side in winners.items():
            target = args.out / f"best_{name}.pt"
            staged = target.with_suffix(".tmp")
            shutil.copyfile(getattr(args, side), staged)
            if file_hash(staged) != result[side]["sha256"]:
                raise ValueError("Selected checkpoint changed since its evaluation")
            staged.replace(target)
        result["selected"] = winners
    report = json.dumps(result, allow_nan=False, indent=2)
    (args.out / "report.json").write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
