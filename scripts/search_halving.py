"""Screen public pre-Boss tactical candidates by personal LP loss on paired futures."""

import argparse
import json
import time
from contextlib import closing
from itertools import pairwise
from pathlib import Path
from statistics import mean
from typing import Any

from search_pilot import TASKS, Worker

from ash_rl.tactical_eval import _progress_interval


def halving(
    worker: Worker,
    task: str,
    board: dict[str, Any] | None,
    stages: list[tuple[int, int]],
    first_world: int,
    validation_world: int,
    validation_count: int,
) -> dict[str, Any]:
    if (
        not stages
        or min(cap for cap, _ in stages) < 1
        or stages[0][1] < 1
        or any(b[0] > a[0] or b[1] <= a[1] for a, b in pairwise(stages))
        or validation_count < 2
        or first_world <= 0
        or validation_world < first_world + stages[-1][1]
        or validation_world + validation_count > 2**32
    ):
        raise ValueError("Expected decreasing candidate caps and disjoint cumulative world budgets")
    public = {"board": board} if board is not None else {}
    desc = worker.query(task, first_world, **public)
    actions = [tuple(a) for a in desc["actions"]]
    if len(actions) > stages[0][0]:
        raise ValueError("First stage must cover the legal set or supply an explicit policy prior")
    started = time.perf_counter()
    losses: dict[tuple[int, ...], list[float]] = {a: [] for a in actions}
    survivors = actions.copy()
    for cap, worlds in stages:
        survivors = survivors[:cap]
        for a in survivors:
            for j in range(len(losses[a]), worlds):
                losses[a].append(worker.query(task, first_world + j, action=a, **public)["lp_loss"])
        survivors.sort(key=lambda a: mean(losses[a]))
    best = mean(losses[survivors[0]])
    winners = [a for a in survivors if mean(losses[a]) == best]
    incumbent = tuple(desc.get("incumbent", desc["bot"]))
    validation = []
    # An unresolved final tie supplies no unique action for imitation.
    if len(winners) == 1 and winners[0] != incumbent:
        for world in range(validation_world, validation_world + validation_count):
            old = worker.query(task, world, action=incumbent, **public)["lp_loss"]
            new = worker.query(task, world, action=winners[0], **public)["lp_loss"]
            validation.append(old - new)
    interval = _progress_interval(validation) if validation else None
    return dict(
        task=task,
        objective="own_preboss_lp_loss",
        training_allowed=False,
        first_world=first_world,
        stages=stages,
        validation_world=validation_world,
        candidates=[dict(action=a, losses=v) for a, v in losses.items()],
        search_battles=sum(map(len, losses.values())),
        best_actions=winners,
        reference=incumbent,
        validation_battles=2 * len(validation),
        paired_improvements=validation,
        improvement_ci95=interval,
        resolved_improvement=bool(interval and interval[0] > 0),
        seconds=time.perf_counter() - started,
    )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task", choices=TASKS, default="position")
    p.add_argument("--board", type=Path, help="Public facing fixture with stage, round and units")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--stages", default="80x8,16x32,4x128")
    p.add_argument("--first-world", type=int, default=38001)
    p.add_argument("--validation-world", type=int, default=103001)
    p.add_argument("--validation-count", type=int, default=64)
    args = p.parse_args()
    stages = []
    for part in args.stages.split(","):
        cap, count = part.split("x")
        stages.append((int(cap), int(count)))
    board = json.loads(args.board.read_bytes()) if args.board else None
    with closing(Worker()) as worker:
        report = halving(
            worker,
            args.task,
            board,
            stages,
            args.first_world,
            args.validation_world,
            args.validation_count,
        )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, allow_nan=False) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                k: report[k]
                for k in (
                    "task",
                    "search_battles",
                    "validation_battles",
                    "best_actions",
                    "improvement_ci95",
                    "seconds",
                )
            }
        )
    )


if __name__ == "__main__":
    main()
