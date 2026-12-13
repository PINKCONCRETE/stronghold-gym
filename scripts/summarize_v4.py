"""Rebuild V4 tables and figures from the committed experiment receipts."""

import csv
import json
import re
from collections import Counter
from pathlib import Path
from statistics import median

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1] / "research/v4"
RAW = ROOT / "raw"
RUNS = {
    "random-stream": "Random / stream",
    "random-resident": "Random / resident",
    "compare-random": "Random / GPU shuffle",
    "bc-four": "BC / 4 seats",
    "bc-curriculum": "BC / solo",
    "bc-one": "BC / 3 Bots",
    "handover": "BC / R11 then R1",
    "two-frozen": "BC / 2 frozen",
    "one-frozen": "BC / 3 frozen",
}


def records(name):
    return [json.loads(line) for line in (RAW / name).read_bytes().splitlines()]


def table(name, rows):
    with (ROOT / name).open("w", encoding="utf-8", newline="") as f:
        out = csv.DictWriter(f, fieldnames=rows[0])
        out.writeheader()
        out.writerows(rows)


def main():
    matplotlib.rcParams.update(
        {
            "svg.hashsalt": "stronghold-v4",
            "svg.fonttype": "none",
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    updates, summary, bc = [], [], []
    for key in RUNS:
        logs = records(key + ".jsonl")
        first = logs[0]["cycle_started_unix"]
        for x in logs:
            updates.append(
                dict(
                    run=key,
                    update=x["update"],
                    decisions=x["total_learner_decisions"],
                    wall_s=x["cycle_started_unix"] - first + x["elapsed_s"],
                    survival=x["survival"],
                    unconditional_share=x["unconditional_share"],
                    stage=x["stage"],
                )
            )
        samples = sum(x["optimizer_samples"] for x in logs)
        decisions = sum(x["learner_decisions"] for x in logs)
        effective = sum(x["nonforced_decisions"] for x in logs)
        matches = [m for x in logs for m in x["matches"]]
        seconds = sum(x["elapsed_s"] for x in logs)
        reached = (
            sum(m["boss_round_reached"] for m in matches)
            if all("boss_round_reached" in m for m in matches)
            else None
        )
        means = {
            field: sum(len(x["matches"]) * x[field] for x in logs) / len(matches)
            for field in ("survival", "boss_arrival", "unconditional_share")
        }

        summary.append(
            dict(
                run=key,
                games=len(matches),
                raw=decisions,
                nonforced=effective,
                optimizer_samples=samples,
                training_s=seconds,
                rollout_s=sum(x["rollout_s"] for x in logs),
                update_s=sum(x["update_s"] for x in logs),
                checkpoint_s=sum(x["checkpoint_s"] for x in logs),
                raw_per_s=decisions / seconds,
                nonforced_per_s=effective / seconds,
                optimizer_samples_per_s=samples / seconds,
                games_per_s=len(matches) / seconds,
                boss_games=reached,
                boss_games_per_s=None if reached is None else reached / seconds,
                survival=means["survival"],
                personal_boss_reach=means["boss_arrival"],
                r2_coverage=means["survival"],
                unconditional_share=means["unconditional_share"],
            )
        )
    elapsed = 0
    epochs = []
    for line in (RAW / "bc-training.log").read_text(encoding="utf-8").splitlines():
        if line.startswith("{"):
            epochs.append(json.loads(line)["validation_by_source"]["bot"])
        if match := re.search(r"tr=([\d.]+).*\(([\d.]+)s\)", line):
            elapsed += float(match[2])
            bc.append(
                dict(
                    epoch=len(bc) + 1,
                    epoch_wall_s_rounded=elapsed,
                    train_loss=float(match[1]),
                    **epochs[-1],
                )
            )
    table("training.csv", summary)
    table("learning.csv", updates)
    table("bc-learning.csv", bc)
    level = records("level-b.json")[0]
    table("round-latency.csv", [dict(stage=k, **v) for k, v in level["by_decision_round"].items()])
    panel = records("bot-phases.json")[0]["repeats"]
    stage_rates = []
    for stage, first in panel[0]["by_stage"].items():
        observations = [run["by_stage"][stage] for run in panel]
        for key in ("fields", "ticks", "previews", "max_units"):
            if any(v[key] != first[key] for v in observations):
                raise ValueError(f"Different fixed workload in {stage}: {key}")
        seconds = median(v["step_ns"] / 1e9 for v in observations)
        stage_rates.append(
            dict(
                stage=stage,
                fields=first["fields"],
                previews=first["previews"],
                ticks=first["ticks"],
                max_units=first["max_units"],
                median_step_s=seconds,
                ticks_per_step_s=first["ticks"] / seconds,
            )
        )
    table("battle-phases.csv", stage_rates)
    reasons = Counter()
    for part in ("data", "test"):
        for m in records("teacher-" + part + "-matches.jsonl"):
            for method, counts in m["coverage"].items():
                for reason, n in counts.items():
                    reasons[method, reason] += n
    table(
        "teacher-coverage.csv",
        [dict(method=m, reason=r, calls=n) for (m, r), n in sorted(reasons.items())],
    )
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.3), layout="constrained")
    fixed = records("learner-fixed.json")[0]
    colors = ["#006d77", "#bb6229"]
    for i, k in enumerate(("stream", "resident")):
        y = [v["seconds"] for v in fixed["trials"] if v["pair"] and v["backend"] == k]
        axes[0].scatter(range(1, len(y) + 1), y, label=k, color=colors[i])
    axes[0].set(xlabel="Paired repeat", ylabel="PPO update (s)", title="Fixed rollout")
    axes[0].legend()
    boss = records("gpu-boss.json")[0]
    names = ["Rust CPU", "CUDA resident", "CUDA + I/O"]
    times = [
        median(boss[k]) * 1000
        for k in ("cpu_rust_single_s", "gpu_resident_wall_s", "gpu_with_io_wall_s")
    ]
    axes[1].barh(names, times, color=[colors[0], colors[1], colors[1]])
    axes[1].set(xlabel="Median wall time (ms)", title="98,304 ordered Boss hits")
    stages = [(k, v) for k, v in level["by_decision_round"].items() if v["decisions"]]
    for p, c in [(50, colors[0]), (99, colors[1])]:
        axes[2].plot(
            [k for k, v in stages],
            [v[f"p{p}_ms"] for k, v in stages],
            marker="o",
            label=f"P{p}",
            color=c,
        )
    axes[2].set(yscale="log", ylabel="Node step (ms, log scale)", title="BC vs three native Bots")
    axes[2].tick_params(axis="x", labelrotation=25)
    axes[2].legend()
    fig.savefig(ROOT / "performance.svg", metadata={"Date": None})
    plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), layout="constrained")
    for k, label, c in [("train_loss", "Train", colors[0]), ("loss", "Validation", colors[1])]:
        axes[0].plot([x["epoch"] for x in bc], [x[k] for x in bc], marker="o", label=label, color=c)
    axes[0].set(xlabel="BC epoch", ylabel="Loss", title="Whole-match split", xticks=[1, 2, 3, 4])
    axes[0].legend()
    for ax, x_axis, x_label in [
        (axes[1], "decisions", "Cumulative decisions"),
        (axes[2], "wall_s", "Wall time (s)"),
    ]:
        for key, style in [
            ("bc-curriculum", "o-"),
            ("bc-one", "s-"),
            ("handover", "^-"),
            ("bc-four", "x--"),
        ]:
            pts = [v for v in updates if v["run"] == key]
            ax.plot([v[x_axis] for v in pts], [v["survival"] for v in pts], style, label=RUNS[key])
        ax.set(
            xlabel=x_label,
            ylabel="Learner seat survival",
            ylim=(-0.06, 1.06),
            title="Two matches per update",
        )
    axes[2].legend(fontsize=8, loc="best")
    fig.savefig(ROOT / "learning.svg", metadata={"Date": None})
    plt.close(fig)
    for name in ("learning.svg", "performance.svg"):
        svg = ROOT / name
        lines = svg.read_text(encoding="utf-8").splitlines()
        svg.write_text(
            "\n".join(line.rstrip() for line in lines) + "\n", encoding="utf-8", newline="\n"
        )


if __name__ == "__main__":
    main()
