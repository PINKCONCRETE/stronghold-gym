"""Create comparable per-trial tables and plots from completed local V4 receipts."""

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
from statistics import median

import matplotlib.pyplot as plt

from ash_rl.competitive_eval import compare
from ash_rl.competitive_rollout import Game
from ash_rl.personal_outcome import PersonalOutcome


def lines(path):
    return [json.loads(s) for s in path.read_bytes().splitlines()]


def table(path, rows):
    with path.open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def save_svg(fig, path):
    with io.StringIO() as buffer:
        fig.savefig(buffer, format="svg", metadata={"Date": None})
        lines = buffer.getvalue().splitlines()
    path.write_text(
        "\n".join(line.rstrip() for line in lines) + "\n", encoding="utf8", newline="\n"
    )
    plt.close(fig)


def demonstrations(run, out):
    manifest, coverage = [], []
    for name in ("train", "test", "extended", "commands"):
        base = run / name
        metadata = json.loads((base / "meta.json").read_bytes())
        (out / (name + "-meta.json")).write_text(json.dumps(metadata, indent=2), encoding="utf8")
        for r in lines(base / "matches.jsonl"):
            coverage.append(
                dict(
                    shard=name,
                    seed=r["seed"],
                    labels=r["count"],
                    round=r["settlement"]["roundsPassed"],
                    victory=r["settlement"]["victory"],
                    rng=r["rng"],
                    coverage=r["coverage"],
                )
            )
        for path in sorted(base.iterdir()):
            if path.is_file():
                with path.open("rb") as stream:
                    manifest.append(
                        dict(
                            path=path.relative_to(run).as_posix(),
                            bytes=path.stat().st_size,
                            sha256=hashlib.file_digest(stream, "sha256").hexdigest(),
                        )
                    )
    for path in [
        run / "model/v4_bc_best.pt",
        run / "command-model/v4_bc_best.pt",
        *sorted((run / "curricula").glob("*/latest.pt")),
    ]:
        with path.open("rb") as stream:
            manifest.append(
                dict(
                    path=path.relative_to(run).as_posix(),
                    bytes=path.stat().st_size,
                    sha256=hashlib.file_digest(stream, "sha256").hexdigest(),
                )
            )
    table(out / "files.csv", manifest)
    with (out / "teacher.jsonl").open("w", encoding="utf8") as f:
        for r in coverage:
            f.write(json.dumps(r) + "\n")
    paired = []
    for before, after in zip(
        lines(run / "extended/matches.jsonl"), lines(run / "commands/matches.jsonl"), strict=True
    ):
        if any(before[k] != after[k] for k in ("seed", "rng", "settlement")):
            raise ValueError("Command teacher changed the frozen match")
        paired.append(
            dict(
                seed=after["seed"],
                frozen_labels=before["count"],
                command_labels=after["count"],
                frozen_commands=before["coverage"].get("g.command", {}).get("labeled", 0),
                accepted_commands=after["coverage"].get("g.command", {}).get("labeled", 0),
            )
        )
    table(out / "command-pairs.csv", paired)


def throughput(run, out):
    rows = []
    comparisons = {}
    for name in ("e2e", "e2e-r13"):
        samples = lines(run / name / "results.jsonl")
        pairs = sorted({s["pair"] for s in samples})
        ratios = []
        for pair in pairs:
            totals = {}
            for arm in ("eager", "graph"):
                series = [s for s in samples if s["pair"] == pair and s["arm"] == arm]
                raw = lines(run / name / f"{pair}-{arm}" / "metrics.jsonl")
                if [s["tape_sha256"] for s in series] != [s["tape_sha256"] for s in raw]:
                    raise ValueError("Truncated benchmark")
                for span in ("all", "warm"):
                    selected = raw if span == "all" else raw[1:]
                    elapsed = sum(s["elapsed_s"] for s in selected)
                    games = sum(len(s["matches"]) for s in selected)
                    effective = sum(s["nonforced_decisions"] for s in selected)
                    samples_used = sum(s["optimizer_samples"] for s in selected)
                    boss = sum(s["boss_reaching_games"] for s in selected)
                    totals[arm, span] = elapsed
                    rows.append(
                        dict(
                            panel=name,
                            pair=pair,
                            arm=arm,
                            span=span,
                            games=games,
                            games_s=games / elapsed,
                            nonforced_s=effective / elapsed,
                            raw_decisions_s=sum(s["learner_decisions"] for s in selected) / elapsed,
                            optimizer_samples_s=samples_used / elapsed,
                            boss_games_s=boss / elapsed,
                            reward_coverage=sum(
                                s["r2_reward_coverage"] * len(s["matches"]) for s in selected
                            )
                            / games,
                            wall_s=elapsed,
                            rollout_s=sum(s["rollout_s"] for s in selected),
                            update_s=sum(s["update_s"] for s in selected),
                            checkpoint_s=sum(s["checkpoint_s"] for s in selected),
                        )
                    )
            ratios.append([totals["eager", s] / totals["graph", s] for s in ("all", "warm")])
        comparisons[name] = {s: median(r[i] for r in ratios) for i, s in enumerate(("all", "warm"))}
    table(out / "throughput.csv", rows)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), layout="constrained")
    for ax, name in zip(axes, comparisons, strict=True):
        for r in rows:
            if r["panel"] == name and r["span"] == "all" and r["arm"] == "eager":
                other = next(
                    s
                    for s in rows
                    if s["panel"] == name
                    and s["pair"] == r["pair"]
                    and s["span"] == "all"
                    and s["arm"] == "graph"
                )
                ax.plot(
                    ["Eager", "Graph"],
                    [r["nonforced_s"], other["nonforced_s"]],
                    marker="o",
                    label=f"Pair {r['pair'] + 1}",
                )
        ax.set(
            title={"e2e": "R1 self-play", "e2e-r13": "R13 handover, 1 seat"}[name],
            ylabel="Nonforced learner decisions / s",
        )
        ax.legend(fontsize=8)
    save_svg(fig, out / "throughput.svg")
    return comparisons


def resources(run, out):
    rows = []
    for name in ("e2e", "e2e-r13"):
        for path in sorted((run / name).glob("*-cpu.jsonl")):
            tick = lines(path)
            if len(tick) < 2:
                raise ValueError(f"Insufficient process-tree samples in {path}")
            elapsed = tick[-1]["unix"] - tick[0]["unix"]
            pair, arm, _ = path.stem.split("-")
            row = dict(
                panel=name,
                pair=pair,
                arm=arm,
                host_samples=len(tick),
                host_s=elapsed,
                rss_peak_mib=max(r["rss_bytes"] for r in tick) / 2**20,
                sampled_cpu_cores=(tick[-1]["observed_cpu_s"] - tick[0]["observed_cpu_s"])
                / elapsed,
                gpu_samples=0,
                gpu_median_percent=None,
                device_peak_mib=None,
            )
            gpu = path.with_name(f"{pair}-{arm}-gpu.csv")
            if gpu.exists():
                with gpu.open(encoding="utf8") as stream:
                    samples = list(csv.DictReader(stream, skipinitialspace=True))
                util = [
                    float(r["utilization.gpu [%]"])
                    for r in samples
                    if r["utilization.gpu [%]"].isdigit()
                ]
                mem = [
                    float(r["memory.used [MiB]"])
                    for r in samples
                    if r["memory.used [MiB]"].isdigit()
                ]
                row.update(
                    gpu_samples=len(samples),
                    gpu_median_percent=median(util) if util else None,
                    device_peak_mib=max(mem, default=None),
                )
            rows.append(row)
    if rows:
        table(out / "resources.csv", rows)


def heldout(run, out):
    panel = run / "curricula"
    panels = {}
    rows = []
    train = []
    for name in ("bc", "solo", "r1", "r11", "r13", "two", "four"):
        evaluation = panel / f"eval-{name}"
        stats = json.loads((evaluation / "report.json").read_bytes())["candidate"]
        games = []
        for r in lines(evaluation / "candidate.jsonl"):
            games.append(
                Game(
                    seed=r["seed"],
                    learner_seats=(r["learner_seat"],),
                    outcomes=[PersonalOutcome(**s) for s in r["seats"]],
                    victory=r["victory"],
                )
            )
        panels[name] = games
        rows.append(
            dict(
                name=name,
                **{
                    k: stats[k]
                    for k in (
                        "games",
                        "survival",
                        "boss_reach",
                        "unconditional_share",
                        "positive_share_rate",
                        "team_win",
                        "sha256",
                    )
                },
            )
        )
        if name != "bc":
            wall = 0.0
            for r in lines(panel / name / "metrics.jsonl"):
                wall += r["elapsed_s"]
                train.append(
                    dict(
                        name=name,
                        wall_s=wall,
                        **{
                            k: r[k]
                            for k in (
                                "update",
                                "stage",
                                "total_learner_decisions",
                                "total_optimizer_samples",
                                "survival",
                                "boss_arrival",
                                "unconditional_share",
                                "positive_share_rate",
                                "r2_reward_coverage",
                            )
                        },
                    )
                )
    paired = {
        name: {ref: compare(games, panels[ref], 0) for ref in ("bc", "r1") if ref != name}
        for name, games in panels.items()
    }
    table(out / "heldout.csv", rows)
    table(out / "learning.csv", train)
    fig, (a, steps, b) = plt.subplots(1, 3, figsize=(12.5, 3.6), layout="constrained")
    for name in panels:
        group = [r for r in train if r["name"] == name]
        if group:
            a.plot(
                [r["wall_s"] for r in group],
                [r["unconditional_share"] for r in group],
                marker=".",
                label=name,
            )
            steps.plot(
                [r["total_learner_decisions"] for r in group],
                [r["unconditional_share"] for r in group],
                marker=".",
            )
    a.set(
        xlabel="Training wall time (s)",
        ylabel="Mean personal competitive share",
        title="Training batches (2 games/update)",
        ylim=(-0.03, 1.03),
    )
    a.legend(fontsize=7, ncols=2)
    steps.set(
        xlabel="Cumulative raw learner decisions", title="Same training batches", ylim=(-0.03, 1.03)
    )
    b.bar([r["name"] for r in rows], [r["unconditional_share"] for r in rows], color="#367588")
    b.set(
        title=f"Independent R1 panel ({rows[0]['games']} games/model)",
        ylabel="Mean personal competitive share",
        ylim=(0, 1),
    )
    save_svg(fig, out / "learning.svg")
    return paired


def panel(run, out):
    rows = [r for r in lines(run / "panel-v2" / "results.jsonl") if not r["warmup"]]
    phases = []
    for r in rows:
        for stage, v in r["phases"].items():
            phases.append(dict(arm=r["arm"], trial=r["trial"], stage=stage, **v))
    table(out / "fields.csv", phases)
    fig, ax = plt.subplots(figsize=(7.5, 3.5), layout="constrained")
    keys = ["early", "mid", "late", "boss", "hidden_boss", "equipped_skill"]
    for i, arm in enumerate(("node", "hybrid")):
        ys = [
            median(x["step_ms"] for x in phases if x["arm"] == arm and x["stage"] == k) / 1000
            for k in keys
        ]
        ax.bar([j + 0.18 * (2 * i - 1) for j in range(len(keys))], ys, 0.35, label=arm)
    ax.set(
        xticks=range(len(keys)),
        xticklabels=["R1–5", "R6–10", "R11–13", "Boss", "Hidden", "Equipped¹"],
        ylabel="Time in battle steps (s)",
        title="Same full R15 Bot match, median across trials",
    )
    ax.legend()
    fig.text(0.98, 0.001, "¹ Overlaps round groups", ha="right", fontsize=8)
    save_svg(fig, out / "panel.svg")
    trials = sorted({r["trial"] for r in rows})
    pairs = [
        [
            next(r["seconds"] for r in rows if r["arm"] == a and r["trial"] == t)
            for a in ("node", "hybrid")
        ]
        for t in trials
    ]
    return dict(
        node_s=median(p[0] for p in pairs),
        hybrid_s=median(p[1] for p in pairs),
        median_paired_speedup=median(n / h for n, h in pairs),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    plt.rcParams["svg.hashsalt"] = "stronghold-v4-local"
    args.out.mkdir(parents=True, exist_ok=True)
    demonstrations(args.run, args.out)
    resources(args.run, args.out)
    result = dict(
        matches=panel(args.run, args.out),
        throughput=throughput(args.run, args.out),
        comparisons=heldout(args.run, args.out),
    )
    (args.out / "summary.json").write_text(json.dumps(result, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
