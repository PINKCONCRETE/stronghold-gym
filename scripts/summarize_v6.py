"""Regenerate matched local throughput tables and the mixed-field scaling figure."""

import argparse
import csv
import itertools
import json
from pathlib import Path
from statistics import mean, median

import numpy as np


def records(path):
    return [json.loads(line) for line in path.read_text(encoding="utf8").splitlines() if line]


def table(out, name, rows):
    with (out / f"{name}.csv").open("w", newline="", encoding="utf8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def quantiles(times):
    return {f"p{q}_s": float(np.percentile(times, q)) for q in (50, 95, 99)}


def resident_table(raw, out, file, table_name):
    pool = []
    rate_at_16 = {}
    for row in records(raw / file):
        n = row["batch"]
        for backend, times in row["seconds"].items():
            speed = n / median(times)
            if n == 16:
                rate_at_16[backend] = speed
            pool.append(
                dict(
                    batch=n,
                    backend=backend,
                    repeats=len(times),
                    **quantiles(times),
                    battles_s=speed,
                    ticks_s=row["ticks"] / median(times),
                    relative_batch_efficiency=(speed / rate_at_16[backend]) / (n / 16),
                    checkpoint_bytes=row["checkpoint_bytes"],
                    cpu_import_ms=median(row["restore_ms"]),
                    cpu_export_ms=median(row["export_ms"]),
                    rss_bytes=row["rss_bytes"],
                    torch_allocated_bytes=row["gpu_allocated"],
                )
            )
    table(out, table_name, pool)
    return pool


def battle_tables(raw, out):
    pool = resident_table(raw, out, "resident.jsonl", "resident")
    local_pool = resident_table(raw, out, "resident-native.jsonl", "resident-native")
    homogeneous = []
    for row in records(raw / "cuda-final.jsonl"):
        if row["kind"] != "timing":
            continue
        for backend, times in row["seconds"].items():
            rate = row["batch"] / median(times)
            homogeneous.append(
                dict(
                    round=row["round"],
                    seed=row["seed"],
                    batch=row["batch"],
                    backend=backend,
                    repeats=len(times),
                    **quantiles(times),
                    battles_s=rate,
                    ticks_s=rate * row["ticks_per_battle"],
                    kernel_ms=median(row["kernel_ms"]) if backend == "cuda" else None,
                    nvrtc_s=row["compile_s"] if backend == "cuda" else None,
                )
            )
    table(out, "single-scenario", homogeneous)
    event = records(raw / "events.jsonl")
    rows = []
    for seed in sorted({x["seed"] for x in event}):
        for kind in ("bench", "bench-events"):
            group = [r for r in event if r["seed"] == seed and r["kind"] == kind]
            t = [r["seconds"] for r in group]
            rows.append(
                dict(
                    seed=seed,
                    kind=kind,
                    repeats=len(t),
                    **quantiles(t),
                    battles_s=group[0]["battles"] / median(t),
                    ticks_s=group[0]["ticks"] / median(t),
                )
            )
    table(out, "events", rows)
    fields = records(raw / "field-replay.jsonl")
    rows = []
    for panel, group in (
        ("R1–R5", [r for r in fields if r["round"] <= 5]),
        ("R6–R10", [r for r in fields if 6 <= r["round"] <= 10]),
        ("R11–R13", [r for r in fields if 11 <= r["round"] <= 13]),
        ("peak_entities", [max(fields, key=lambda r: r["peakEntities"])]),
        ("equipped_casts", [max(fields, key=lambda r: r["equippedCasts"])]),
    ):
        times = [r["ms"] / 1000 for r in group]
        rows.append(
            dict(
                panel=panel,
                fields=len(group),
                ticks=sum(r["ticks"] for r in group),
                total_step_s=sum(times),
                **quantiles(times),
                peak_entities=max(r["peakEntities"] for r in group),
                peak_summons=max(r["peakSummons"] for r in group),
                equipped_casts=sum(r["equippedCasts"] for r in group),
            )
        )
    table(out, "field-panels", rows)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(9.8, 4.4), sharey=True, layout="constrained")
    for ax, panel, title in zip(
        axes, (pool, local_pool), ("Portable Rust release", "Rust target-cpu=native"), strict=True
    ):
        for backend, color, label in (
            ("rust", "#095659", "Rust CPU, 6 threads"),
            ("cuda", "#b95119", "RTX 4060 Laptop"),
        ):
            pts = [r for r in panel if r["backend"] == backend]
            ax.plot(
                [r["batch"] for r in pts],
                [r["battles_s"] / 1000 for r in pts],
                marker="o",
                label=label,
                color=color,
                lw=2,
            )
        ax.set_xscale("log", base=2)
        ticks = [16, 64, 256, 1024, 4096]
        ax.set_xticks(ticks, labels=[str(t) for t in ticks])
        ax.set_xlabel("Independent fields per batch")
        ax.set_title(title, loc="left", fontsize=11)
        ax.grid(axis="y", alpha=0.22)
        for side in ("right", "top"):
            ax.spines[side].set_visible(False)
    axes[0].legend(frameon=False, loc="upper left")
    axes[0].set_ylabel("Thousand field completions / s")
    fig.suptitle("Four mixed early fields, tick 727 to settlement", weight="bold")
    fig.savefig(out / "mixed-fields.png", dpi=160)
    plt.close(fig)


def match_tables(raw, out):
    rows = []
    for file, scene in (
        (raw / "r13-baseline.jsonl", "R13 to Boss"),
        (raw / "hidden/results.jsonl", "R1 to Hidden Boss"),
    ):
        data = [r for r in records(file) if not r["warmup"]]
        for arm in dict.fromkeys(r["arm"] for r in data):
            samples = [r for r in data if r["arm"] == arm]
            times = [r["seconds"] for r in samples]
            sample = samples[0]
            if len({r.get("hash", r.get("wire_reward_sha256")) for r in samples}) != 1:
                raise ValueError(f"Inconsistent match in {file}")
            rows.append(
                dict(
                    scene=scene,
                    arm=arm,
                    repeats=len(samples),
                    **quantiles(times),
                    games_s=1 / median(times),
                    labels=sample.get("labels"),
                    actions=sample.get("decisions"),
                    nonforced=sample.get("nonforced"),
                    max_tree_rss_kib=max(r.get("peak_rss_kib", 0) for r in samples) or None,
                    digest=sample.get("hash", sample.get("wire_reward_sha256")),
                )
            )
    table(out, "matches", rows)
    rows = []
    data = [r for r in records(raw / "builds.jsonl") if not r["warmup"]]
    for seed, arm in dict.fromkeys((r["seed"], r["arm"]) for r in data):
        samples = [r for r in data if (r["seed"], r["arm"]) == (seed, arm)]
        times = [r["seconds"] for r in samples]
        rows.append(
            dict(
                seed=seed,
                arm=arm,
                repeats=len(samples),
                **quantiles(times),
                battles_s=samples[0]["battles"] / median(times),
                ticks_s=samples[0]["ticks"] / median(times),
            )
        )
    table(out, "builds", rows)


def training_tables(raw, out):
    jobs = []
    stats = []
    for panel in (
        "r13-ppo",
        "early-ppo",
        "deterministic-r13",
        "deterministic-early",
        "confirm-r13",
        "confirm-early",
    ):
        if not (raw / panel / "weights.json").is_file():
            continue
        folder = raw / panel
        walls = {(x["pair"], x["arm"]): x["process_s"] for x in records(folder / "results.jsonl")}
        for f in sorted(folder.glob("*-metrics.jsonl")):
            pair, arm, _ = f.stem.split("-")
            rows = records(f)
            sec = sum(r["elapsed_s"] for r in rows)
            wall = walls.get((int(pair), arm))
            cpu = records(folder / f"{pair}-{arm}-cpu.jsonl")
            with (folder / f"{pair}-{arm}-gpu.csv").open() as fh:
                samples = list(csv.reader(fh))[1:]
            nf = sum(r["nonforced_decisions"] for r in rows)
            decisions = sum(r["learner_decisions"] for r in rows)
            games = sum(len(r["matches"]) for r in rows)
            opt = sum(r["optimizer_samples"] for r in rows)
            update = sum(r["update_s"] for r in rows)
            cpu_span = cpu[-1]["unix"] - cpu[0]["unix"]
            jobs.append(
                dict(
                    panel=panel,
                    pair=int(pair),
                    arm=arm,
                    updates=len(rows),
                    games=games,
                    raw_decisions=decisions,
                    nonforced=nf,
                    optimizer_samples=opt,
                    cycle_s=sec,
                    process_s=wall,
                    rollout_s=sum(r["rollout_s"] for r in rows),
                    update_s=update,
                    checkpoint_s=sum(r["checkpoint_s"] for r in rows),
                    cycle_games_s=games / sec,
                    cycle_raw_s=decisions / sec,
                    cycle_nonforced_s=nf / sec,
                    cycle_optimizer_s=opt / sec,
                    update_optimizer_s=opt / update,
                    process_nonforced_s=nf / wall if wall else None,
                    process_games_s=games / wall if wall else None,
                    process_raw_s=decisions / wall if wall else None,
                    process_optimizer_s=opt / wall if wall else None,
                    max_cpu_sample_gap_s=max(
                        b["unix"] - a["unix"] for a, b in itertools.pairwise(cpu)
                    ),
                    cpu_pct_six_logical=100
                    * (cpu[-1]["observed_cpu_s"] - cpu[0]["observed_cpu_s"])
                    / cpu_span
                    / 6,
                    gpu_mean_pct=mean(float(r[1]) for r in samples),
                    peak_tree_rss_mib=max(r["rss_bytes"] for r in cpu) / 2**20,
                    peak_device_mib=max(float(r[2]) for r in samples),
                )
            )
        for arm in ("v5", "packed"):
            subset = [r for r in jobs if r["panel"] == panel and r["arm"] == arm]
            for key in (
                "cycle_s",
                "rollout_s",
                "update_s",
                "checkpoint_s",
                "process_s",
                "cycle_nonforced_s",
                "process_nonforced_s",
                "cycle_raw_s",
                "cycle_games_s",
                "cycle_optimizer_s",
                "update_optimizer_s",
                "process_games_s",
                "process_raw_s",
                "process_optimizer_s",
                "cpu_pct_six_logical",
                "gpu_mean_pct",
                "peak_tree_rss_mib",
                "peak_device_mib",
            ):
                values = [r[key] for r in subset if r[key] is not None]
                stats.append(
                    dict(
                        panel=panel,
                        arm=arm,
                        metric=key,
                        n=len(values),
                        p50=median(values),
                        p95=np.percentile(values, 95),
                        p99=np.percentile(values, 99),
                    )
                )
    table(out, "ppo-jobs", jobs)
    table(out, "ppo-summary", stats)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("raw", type=Path)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    battle_tables(a.raw, a.out)
    match_tables(a.raw, a.out)
    training_tables(a.raw, a.out)
