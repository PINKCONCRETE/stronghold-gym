"""Rebuild B20Z CSV tables and figures from archived benchmark measurements."""

import argparse
import csv
import gzip
import json
from collections import Counter
from itertools import groupby, pairwise
from pathlib import Path
from statistics import mean, median

import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib import pyplot as plt

matplotlib.rcParams["svg.hashsalt"] = "stronghold-b20z-v3"


def rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def table(path, records):
    if records:
        with path.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=records[0])
            w.writeheader()
            w.writerows(records)


def save_svg(fig, path):
    fig.savefig(path, metadata={"Date": None})
    lines = path.read_text(encoding="utf-8").splitlines()
    path.write_text("".join(line.rstrip() + "\n" for line in lines), encoding="utf-8", newline="\n")
    plt.close(fig)


def ppo(raw):
    records = []
    for path in sorted(raw.glob("*/*/train/metrics.jsonl")):
        run = path.parents[1]
        meta = json.loads((run / "command.json").read_text())
        argv = meta["argv"]

        def arg(name, default=None, argv=argv):
            return argv[argv.index(name) + 1] if name in argv else default

        updates = rows(path)
        if len(updates) != int(arg("--max-updates")):
            continue
        logs = updates[1:]

        def total(key, logs=logs):
            return sum(r[key] for r in logs)

        samples = rows(run / "resources.jsonl")
        if not samples:
            continue
        window = "process (includes startup and warmup)"
        cpu_seconds = cpu_interval = 0.0
        if "cycle_started_unix" in logs[0]:
            window = "measured update intervals"
            if "--reuse-workers" in argv:
                for update in logs:
                    start = update["cycle_started_unix"]
                    end = start + update["elapsed_s"]
                    interval = [s for s in samples if start <= s["wall"] <= end]
                    if len(interval) >= 2 and all(
                        b["live_cpu_s"] >= a["live_cpu_s"] for a, b in pairwise(interval)
                    ):
                        cpu_seconds += interval[-1]["live_cpu_s"] - interval[0]["live_cpu_s"]
                        cpu_interval += interval[-1]["t"] - interval[0]["t"]
            samples = [
                s
                for s in samples
                if any(
                    r["cycle_started_unix"] <= s["wall"] <= r["cycle_started_unix"] + r["elapsed_s"]
                    for r in logs
                )
            ]
        seconds = total("elapsed_s")
        n = int(arg("--learner-seats", 1))
        seats = [s for r in logs for match in r["matches"] for s in match["seats"][:n]]
        games = sum(len(r["matches"]) for r in logs)
        spec = json.loads((run / "stdout.log").read_text(encoding="utf-8").splitlines()[0])
        records.append(
            dict(
                run=run.relative_to(raw).as_posix(),
                model=arg("--model"),
                parameters=spec["parameters"],
                gpu=meta["gpu"],
                gpu_count=1,
                games_per_update=int(arg("--games-per-update")),
                workers=int(arg("--env-workers", arg("--games-per-update"))),
                learner_seats=n,
                minibatch=int(arg("--minibatch")),
                epochs=int(arg("--epochs")),
                omp=meta["omp"],
                precision="bf16" if "--bf16" in argv else "fp32",
                seed=int(arg("--seed")),
                updates=len(logs),
                games=games,
                seconds=seconds,
                raw_decisions=total("learner_decisions"),
                effective_decisions=total("nonforced_decisions"),
                optimizer_samples=total("optimizer_samples"),
                env_controlled_s=total("env_decisions") / seconds,
                raw_s=total("learner_decisions") / seconds,
                effective_s=total("nonforced_decisions") / seconds,
                optimizer_s=total("optimizer_samples") / seconds,
                games_s=games / seconds,
                rollout_s=total("rollout_s"),
                ppo_s=total("update_s"),
                checkpoint_s=total("checkpoint_s") if "checkpoint_s" in logs[0] else None,
                residual_s=seconds - total("rollout_s") - total("update_s"),
                cycle_p50_s=median(r["elapsed_s"] for r in logs),
                cycle_p95_s=np.quantile([r["elapsed_s"] for r in logs], 0.95),
                gpu_pct=mean(s["gpu_pct"] for s in samples) if samples else None,
                peak_gpu_mib=max((s["gpu_mib"] for s in samples), default=None),
                mean_busy_cpu_cores=cpu_seconds / cpu_interval if cpu_interval else None,
                tree_peak_rss_gib=max((s["rss"] / 2**30 for s in samples), default=None),
                resource_window=window,
                survival=mean(s["alive"] for s in seats),
                boss_arrival=mean(s["reached_boss"] for s in seats),
                unconditional_share=mean(
                    s["damage"] / s["total_damage"]
                    if s["alive"] and s["reached_boss"] and s["total_damage"]
                    else 0
                    for s in seats
                ),
                kl=mean(r["approx_kl"] for r in logs),
            )
        )
    return records


def rust(raw):
    result = []
    for path in sorted(raw.glob("rust/t*-b*.jsonl")):
        data = [r for r in rows(path) if not r["warmup"]]
        t, b = data[0]["threads"], data[0]["batch"]
        times = [r["compute_s"] for r in data]
        result.append(
            dict(
                threads=t,
                batch=b,
                repeats=len(data),
                battles_s=b / median(times),
                ticks_s=data[0]["ticks"] / median(times),
                p50_ms=1000 * median(times),
                p95_ms=1000 * np.quantile(times, 0.95),
                transfer_p50_ms=1000 * median(r["read_s"] for r in data),
                fork_p50_ms=1000 * median(r["fork_s"] for r in data),
                restore_p50_ms=1000 * median(r["restore_s"] for r in data),
                rss_mib=max(r["rss_kib"] for r in data) / 1024,
            )
        )
    serial = {r["batch"]: r["battles_s"] for r in result if r["threads"] == 1}
    for r in result:
        r["speedup"] = r["battles_s"] / serial[r["batch"]]
        r["efficiency"] = r["speedup"] / r["threads"]
    return result


def gpu(raw):
    data = [r for p in raw.glob("inference/*.jsonl") for r in rows(p) if not r["warmup"]]

    def key(r):
        return r["model"], r["backend"], r["precision"], r["batch"]

    result = []
    for (m, be, prec, b), items in groupby(sorted(data, key=key), key=key):
        batch = list(items)
        times = [r["full_s"] for r in batch]
        result.append(
            dict(
                model=m,
                backend=be,
                precision=prec,
                batch=b,
                samples=len(times),
                full_p50_ms=1000 * median(times),
                full_p95_ms=1000 * np.quantile(times, 0.95),
                forward_stream_ms=median(r["device_forward_ms"] for r in batch),
                forward_stream_p95_ms=np.quantile([r["device_forward_ms"] for r in batch], 0.95),
                decisions_s=b / median(times),
                peak_mib=max(r["peak_bytes"] for r in batch) / 2**20,
                max_logp_delta=max(r["max_logp_delta"] for r in batch),
            )
        )
    return result


def traces(raw, out):
    stats, rounds = [], []
    for p in sorted(raw.glob("profile/*.json.gz")):
        with gzip.open(p, "rt") as stream:
            events = json.load(stream)["traceEvents"]
        cycles = sorted((e for e in events if e["name"] == "rollout"), key=lambda e: e["ts"])
        e = cycles[-1]
        sub = [v for v in events if e["ts"] <= v["ts"] < e["ts"] + e["dur"]]
        steps = [v for v in sub if v["name"] == "step"]
        lanes = sorted({v["tid"] for v in steps})
        fig, ax = plt.subplots(figsize=(9, 3.2))
        for idx, tid in enumerate(lanes):
            ax.broken_barh(
                [
                    ((v["ts"] - e["ts"]) / 1e6, v["dur"] / 1e6)
                    for v in sub
                    if v["tid"] == tid and v["name"] in ("step", "reset")
                ],
                (idx - 0.35, 0.7),
                color="#367986",
            )
        forwards = [v for v in sub if v["pid"] == "CUDA" and v["args"]["eval"]]
        ax.broken_barh(
            [((v["ts"] - e["ts"]) / 1e6, v["dur"] / 1e6) for v in forwards],
            (len(lanes) - 0.35, 0.7),
            color="#a73d26",
        )
        ax.set(
            yticks=range(len(lanes) + 1),
            yticklabels=[f"Node RPC {i + 1}" for i in range(len(lanes))] + ["GPU forward"],
            xlabel="Seconds since rollout start",
            title=f"Exact rollout, update 2 ({p.name.split('.')[0]})",
        )
        fig.tight_layout()
        save_svg(fig, out / f"timeline-{p.name.split('.')[0]}.svg")

        def wall_union(items, horizon=e["ts"] + e["dur"]):
            end = 0
            covered = 0
            for v in sorted(items, key=lambda v: v["ts"]):
                stop = min(horizon, v["ts"] + v["dur"])
                covered += max(0, stop - max(end, v["ts"]))
                end = max(end, stop)
            return covered / 1e6

        vals = [v["args"]["batch"] for v in forwards]

        def byname(name, sub=sub):
            return [v for v in sub if v["name"] == name]

        stats.append(
            dict(
                profile=p.name,
                matches=len(e["args"]["seeds"]),
                rollout_s=e["dur"] / 1e6,
                inference_batches=len(vals),
                min_batch=min(vals),
                median_batch=median(vals),
                max_batch=max(vals),
                underfull_fraction=mean(n < max(vals) for n in vals),
                forward_gpu_span_s=wall_union(forwards),
                reset_union_s=wall_union(byname("reset")),
                close_union_s=wall_union(byname("close")),
                decode_union_s=wall_union(byname("decode")),
                step_union_s=wall_union(steps),
                future_result_union_s=wall_union(byname("future_result"))
                if byname("future_result")
                else None,
                to_cpu_union_s=wall_union(byname("to_cpu")) if byname("to_cpu") else None,
                terminal_step_max_s=max(v["dur"] for v in steps if v["args"]["ended"]) / 1e6,
            )
        )
        for rnd, cells in groupby(
            sorted(steps, key=lambda v: v["args"]["round"]), key=lambda v: v["args"]["round"]
        ):
            cuts = [v["dur"] / 1000 for v in cells]
            rounds.append(
                dict(
                    profile=p.name,
                    result_round=rnd,
                    decisions=len(cuts),
                    sum_rpc_ms=sum(cuts),
                    p50_ms=median(cuts),
                    p95_ms=np.quantile(cuts, 0.95),
                )
            )
    table(out / "rollout-profile.csv", stats)
    table(out / "round-latency.csv", rounds)


def node_samples(raw, out):
    totals = Counter()
    for p in raw.glob("profile/js/*.cpuprofile*"):
        with gzip.open(p, "rt") if p.suffix == ".gz" else p.open(encoding="utf-8") as f:
            data = json.load(f)
        nodes = {n["id"]: n["callFrame"] for n in data["nodes"]}
        for sample, dt in zip(data["samples"], data["timeDeltas"], strict=True):
            frame = nodes[sample]
            url = frame["url"].split("/stronghold-protocol/")[-1].split("/gym/")[-1]
            totals[url, frame["functionName"]] += dt
    table(
        out / "node-cpu.csv",
        [
            dict(module=k[0], function=k[1], sampled_ms=v / 1000, pct=100 * v / totals.total())
            for k, v in totals.most_common()
        ],
    )


def charts(ppo_rows, rust_rows, gpu_rows, out):
    fig, axs = plt.subplots(2, 2, figsize=(11, 7))
    for variant in ("original", "reuse", "ready"):
        rs = sorted(
            (
                r
                for r in ppo_rows
                if r["run"].startswith("ab/") and r["run"].endswith("-" + variant)
            ),
            key=lambda r: r["workers"],
        )
        axs[0, 0].plot(
            [r["workers"] for r in rs], [r["effective_s"] for r in rs], "o-", label=variant
        )
    axs[0, 0].set(
        xlabel="Concurrent games",
        ylabel="Effective learner decisions/s",
        title="Small, four seats, FP32",
    )
    for b in (32, 512, 4096, 16384):
        rs = sorted((r for r in rust_rows if r["batch"] == b), key=lambda r: r["threads"])
        axs[0, 1].plot(
            [r["threads"] for r in rs], [100 * r["efficiency"] for r in rs], "o-", label=f"B={b}"
        )
    axs[0, 1].set(
        xlabel="Rayon threads", ylabel="Parallel efficiency (%)", title="Fixed Rust battles"
    )
    for precision in ("fp32", "tf32", "bf16", "fp16"):
        rs = [
            r
            for r in gpu_rows
            if r["model"] == "small_4m" and r["precision"] == precision and r["backend"] == "eager"
        ]
        axs[1, 0].plot(
            [r["batch"] for r in rs], [r["full_p95_ms"] for r in rs], "o-", label=precision
        )
    axs[1, 0].set(
        xscale="log",
        yscale="log",
        xlabel="Batch size",
        ylabel="End-to-end P95 (ms)",
        title="Sampled policy latency",
    )
    for variant in ("original", "reuse", "ready"):
        rs = sorted(
            (
                r
                for r in ppo_rows
                if r["run"].startswith("ab/") and r["run"].endswith("-" + variant)
            ),
            key=lambda r: r["workers"],
        )
        axs[1, 1].plot([r["workers"] for r in rs], [r["gpu_pct"] for r in rs], "o-", label=variant)
    axs[1, 1].set(
        xlabel="Concurrent games",
        ylabel="Mean GPU utilization (%)",
        title="Process-lifetime GPU samples",
    )
    for ax in axs.flat:
        ax.legend(fontsize=8)
        ax.grid(alpha=0.2)
    fig.tight_layout()
    save_svg(fig, out / "performance.svg")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path, default=Path("research/b200"), nargs="?")
    args = p.parse_args()
    raw = args.directory / "raw"
    out = args.directory / "summary"
    out.mkdir(exist_ok=True, parents=True)
    ppo_rows, rust_rows, gpu_rows = ppo(raw), rust(raw), gpu(raw)
    for name, data in (("ppo", ppo_rows), ("rust", rust_rows), ("inference", gpu_rows)):
        table(out / (name + ".csv"), data)
    traces(raw, out)
    node_samples(raw, out)
    charts(ppo_rows, rust_rows, gpu_rows, out)


if __name__ == "__main__":
    main()
