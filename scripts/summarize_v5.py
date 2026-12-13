"""Recalculate the V5 tables from raw run receipts. Run from the repository root."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import median

import numpy as np


def rows(path):
    return [json.loads(x) for x in path.read_bytes().splitlines() if x.strip()]


def save(out, name, data):
    if data:
        with (out / (name + ".csv")).open("w", newline="", encoding="utf8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)


def rates(r):
    u = r["updates"]
    cycle = sum(i["elapsed_s"] for i in u)
    cold = r["process_s"]
    valid = sum(i["nonforced_decisions"] for i in u)
    raw = sum(i["learner_decisions"] for i in u)
    samples = sum(i["optimizer_samples"] for i in u)
    games = sum(len(i["matches"]) for i in u)
    assert r["equal_work"]
    return dict(
        games=games,
        decisions=raw,
        effective=valid,
        samples=samples,
        cycle_s=cycle,
        process_s=cold,
        cycle_effective_s=valid / cycle,
        cold_effective_s=valid / cold,
        cold_raw_s=raw / cold,
        cold_games_s=games / cold,
        cold_samples_s=samples / cold,
        rollout_s=sum(i["rollout_s"] for i in u),
        update_s=sum(i["update_s"] for i in u),
        checkpoint_s=sum(i["checkpoint_s"] for i in u),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("raw", type=Path)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    raw, out = args.raw, args.out
    out.mkdir(parents=True, exist_ok=True)
    performance = []
    resources = []
    for file in sorted(raw.glob("ppo-*/results.jsonl")):
        for r in rows(file):
            performance.append(
                dict(panel=file.parent.name, pair=r["pair"], arm=r["arm"], **rates(r))
            )
            tag = f"{r['pair']}-{r['arm']}"
            cpu = rows(file.with_name(tag + "-cpu.jsonl"))
            with file.with_name(tag + "-gpu.csv").open(encoding="utf8") as stream:
                gpu = list(csv.reader(stream))[1:]
            gpu = [row for row in gpu if len(row) == 4 and row[1].strip().isdigit()]
            resources.append(
                dict(
                    panel=file.parent.name,
                    pair=r["pair"],
                    arm=r["arm"],
                    observed_core_equivalents=cpu[-1]["observed_cpu_s"] / r["process_s"],
                    peak_process_tree_mib=max(s["rss_bytes"] for s in cpu) / 2**20,
                    device_busy_median_pct=median(float(s[1]) for s in gpu),
                    device_peak_mib=max(float(s[2]) for s in gpu),
                )
            )
    save(out, "training", performance)
    save(out, "resources", resources)
    for dirname, table in (("hidden-panel", "hidden"), ("hidden-active", "hidden-active")):
        hidden = []
        for r in rows(raw / dirname / "results.jsonl"):
            if r["warmup"]:
                continue
            for stage, v in r["phases"].items():
                hidden.append(
                    dict(
                        arm=r["arm"],
                        trial=r["trial"],
                        stage=stage,
                        **v,
                        inner_ticks_s=v["ticks"] * 1000 / v["step_ms"],
                        match_s=r["seconds"],
                        cpu_s=r["cpu_s"],
                        rss_kib=r["peak_rss_kib"],
                    )
                )
        save(out, table, hidden)
    # Exclusive V8 samples of named functions. Inlined/anonymous work remains unattributed.
    symbols = {
        "tick scheduling": {"lifecycle.js": ["step", "_phase", "_checkEnd"]},
        "unit update": {"ai.js": ["updateEnemy", "updateUnit", "updateAlly"]},
        "movement and routing": {
            "ai.js": ["advanceRoute"],
            "grid.js": ["_buildField", "flowField", "_spfa"],
            "blocking.js": ["_checkBlock"],
        },
        "target selection": {
            "ai.js": ["acquireTargets", "committedAttackTargets"],
            "targeting.js": [
                "canTargetEnemy",
                "canTargetAlly",
                "sortEnemyTargets",
                "sortAllyTargets",
            ],
        },
        "attack range": {
            "targeting.js": ["absoluteRangeKeys"],
            "queries.js": ["anyEnemyInKeys", "enemiesInKeys"],
        },
        "projectiles": {"projectiles.js": ["update", "add"]},
        "skill runtime": {
            "skills.js": [
                "tick",
                "get spCost",
                "gainSp",
                "_call",
                "_defaultCondition",
                "activate",
                "end",
            ]
        },
        "buffs": {
            "status.js": ["_tickBuffs", "addBuff", "removeBuff", "_removeBuffAt", "applyStatus"],
            "buffs.js": ["makeBuff"],
            "units.js": ["findBuff"],
        },
        "stat reads and recalculation": {"units.js": ["get s", "_recalc", "markDirty"]},
        "damage": {
            "hit.js": ["resolveDamage", "applyDamage"],
            "calculation.js": ["calculateBaseDamage"],
            "ai.js": ["resolveHit"],
        },
        "death and redeployment": {
            "deploy.js": ["kill", "_remove", "_deploy", "_releaseRemoved", "_checkRedeploys"]
        },
        "event dispatch and queue": {
            "hooks.js": ["emit"],
            "scheduler.js": ["_push"],
            "events.js": ["_ev", "drainEvents"],
        },
        "observation encoding": {
            "tactical_encoding.mjs": ["encodeTacticalObservation", "encodeWave"]
        },
        "legal mask": {"tactical_encoding.mjs": ["fillPrepMasks"]},
    }
    with (raw / "r13-self.csv").open(encoding="utf8", newline="") as file:
        leaves = list(csv.DictReader(file))
    sampled = []
    for area, modules in symbols.items():
        hits = [
            r for r in leaves if r["function"] in modules.get(r["module"].rsplit("/", 1)[-1], [])
        ]
        sampled.append(
            dict(
                area=area,
                sample_self_ms=sum(int(r["sample_us"]) for r in hits) / 1000,
                functions=" | ".join(sorted({r["module"] + ":" + r["function"] for r in hits})),
            )
        )
    save(out, "sampled-areas", sorted(sampled, key=lambda r: -r["sample_self_ms"]))
    d = json.loads((raw / "r13-fields.json").read_bytes())
    fields = []
    phases = defaultdict(float)
    for n in range(1, 16):
        fs = [f for f in d["fields"] if f["round"] == n]
        if not fs:
            continue
        for f in fs:
            for key, ms in f["phases_ms"].items():
                phases[key] += ms
        ms = [f["step_ms"] for f in fs]
        fields.append(
            dict(
                round=n,
                fields=len(fs),
                ticks=sum(f["ticks"] for f in fs),
                total_field_ms=sum(ms),
                p50=np.percentile(ms, 50),
                p95=np.percentile(ms, 95),
                p99=np.percentile(ms, 99),
                max_entities=max(f["max_entities"] for f in fs),
                max_summons=max(f["max_summons"] for f in fs),
            )
        )
    save(out, "rounds", fields)
    save(
        out,
        "phases",
        [dict(phase=k, ms=v) for k, v in sorted(phases.items(), key=lambda kv: -kv[1])],
    )
    service = json.loads((raw / "service.json").read_bytes())
    latency = rows(raw / "service-replay.jsonl")[0]["steps_ms"]
    requests = [s for s in service["service"] if s["cmd"] not in ("reset", "close")]
    assert len(latency) == len(requests)
    save(
        out,
        "rpc",
        [
            dict(step=i, worker_ms=s["ms"], bytes=s["bytes"], client_ms=t, residual_ms=t - s["ms"])
            for i, (s, t) in enumerate(zip(requests, latency, strict=True))
        ],
    )
    prep = defaultdict(float)
    for b in service["botPrep"]:
        prep[b["round"], b["seat"]] += b["ms"]
    save(out, "bot-prep", [dict(round=k[0], seat=k[1], ms=v) for k, v in sorted(prep.items())])
    matrix = raw / "learning/matrix.jsonl"
    if matrix.exists():
        by = defaultdict(list)
        for r in rows(matrix):
            by[r["candidate"], r["opponent"]].append(r)
        evaluations = []
        for (candidate, op), records in by.items():
            terminal = [r["seats"][0] for r in records]
            wall = sum(r["batch_wall_s"] / r["batch_games"] for r in records)
            pos = sum(s["alive"] for s in terminal)
            evaluations.append(
                dict(
                    candidate=candidate,
                    opponent=op,
                    games=len(terminal),
                    effective_s=sum(r["nonforced"] for r in records) / wall,
                    positive_per_hour=3600 * pos / wall,
                    r11=sum(r["reached_r11"] for r in records) / len(records),
                    boss=sum(s["reached_boss"] for s in terminal) / len(records),
                    survival=pos / len(records),
                    unconditional_share=sum(
                        s["damage"] / s["total_damage"] if s["total_damage"] else 0
                        for s in terminal
                    )
                    / len(records),
                )
            )
        save(out, "learning", evaluations)
    if (raw / "spatial-gpu.jsonl").exists():
        by = defaultdict(list)
        for r in rows(raw / "spatial-gpu.jsonl"):
            by[r["frames"], r["entities"], r["method"]].append(r["us"])
        save(
            out,
            "spatial",
            [
                dict(
                    frames=f,
                    entities=n,
                    method=m,
                    p50_us=median(v),
                    p95_us=np.percentile(v, 95),
                    p99_us=np.percentile(v, 99),
                )
                for (f, n, m), v in by.items()
            ],
        )


if __name__ == "__main__":
    main()
