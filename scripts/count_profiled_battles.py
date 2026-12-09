"""Join per-worker V8 coverage with unchanged, fresh-worker PPO updates."""

import argparse
import json
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("coverage", type=Path, help="NODE_V8_COVERAGE output for this run")
    p.add_argument("metrics", type=Path, help="Instrumented metrics.jsonl")
    p.add_argument("baseline", type=Path, help="Uninstrumented metrics.jsonl, same configuration")
    args = p.parse_args()
    measured = [json.loads(line) for line in args.metrics.read_text().splitlines()]
    base = [json.loads(line) for line in args.baseline.read_text().splitlines()]
    workers = []
    for path in sorted(
        args.coverage.glob("coverage-*.json"), key=lambda p: int(p.name.split("-")[2])
    ):
        scripts = json.loads(path.read_bytes())["result"]
        if not any(s["url"].endswith("/tactical_bridge.mjs") for s in scripts):
            continue
        counts = {}
        for script in scripts:
            source = script["url"].rsplit("/", 1)[-1]
            if script["url"].endswith(
                (
                    "/server/sim/Battle.js",
                    "/server/sim/battle/lifecycle.js",
                    "/node_worker/tactical_bridge.mjs",
                )
            ):
                for f in script["functions"]:
                    name = f["functionName"]
                    if name in {"Battle", "_finish", "step", "executeTacticalAction"}:
                        counts[source + "#" + name] = f["ranges"][0]["count"]
        workers.append(counts)
    cursor = 0
    for row, ref in zip(measured, base[: len(measured)], strict=True):
        size = len(row["matches"])
        group = workers[cursor : cursor + size]
        if row["matches"] != ref["matches"] or row["learner_decisions"] != ref["learner_decisions"]:
            raise ValueError("Seed, settlement or decision count differs from timing run")
        settled = sum(c["lifecycle.js#_finish"] for c in group)
        steps = sum(c["tactical_bridge.mjs#executeTacticalAction"] for c in group)
        if steps != ref["env_decisions"] or len(group) != size:
            raise ValueError("V8 worker count or executed action count mismatch")
        print(
            json.dumps(
                dict(
                    update=row["update"],
                    warmup=row["update"] == 1,
                    settled=settled,
                    actions=steps,
                    baseline_s=ref["elapsed_s"],
                    instrumented_s=row["elapsed_s"],
                )
            )
        )
        cursor += size
    if cursor != len(workers):
        raise ValueError("Unexpected V8 workers outside measured updates")


if __name__ == "__main__":
    main()
