"""Time fixed-seed Node battles and verify their uninstrumented terminal receipts."""

import argparse
import hashlib
import json
import subprocess
import time
from collections import defaultdict
from pathlib import Path

from ash_rl.competitive_rollout import pinned_competitive_mode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=88006)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("at least one measured run required")
    base = Path(__file__).resolve().parent
    mode, rules, encoding = pinned_competitive_mode()
    mode = mode.model_copy(
        update={"teammate_strategies": ("legacy",), "mode_id": "mode_multi_abyss"}
    )
    request = json.dumps(
        dict(
            seed=args.seed,
            mode=mode.model_dump(mode="json"),
            loadout=mode.resolved_loadout(),
            diy=mode.resolved_diy(),
            rehearsal=2,
            record=False,
        )
    ).encode()
    control = subprocess.check_output(["node", base / "exact_bot_match.mjs"], input=request)
    expected = json.loads(control)
    repeats = []
    for _ in range(args.repeats):
        start = time.perf_counter()
        got = subprocess.run(
            ["node", base / "profile_bot_phases.mjs"],
            input=request,
            capture_output=True,
            check=True,
        )
        seconds = time.perf_counter() - start
        if got.stdout != control:
            raise ValueError("Profiling changes match settlement or RNG")
        fields = json.loads(got.stderr)
        totals = defaultdict(lambda: dict(fields=0, ticks=0, step_ns=0, max_units=0, previews=0))
        for f in fields:
            r = totals[f["stage"]]
            r["fields"] += 1
            r["ticks"] += f["ticks"]
            r["step_ns"] += f["step_ns"]
            r["max_units"] = max(r["max_units"], f["units"])
            r["previews"] += int(f["preview"])
        if not fields or not sum(v["ticks"] for v in totals.values()):
            raise ValueError("No Battle ticks instrumented")
        repeats.append(dict(wall_s=seconds, by_stage=totals, fields=fields))
    print(
        json.dumps(
            dict(
                seed=args.seed,
                repeats=repeats,
                rules=rules,
                encoding=encoding,
                hidden_reached=expected["settlement"]["hiddenReached"],
                control_sha256=hashlib.sha256(control).hexdigest(),
            )
        )
    )


if __name__ == "__main__":
    main()
