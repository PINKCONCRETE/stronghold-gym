"""Compare full all-Bot matches and every emitted observation with/without the item index."""

import argparse
import hashlib
import json
import statistics
import subprocess
import time
from pathlib import Path

from ash_rl.competitive_rollout import pinned_competitive_mode


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, default=88011)
    p.add_argument("--games", type=int, default=4)
    args = p.parse_args()
    if args.games < 1:
        p.error("at least one matched workload required")
    scripts = Path(__file__).resolve().parent
    mode, rules, encoding = pinned_competitive_mode()
    mode = mode.model_copy(
        update={"teammate_strategies": ("legacy",), "mode_id": "mode_multi_abyss"}
    )
    pairs = []
    for offset in range(args.games):
        seed = args.seed + offset
        request = dict(
            seed=seed,
            mode=mode.model_dump(mode="json"),
            loadout=mode.resolved_loadout(),
            diy=mode.resolved_diy(),
            rehearsal=2,
            record=True,
        )
        raw = json.dumps(request).encode()
        row = {"seed": seed}
        digest = None
        for method in ("original", "indexed") if offset % 2 == 0 else ("indexed", "original"):
            cmd = ["node"]
            if method == "indexed":
                cmd.extend(["--import", (scripts / "exact_item_shop.mjs").as_uri()])
            start = time.perf_counter()
            result = subprocess.run(
                [*cmd, scripts / "exact_bot_match.mjs"],
                input=raw,
                stdout=subprocess.PIPE,
                check=True,
            )
            row[method + "_s"] = time.perf_counter() - start
            header, frames = result.stdout.split(b"\n", 1)
            current = hashlib.sha256(result.stdout).hexdigest()
            if digest is not None and digest != current:
                raise ValueError(f"Different action, observation, settlement or RNG on seed {seed}")
            digest = current
            row.update(sha256=current, bytes=len(frames), labels=len(json.loads(header)["rows"]))
        pairs.append(row)
    print(
        json.dumps(
            dict(
                rules=rules,
                encoding=encoding,
                pairs=pairs,
                paired_median_speedup=statistics.median(
                    r["original_s"] / r["indexed_s"] for r in pairs
                ),
            )
        )
    )


if __name__ == "__main__":
    main()
