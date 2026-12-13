"""Rotate the learner against three copies of each frozen rival on common seeds."""

import argparse
import json
from pathlib import Path

from ash_rl.competitive_eval import main as evaluate
from ash_rl.competitive_ppo import EVAL_SEED_START
from ash_rl.run_manifest import file_hash


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoints", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--games", type=int, default=200)
    parser.add_argument("--seed", type=int, default=EVAL_SEED_START)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    policies = {file_hash(p): p for p in args.checkpoints}
    if len(policies) != len(args.checkpoints):
        parser.error("Duplicate checkpoint in round-robin panel")
    cells = []
    for learner, path in policies.items():
        for rival, other in policies.items():
            directory = args.out / f"{learner[:12]}_vs_{rival[:12]}"
            evaluate(
                [
                    str(path),
                    "--opponent",
                    str(other),
                    "--rotate-seats",
                    "--games",
                    str(args.games),
                    "--seed",
                    str(args.seed),
                    "--out",
                    str(directory),
                    "--device",
                    args.device,
                ]
            )
            report = json.loads((directory / "report.json").read_bytes())
            if report["candidate"]["sha256"] != learner or report["opponents"] != [rival]:
                raise ValueError("Checkpoint changed during the round robin")
            cells.append(
                dict(learner=learner, rival=rival, rules=report["rules"], **report["candidate"])
            )
            (args.out / "matrix.json").write_text(
                json.dumps(cells, indent=2) + "\n", encoding="utf-8"
            )


if __name__ == "__main__":
    main()
