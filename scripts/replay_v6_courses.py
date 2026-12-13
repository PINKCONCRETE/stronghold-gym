"""Check each complete BC curriculum tape on the frozen referee and the native wave producer."""

import argparse
import json
import os
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

from bench_v5_replay import replay

from ash_rl.competitive_rollout import pinned_competitive_mode
from ash_sim.tactical_env import StrongholdTacticalEnv


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("courses", type=Path)
    p.add_argument("binary", type=Path)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    mode, rules, encoding = pinned_competitive_mode()
    for path in sorted(a.courses.glob("*/replays-*.jsonl")):
        for line in path.read_bytes().splitlines():
            rec = json.loads(line)
            if (rec["rules"], rec["encoding"]) != (rules, encoding):
                raise ValueError("Incompatible training tape")
            tag = f"{path.parent.name}-{rec['seed']}"
            oracle = a.out / f"{tag}-waves.json"
            initial = a.out / f"{tag}-initial.jsonl"
            receipt = {}
            for arm in ("frozen", "native-waves"):
                env = {
                    "ASH_MATCH_LIBRARY": "",
                    "ASH_V6_SIM": str(a.binary.resolve()),
                    "ASH_V6_WAVE_RECEIPT": str(oracle.resolve()) if arm == "native-waves" else "",
                    "ASH_INITIAL_OUT": str(initial.resolve()) if arm == "frozen" else "",
                    "NODE_OPTIONS": "--import=./scripts/"
                    + ("capture_v5_initial.mjs" if arm == "frozen" else "oracle_v6_waves.mjs"),
                }
                with (
                    patch.dict(os.environ, env),
                    closing(
                        StrongholdTacticalEnv(
                            mode,
                            controlled_seats=rec["controlled_seats"],
                            start_round=rec["requested_start_round"],
                            exact_engine=True,
                            wait_full_match=True,
                        )
                    ) as gym,
                ):
                    receipt[arm] = replay(gym, rec)
            if (
                receipt["frozen"]["wire_reward_sha256"]
                != receipt["native-waves"]["wire_reward_sha256"]
                or not oracle.is_file()
                or not initial.is_file()
            ):
                raise ValueError(f"Incomplete or different native replay: {tag}")
            print(
                json.dumps(
                    dict(
                        course=path.parent.name,
                        tape=path.name,
                        seed=rec["seed"],
                        rules=rules,
                        encoding=encoding,
                        terminal_round=rec["terminal_round"],
                        terminal_seats=rec["seats"],
                        initial=initial.name,
                        wave_uses=oracle.name,
                        arms=receipt,
                    )
                ),
                flush=True,
            )


if __name__ == "__main__":
    main()
