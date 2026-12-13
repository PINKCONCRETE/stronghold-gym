"""Capture the frozen worker's R1-to-R2 Gym responses for the archived action tapes."""

from contextlib import closing
import hashlib
import json
from pathlib import Path

from ash_core.config import DEFAULT_GAME_VERSION
from ash_rl.tactical_eval import evaluation_mode
from ash_sim.tactical_env import StrongholdTacticalEnv


def main() -> None:
    raw = Path(__file__).resolve().parents[2] / "research/v7/raw/v73"
    tapes = [json.loads(row) for row in (raw / "r1-control-actions.jsonl").read_text().splitlines()]
    mode = evaluation_mode(DEFAULT_GAME_VERSION)
    rows = []
    for exact, reward in [
        (True, {}),
        (True, {"kill_ratio_bonus": 0.03, "low_hp_danger_scale": 1.0}),
        (False, {"kill_ratio_bonus": 0.03, "low_hp_danger_scale": 1.0}),
    ]:
        cfg = mode.model_copy(update={"reward": mode.reward.model_copy(update=reward)})
        with closing(
            StrongholdTacticalEnv(cfg, controlled_seats=(0, 1, 2, 3), exact_engine=exact)
        ) as env:
            for tape in tapes:
                env.reset(tape["seed"])
                for step in tape["picks"] + tape["prepTape"]:
                    out = env.step(*step["action"])
                steps = []
                for i in range(4):
                    if i:
                        out = env.step(63)
                    steps.append(
                        {"wire": hashlib.sha256(out[0].tobytes()).hexdigest(), "reply": out[1:]}
                    )
                rows.append(
                    {"seed": tape["seed"], "exact": exact, "reward": reward, "steps": steps}
                )
    (raw / "r2-gym.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
