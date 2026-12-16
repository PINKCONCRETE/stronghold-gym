"""Run a complete, masked Gymnasium episode with a small replaceable policy."""

from __future__ import annotations

import argparse

import gymnasium as gym

from ash_sim.ai_check import baseline


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", choices=("solo", "alliance"), default="solo")
    parser.add_argument("--seats", nargs="+", type=int, default=[0])
    parser.add_argument("--seed", type=int, default=57)
    parser.add_argument("--field-threads", type=int, choices=(0, 2, 4))
    args = parser.parse_args()
    with gym.make(
        "ash_sim:Stronghold-v0",
        scenario=args.scenario,
        controlled_seats=tuple(args.seats),
        field_threads=args.field_threads,
    ) as env:
        obs, info = env.reset(seed=args.seed)
        print(f"Playing {info['mode_id']} from R{info['round']} with seed {info['seed']}")
        for step in range(1, 4097):
            # Replace baseline with your policy. Keep privileged diagnostics out of its input.
            action = baseline(obs)
            if not obs["action_mask"][action]:
                raise ValueError(f"Illegal action {action} for seat {obs['active_seat'][0]}")
            obs, _, done, truncated, info = env.step(action)
            if not info["exec_ok"]:
                raise RuntimeError(f"Rejected action {action} at step {step}: {info['exec_error']}")
            if truncated:
                raise RuntimeError("Incomplete game")
            if done:
                print(
                    f"{step} decisions, R{info['round']}, team victory={info['victory']}, "
                    f"team boss damage={info['team_boss_damage']}"
                )
                return
        raise RuntimeError("Decision limit exceeded")


if __name__ == "__main__":
    main()
