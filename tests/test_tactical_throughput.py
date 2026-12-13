"""Four-seat scripted throughput bench and per-decision parity regression."""

from __future__ import annotations

import hashlib
import json
import random
import time
from collections import Counter
from contextlib import closing

import numpy as np

from ash_core.tactical_schema import (
    TACTICAL_NUM_EQUIP,
    TACTICAL_NUM_PLACE_UNITS,
    TACTICAL_NUM_PRIMARY,
    TACTICAL_NUM_TILES,
    TACTICAL_PICK_OPTION_BASE,
    TACTICAL_PLACE_BASE,
    TACTICAL_READY,
)
from ash_sim.tactical_env import StrongholdTacticalEnv


def _episode(env: StrongholdTacticalEnv, seed: int) -> tuple[list[bytes], float]:
    """Time step IPC only. Hash reset and every transition including the final one."""
    rng = random.Random(seed)
    decisions: Counter[tuple[int, int]] = Counter()
    obs, seat, info = env.reset(seed=seed)
    digests: list[bytes] = []
    elapsed = 0.0
    reward, done = 0.0, False
    while True:
        digest = hashlib.sha256(obs.tobytes())
        digest.update(json.dumps([seat, reward, done, info], sort_keys=True).encode())
        digests.append(digest.digest())
        if done:
            return digests, elapsed
        assert len(digests) < 3000
        key = (info["round"], seat)
        j = decisions[key]
        decisions[key] += 1
        n_tiles = TACTICAL_NUM_PLACE_UNITS * TACTICAL_NUM_TILES
        n_equips = TACTICAL_NUM_EQUIP * TACTICAL_NUM_PLACE_UNITS
        masks = obs[-(TACTICAL_NUM_PRIMARY + n_tiles + n_equips) :]
        legal = np.flatnonzero(masks[:TACTICAL_NUM_PRIMARY])
        tiles = masks[TACTICAL_NUM_PRIMARY:][:n_tiles].reshape(-1, TACTICAL_NUM_TILES)
        buys = legal[legal < 5]
        places = legal[(legal >= TACTICAL_PLACE_BASE) & (legal < TACTICAL_PLACE_BASE + 10)]
        choices = legal[(legal >= TACTICAL_PICK_OPTION_BASE) & (legal < 127)]
        primary, slot = TACTICAL_READY, 0
        if choices.size:
            primary = int(choices[0])
        elif places.size and j < 8:
            primary = int(places[0])
            slot = int(rng.choice(np.flatnonzero(tiles[primary - TACTICAL_PLACE_BASE])))
        elif buys.size and j < 7:
            primary = int(rng.choice(buys))
        elif j < 8 and masks[6]:
            primary = 6
        elif not masks[TACTICAL_READY]:
            primary = int(legal[0])
        start = time.perf_counter()
        obs, seat, reward, done, info = env.step(primary, slot, 0)
        elapsed += time.perf_counter() - start


def test_training_snapshot_and_cache_parity() -> None:
    seats = (0, 1, 2, 3)
    times = [0.0, 0.0]
    steps = 0
    with (
        closing(StrongholdTacticalEnv(controlled_seats=seats)) as baseline,
        closing(StrongholdTacticalEnv(controlled_seats=seats, training_worker=True)) as fast,
    ):
        envs = (baseline, fast)
        for seed in (100, 101, 102, 103):
            traces = []
            for i in (0, 1) if seed % 2 else (1, 0):
                trace, elapsed = _episode(envs[i], seed)
                traces.append(trace)
                if seed != 100:  # warm both workers before measuring
                    times[i] += elapsed
            assert traces[0] == traces[1], seed
            if seed != 100:
                steps += len(traces[0]) - 1
    print(
        f"{steps} steps per arm, baseline {steps / times[0]:.2f}, training {steps / times[1]:.2f}/s"
    )
