"""Row provenance and deterministic whole-match holdouts for tactical BC."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from ash_core.tactical_schema import TACTICAL_BIN_BYTES

SOURCES = ("official_ocr", "web_human", "bot")


def match_split(
    directories: tuple[Path, ...], fraction: float, seed: int
) -> tuple[NDArray[np.int64], dict[str, NDArray[np.int64]], list[str]]:
    if not 0 < fraction < 1:
        raise ValueError("validation fraction must be between zero and one")
    groups: dict[str, list[int]] = defaultdict(list)
    row_sources: list[str] = []
    source_matches: dict[str, set[str]] = defaultdict(set)
    for directory in directories:
        size = (directory / "obs_bin.u8").stat().st_size
        if not size:
            continue
        path = directory / "rows.jsonl"
        if not path.exists():
            raise ValueError(f"{directory}: missing match provenance; re-export or recollect shard")
        legacy_web = json.loads((directory / "meta.json").read_bytes()).get("source") == (
            "stronghold.human.v1"
        )
        before = len(row_sources)
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                if isinstance(row, list) and legacy_web and len(row) in (3, 4):
                    match, source = row[0], row[3] if len(row) == 4 else "web_human"
                elif isinstance(row, dict):
                    match, source = row.get("match_id"), row.get("source")
                else:
                    raise ValueError(f"{path}: invalid row provenance")
                if not isinstance(match, str) or not match or source not in SOURCES:
                    raise ValueError(f"{path}: invalid match or source")
                groups[match].append(len(row_sources))
                row_sources.append(source)
                source_matches[source].add(match)
        if (len(row_sources) - before) * TACTICAL_BIN_BYTES != size:
            raise ValueError(f"{path}: row count differs from observations")
    if len(groups) < 2:
        raise ValueError("whole-match validation requires at least two distinct matches")
    rng = np.random.default_rng(seed)
    held: set[str] = set()
    for source in SOURCES:
        matches = sorted(source_matches[source])
        if len(matches) >= 2:
            count = min(len(matches) - 1, max(1, round(len(matches) * fraction)))
            held.update(str(m) for m in rng.permutation(matches)[:count])
    if not held:
        held.add(str(rng.choice(sorted(groups))))
    if len(held) == len(groups):
        held.remove(sorted(held)[0])
    train: list[int] = []
    valid: dict[str, list[int]] = {s: [] for s in SOURCES}
    for match, indices in groups.items():
        if match in held:
            for index in indices:
                valid[row_sources[index]].append(index)
        else:
            train.extend(indices)
    return (
        np.asarray(train, dtype=np.int64),
        {s: np.asarray(rows, dtype=np.int64) for s, rows in valid.items()},
        sorted(held),
    )
