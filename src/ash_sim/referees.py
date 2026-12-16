"""Resolve upstream rules before starting a worker. Never mix two versions in one process."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from ash_core.config import DEFAULT_GAME_VERSION


def solo_twenty(mode: dict[str, Any]) -> bool:
    return (
        mode.get("game_version", DEFAULT_GAME_VERSION) == DEFAULT_GAME_VERSION
        and mode.get("mode_id") == "mode_single_20"
    )


def protocol_directory(solo: bool = False) -> Path:
    var = "ASH_SOLO_PROTOCOL_ROOT" if solo else "ASH_PROTOCOL_ROOT"
    name = "stronghold-protocol-solo" if solo else "stronghold-protocol"
    return Path(
        os.environ.get(var) or Path(__file__).resolve().parents[2] / "third_party" / name
    ).resolve()


def installed_protocol(solo: bool, explicit: Path | None = None) -> Path:
    root = (explicit or protocol_directory(solo)).resolve()
    if not (root / "server/match/Match.js").is_file():
        var = "ASH_SOLO_PROTOCOL_ROOT" if solo else "ASH_PROTOCOL_ROOT"
        raise FileNotFoundError(
            f"Missing Stronghold-Protocol at {root}. Initialize the Git submodules "
            f"or set {var} to the pinned checkout."
        )
    return root
