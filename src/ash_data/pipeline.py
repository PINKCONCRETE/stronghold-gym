"""Local data-compilation pipeline (keeps official game tables out of Git)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ash_data.ir import GameDataIR


def save_ir(ir: GameDataIR, path: Path) -> None:
    """Serialize validated GameDataIR to disk."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(ir.model_dump_json(indent=2), encoding="utf-8")


def load_ir(path: Path) -> GameDataIR:
    """Load and validate GameDataIR from disk."""
    return GameDataIR.model_validate_json(path.read_text(encoding="utf-8"))


def compile_from_ir_sources(
    raw_dir: Path, game_version: str, source_commit: str = "local"
) -> GameDataIR:
    """Compile normalized JSON source bundle from a local cache directory into GameDataIR.

    Expects pre-extracted local files under ``raw_dir`` (e.g., produced from a local
    ArknightsGameData checkout). Official Hypergryph JSON tables are never committed to Git.
    """
    bundle_path = raw_dir / "stronghold_bundle.json"
    if not bundle_path.exists():
        msg = (
            f"Missing {bundle_path}. Place extracted local ArknightsGameData outputs in {raw_dir} "
            "before compiling IR."
        )
        raise FileNotFoundError(msg)

    raw_payload: dict[str, Any] = json.loads(bundle_path.read_text(encoding="utf-8"))
    raw_payload["game_version"] = game_version
    raw_payload["source_commit"] = source_commit
    return GameDataIR.model_validate(raw_payload)
