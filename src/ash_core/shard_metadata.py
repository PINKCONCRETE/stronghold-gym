"""Observation encodings used in the binary training shard manifests."""

import json
from pathlib import Path

SURROGATE_ENCODING = "surrogate_v4_2"
TACTICAL_ENCODING = "tactical_v4_2"


def check_shard_encoding(directory: Path, expected: str, *, allow_legacy: bool) -> None:
    manifest = directory / "meta.json"
    meta = json.loads(manifest.read_bytes()) if manifest.is_file() else {}
    actual = meta.get("schema_version")
    if actual == expected:
        return
    legacy = (
        {None, "surrogate_v4_1"} if expected == SURROGATE_ENCODING
        else {None, "tactical_v4", "tactical_v4_1"}
    )
    if allow_legacy and actual in legacy:
        return
    raise ValueError(f"{manifest}: expected encoding {expected}, found {actual!r}")
