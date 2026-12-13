"""Observation encodings used in the binary training shard manifests."""

import json
from pathlib import Path

SURROGATE_ENCODING = "surrogate_v4_2"
TACTICAL_ENCODING = "tactical_v4_2"
COMMAND_ENCODING = "tactical_v4_2_commands"


# Content-set IDs from the pinned engine checkout. The version ID alone survives rules changes.
CONTENT_IDS = {
    "act2autochess": "2b36b682ec2b688d878606fc83b484da63d7f8192010279862fe087d63351ef1",
    "act2autochess@V2_1": "43647d05039f84114e1a2d54022a3e6571aa706d123866eaca9a2081257dd80d",
    "act1autochess": "dd9d74146b0d82a5048d2316dc6149421835a96829d246e3c2d20eafe12ad76b",
    "act1autochess@V1_1": "a7de09e0b6e282661f043232ac53bfb2501f114cadd9e401c72ea9b5d32bb069",
    "act3autochess@V3_1": "cbab52a83f58d4b8efe5970bfff18e5bb564d588fa4c463b397e92246650a79a",
    "act3autochess@V3_1_1": "c34eb5cad6b7b525feb2ea43d44f72c3c928c82cf40475d6d5f4c13a57943f30",
}


def check_shard_encoding(directory: Path, expected: str, *, allow_legacy: bool) -> None:
    manifest = directory / "meta.json"
    meta = json.loads(manifest.read_bytes()) if manifest.is_file() else {}
    actual = meta.get("schema_version")
    legacy = (
        {None, "surrogate_v4_1"}
        if expected == SURROGATE_ENCODING
        else {None, "tactical_v4", "tactical_v4_1"}
    )
    if actual != expected and not (allow_legacy and actual in legacy):
        raise ValueError(f"{manifest}: expected encoding {expected}, found {actual!r}")
    sources = meta.get("content_ids")
    if not isinstance(sources, list) or not sources:
        raise ValueError(f"{manifest}: missing source rules fingerprint (content_ids)")
    for source in sources:
        if not isinstance(source, list) or len(source) != 2:
            raise ValueError(f"{manifest}: malformed source rules fingerprint")
        version, recorded = source
        check_source_rules(manifest, version, recorded)


def check_source_rules(path: Path, version: str, recorded: str | None) -> None:
    current = CONTENT_IDS.get(version) if isinstance(version, str) else None
    if current is None or current != recorded:
        raise ValueError(
            f"{path}: rules fingerprint mismatch for {version}: "
            f"recorded {recorded!r}, expected {current!r}"
        )
