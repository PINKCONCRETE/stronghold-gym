"""Observation encodings used in the binary training shard manifests."""

import json
from pathlib import Path

SURROGATE_ENCODING = "surrogate_v4_2"
TACTICAL_ENCODING = "tactical_v4_2"


# Official content-set IDs from v0.4.2. The version ID alone survives rules changes.
CONTENT_IDS = {
    "act2autochess": "8e92628c657547e8fea5447d41832d2eea9a1f3a772b1743d65112a60774aca9",
    "act2autochess@V2_1": "8a6feb892df0ccbc15a652b65680422a66483a9b58dcaa7f89fc346634639873",
    "act1autochess": "38d69f79d37736021ab539d5d153e90fdb257c591c2f63db9cec2dc585b9797d",
    "act1autochess@V1_1": "dd71f6548221d613978ce66438be19bb498e80ce7bb35e8e60e1909404058a3f",
    "act3autochess@V3_1": "72e2db91b054fced48f411d6039c6583626b302b2d8bf303c88479ad7e169ac9",
    "act3autochess@V3_1_1": "631f4269ae740075b8593c0fd719caeb22384c2cf00d483b75c8559b07ccf5e9",
}


def check_shard_encoding(directory: Path, expected: str, *, allow_legacy: bool) -> None:
    manifest = directory / "meta.json"
    meta = json.loads(manifest.read_bytes()) if manifest.is_file() else {}
    actual = meta.get("schema_version")
    legacy = (
        {None, "surrogate_v4_1"} if expected == SURROGATE_ENCODING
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
