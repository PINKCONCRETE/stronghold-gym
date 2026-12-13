"""Regression checks for the source and profile inputs of the native build."""

import hashlib
from pathlib import Path

import pytest
from scripts.v7 import build_pgo


def test_pgo_hash_tracks_embedded_rules(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(build_pgo, "ROOT", tmp_path)
    files = [
        tmp_path / "Cargo.toml",
        tmp_path / "Cargo.lock",
        tmp_path / "scripts/v7/compile_field_catalog.mjs",
    ]
    for name in ("ash-sim", "ash-batch"):
        crate = tmp_path / "crates" / name
        files.extend([crate / "Cargo.toml", crate / "build.rs", crate / "src/lib.rs"])
    tables = tmp_path / "third_party/stronghold-protocol/data/versions/act3autochess-v3_1_1"
    for name in ("config", "bosses", "enemies", "factions", "stages", "waves"):
        files.append(tables / f"{name}.json")
    for path in files:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"v1")
    baseline = build_pgo.source_hash()
    for path in files:
        path.write_bytes(b"v2")
        assert build_pgo.source_hash() != baseline, path
        path.write_bytes(b"v1")
    assert build_pgo.source_hash() == baseline


def test_cargo_flags_change_when_profile_contents_change(tmp_path: Path) -> None:
    src = tmp_path / "panel.profdata"
    target = tmp_path / "target"
    src.write_bytes(b"first")
    digest = hashlib.sha256(src.read_bytes()).hexdigest()
    before = build_pgo.profile_flag(src, target, digest)
    assert (target / f"{digest}.profdata").read_bytes() == b"first"
    src.write_bytes(b"second")
    with pytest.raises(ValueError, match="digest"):
        build_pgo.profile_flag(src, target, digest)
    assert before != build_pgo.profile_flag(src, target)
    assert (target / f"{digest}.profdata").read_bytes() == b"first"
