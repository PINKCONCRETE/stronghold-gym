import json
from pathlib import Path

import pytest
import torch

from ash_core.tactical_schema import TACTICAL_BIN_BYTES
from ash_rl.bc_provenance import SOURCES, match_split
from ash_rl.run_manifest import encoding_hash
from ash_rl.tactical_model import load_tactical_policy


def test_command_checkpoint_cannot_cross_frozen_policy_boundary(tmp_path: Path) -> None:
    path = tmp_path / "command.pt"
    command = encoding_hash(True)
    frozen = encoding_hash()
    assert command != frozen
    torch.save({"run_manifest": {"encoding_fingerprint": command}}, path)
    with pytest.raises(ValueError, match="fingerprint mismatch"):
        load_tactical_policy(
            path, torch.device("cpu"), expected_encoding=frozen, allow_missing_encoding=True
        )
    torch.save({}, path)
    with pytest.raises(ValueError, match="fingerprint mismatch"):
        load_tactical_policy(path, torch.device("cpu"), expected_encoding=command)


def test_whole_match_split_spans_shards_and_preserves_sources(tmp_path: Path) -> None:
    dirs = (tmp_path / "one", tmp_path / "two")
    labels = [(f"{s}:{i}", s) for s in SOURCES for i in range(3)]
    rows = labels + labels[::-1]
    for directory, subset in zip(dirs, (labels, labels[::-1]), strict=True):
        directory.mkdir()
        (directory / "meta.json").write_text("{}")
        (directory / "obs_bin.u8").write_bytes(bytes(len(subset) * TACTICAL_BIN_BYTES))
        (directory / "rows.jsonl").write_text(
            "".join(json.dumps({"match_id": m, "source": s}) + "\n" for m, s in subset)
        )
    train, valid, held = match_split(dirs, 0.2, 42)
    assert set(held).isdisjoint(rows[i][0] for i in train)
    assert len(train) + sum(map(len, valid.values())) == len(rows)
    for source in SOURCES:
        assert len(valid[source]) == 2
        assert all(rows[i][0] in held and rows[i][1] == source for i in valid[source])
    assert match_split(dirs[::-1], 0.2, 42)[2] == held
    (dirs[0] / "rows.jsonl").write_text("")
    with pytest.raises(ValueError, match="row count"):
        match_split(dirs, 0.2, 42)


def test_release_formatting_preserves_only_verified_sources(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import hashlib

    from ash_rl import run_manifest as manifest

    # RC3 uses actual reward-slot tiers and forwards the verified field preload.
    # Old checkpoints must not silently share their rollout hashes with RC3.
    assert encoding_hash() == "8a7b716c0ee89d675bb8d7b679b60d00f9594dd36a375a448a6be6a401aa1a21"
    assert encoding_hash(True) == (
        "f8515cfc1994868018c2c9f584a14a676f375f61f0c6239be5fc1825c1ba459f"
    )
    assert manifest.parallel_fields_hash() == (
        "5ec13dbd65d999e3aa50f12ff31b001d5ec32973c1616207d031e9bcefc166e9"
    )
    original = manifest.ROOT
    monkeypatch.setattr(manifest, "ROOT", tmp_path)
    for (name, source), compatible in manifest._FORMAT_EQUIVALENTS.items():
        data = (original / "src" / name).read_bytes().replace(b"\r\n", b"\n")
        assert hashlib.sha256(data).hexdigest() == source
        target = tmp_path / "src" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data.replace(b"\n", b"\r\n"))
        assert manifest._compatible_source_hash(name) == compatible
        changed = data + b"unrecognized edit\n"
        target.write_bytes(changed)
        assert manifest._compatible_source_hash(name) == hashlib.sha256(changed).hexdigest()
