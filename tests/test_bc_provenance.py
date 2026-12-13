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
