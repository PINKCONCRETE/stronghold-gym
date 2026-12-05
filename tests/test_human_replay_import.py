from __future__ import annotations

import base64
import json
import os
import subprocess
from collections import Counter
from pathlib import Path
from uuid import uuid4

import numpy as np
import pytest
import torch

from ash_core import tactical_schema as tac
from ash_rl.human_replay_import import convert
from ash_rl.surrogate import _load_surrogate_shards
from ash_rl.tactical_bc import _load_tactical_bc_shards


def test_partial_journal_and_invalid_mask(tmp_path: Path) -> None:
    path = tmp_path / "partial.jsonl"
    header = {"type": "match", "seq": 0, "schema": "stronghold.human.v1", "matchId": "test"}
    path.write_bytes(json.dumps(header).encode() + b'\n{"seq":1')
    assert convert([path], tmp_path / "partial")["unfinished_matches"] == 1
    action = {
        "seq": 1,
        "type": "action",
        "ok": True,
        "playerId": "p1",
        "tactical": {
            "action": [63, 0, 0],
            "obs": base64.b64encode(bytes(tac.TACTICAL_BIN_BYTES)).decode(),
        },
    }
    path.write_text(json.dumps(header) + "\n" + json.dumps(action) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="conflicts with the recorded v4 masks"):
        convert([path], tmp_path / "invalid")
    assert not (tmp_path / "invalid").exists()


def test_human_match_over_websocket(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[1]
    game = Path(os.environ.get("SP_DEV_PLAY_ROOT", root.parent / "stronghold-dev-play"))
    if not (game / "server/match/humanTrajectory.js").is_file():
        pytest.skip("the recorded Stronghold dev deployment is not installed")
    # A unique seat name identifies only our files, even when someone is playing concurrently.
    replay_dir = Path(os.environ.get("SP_HUMAN_REPLAY_DIR", game.parent / "human_replays"))
    replay_dir.mkdir(parents=True, exist_ok=True)
    name = "BC" + uuid4().hex[:10]
    recordings: list[Path] = []
    try:
        try:
            subprocess.run(
                ["node", str(root / "tests/fixtures/play_human_match.mjs"), str(game), name],
                check=True,
                timeout=100,
                env=os.environ | {"SP_HUMAN_REPLAY_DIR": str(replay_dir)},
            )
        finally:
            for path in replay_dir.glob("*.jsonl"):
                with path.open("rb") as stream:
                    line = stream.readline()
                if not line.endswith(b"\n"):
                    continue
                header = json.loads(line)
                if any(s["name"] == name for s in header.get("seats", [])):
                    recordings.append(path)
        assert len(recordings) == 1
        rows = [json.loads(line) for line in recordings[0].read_bytes().splitlines()]
        header, end = rows[0], rows[-1]
        assert header["version"] == "act3autochess@V3_1_1"
        assert header["humanSeats"] == [header["seats"][0]["playerId"]]
        assert end["type"] == "result" and end["simErrors"] == end["encoderErrors"] == 0
        actions = [r for r in rows if r["type"] == "action"]
        assert sum(r["intent"]["t"] == "g.buy" for r in actions) == 1  # rejected buy excluded
        move = next(r for r in actions if r["intent"]["t"] == "g.move")
        state = move["state"]
        assert any(p and p["uid"] == move["intent"]["uid"] for p in state["hand"])
        assert {"round", "phase", "offers", "temp", "board", "layers"} <= state.keys()
        assert {"lp", "funds", "bonds", "shop", "personalChoice"} <= state["own"].keys()
        assert move["tactical"]["action"][2] == tac.TACTICAL_DIRS.index("UP")
        battles = {r["spec"]["battleId"]: r for r in rows if r["type"] == "battle"}
        results = [r for r in rows if r["type"] == "battleResult"]
        assert battles and battles.keys() == {r["battleId"] for r in results}
        settlements = [r for r in rows if r["type"] == "settlement"]
        assert {r["round"] for r in settlements} == {r["spec"]["round"] for r in battles.values()}
        assert any(p["lpDelta"] < 0 for r in settlements for p in r["players"])
        out = tmp_path / "dataset"
        report = convert(recordings, out)
        labels = [r["tactical"] for r in actions if r["tactical"] and r["tactical"]["action"]]
        assert report["bc_rows"] == len(labels) > 0
        assert report["surrogate_rows"] == len(results) > 0
        obs, acts, coop, comp = _load_tactical_bc_shards((out / "bc",))
        assert obs.shape == (len(labels), 20303)
        assert obs.tobytes() == b"".join(base64.b64decode(v["obs"]) for v in labels)
        np.testing.assert_array_equal(acts, [v["action"] for v in labels])
        decoded = tac.unpack_tactical_binary_batch(obs.copy(), torch.device("cpu"))
        assert all(decoded["primary_mask"][i, p] for i, (p, _, _) in enumerate(acts))
        rewards = end["returns"][header["humanSeats"][0]]
        np.testing.assert_array_equal(coop, [r[1] for r in rewards])
        np.testing.assert_array_equal(comp, [r[2] for r in rewards])
        so, targets, meta = _load_surrogate_shards((out / "surrogate",))
        assert so.shape == (len(results), 9790)
        assert Counter(meta[:, 1]) == Counter(r["spec"]["round"] for r in battles.values())
        for i, r in enumerate(results):
            pid = header["humanSeats"][0]
            assert so[i].tobytes() == base64.b64decode(battles[r["battleId"]]["observations"][pid])
            np.testing.assert_array_equal(targets[i], np.array(r["targets"][pid], dtype="<f4"))
        # Closing the browser or killing the host before terminal still leaves usable battle rows.
        partial = tmp_path / "interrupted.jsonl"
        partial.write_bytes(b"\n".join(recordings[0].read_bytes().splitlines()[:-1]) + b"\n")
        incomplete = convert([partial], tmp_path / "partial_dataset")
        assert incomplete["actor_only_rows"] == len(labels)
        assert incomplete["bc_rows"] == 0 and incomplete["surrogate_rows"] == len(results)
    finally:
        for path in recordings:
            path.unlink()
