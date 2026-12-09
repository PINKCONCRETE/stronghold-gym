import json
import subprocess
from pathlib import Path
from typing import Any

from ash_core.shard_metadata import CONTENT_IDS


def run_field(*requests: dict[str, Any]) -> list[dict[str, Any]]:
    script = Path(__file__).resolve().parents[2] / "scripts/search_field.mjs"
    run = subprocess.run(
        ["node", str(script)],
        input="".join(json.dumps(request) + "\n" for request in requests),
        text=True,
        capture_output=True,
        check=True,
    )
    return [json.loads(line) for line in run.stdout.splitlines()]


def test_search_rebuilds_the_same_public_candidate_after_another_world() -> None:
    query = dict(task="facing", sample=31001)
    identity, desc = run_field(dict(metadata=True), query)
    assert identity["content"] == CONTENT_IDS[identity["version"]]
    assert desc["incumbent"] in desc["actions"] and len(desc["actions"]) == 4
    candidate = dict(**query, action=desc["incumbent"])
    first, _, again, illegal = run_field(
        candidate, candidate | {"sample": 71001}, candidate, query | {"action": [-1, 0, 0]}
    )
    assert first == again and first["ticks"] > 0
    assert "error" in illegal


def test_public_sampler_rejects_unregistered_inputs() -> None:
    query = dict(task="facing", sample=31001, legalOnly=True)
    public = dict(stage="act3autochess_m12", round=3, units=[])
    for row in run_field(
        query | {"seed": 52001},
        query | {"board": public | {"shop": []}},
        query | {"task": "boss"},
    ):
        assert "error" in row
