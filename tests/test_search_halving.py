import importlib
from pathlib import Path
from typing import Any

import pytest


def test_common_worlds_are_reused_and_ties_abstain(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    halving = importlib.import_module("search_halving").halving

    class Worker:
        calls: list[tuple[int, tuple[int, ...]]]

        def __init__(self) -> None:
            self.calls = []

        def query(self, task: str, world: int, **kwargs: Any) -> dict[str, Any]:
            if "action" not in kwargs:
                return {"actions": [[i, 0, 0] for i in range(4)], "bot": [0, 0, 0]}
            self.calls.append((world, tuple(kwargs["action"])))
            return {"lp_loss": 0}

    worker = Worker()
    out = halving(worker, "facing", None, [(4, 2), (2, 4)], 90, 100, 3)
    assert len(set(worker.calls)) == len(worker.calls) == out["search_battles"] == 12
    assert len(out["best_actions"]) == 2 and out["validation_battles"] == 0
    assert not out["resolved_improvement"] and not out["training_allowed"]
    with pytest.raises(ValueError, match="disjoint"):
        halving(worker, "facing", None, [(4, 2)], 90, 91, 3)
