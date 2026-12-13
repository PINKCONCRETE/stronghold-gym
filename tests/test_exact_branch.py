import json
from contextlib import closing

import numpy as np
import pytest

from ash_core import tactical_schema as tac
from ash_rl.exact_branch import ExactBranch
from ash_rl.stronghold_bench import SUITE, DecisionPoint


def test_private_snapshot_replays_shops_and_combat_in_isolation() -> None:
    point = DecisionPoint.model_validate(json.loads(SUITE.read_bytes())["economy"]["point"])
    with closing(ExactBranch(point)) as root:
        initial = root.save_state()
        root.step((tac.TACTICAL_UPGRADE, 0, 0))
        saved = root.save_state()
        assert saved != initial
        with closing(root.clone_state()) as left, closing(ExactBranch.load_state(saved)) as right:
            for _ in range(4):
                a = left.step((tac.TACTICAL_READY, 0, 0))
                b = right.step((tac.TACTICAL_READY, 0, 0))
                assert np.array_equal(a[0], b[0])
                assert a[1:] == b[1:]
            assert a[-1]["round"] > point.start_round
            assert left.save_state() == right.save_state()
            with closing(ExactBranch.load_state(left.save_state())) as restored:
                assert restored.decision_state() == left.decision_state()
        assert root.save_state() == saved
        with closing(ExactBranch.load_state(initial)) as other:
            other.step((tac.TACTICAL_REFRESH, 0, 0))
            assert other.save_state() not in (initial, saved)
        assert point.prefix == []
        for field in ("content_id", "encoding"):
            corrupt = json.loads(saved)
            corrupt[field] = "stale"
            with pytest.raises(ValueError, match="mismatch"):
                ExactBranch.load_state(json.dumps(corrupt).encode())
