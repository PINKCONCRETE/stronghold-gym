from pathlib import Path

import numpy as np
import pytest

native = pytest.importorskip("ash_battle_batch")
PROTOCOL = Path(__file__).resolve().parents[1] / "third_party/stronghold-protocol"


def test_parallel_battle_forks_and_restore() -> None:
    fixtures = [(1, 67), (2, 43), (3, 362), (1, 603)]
    outputs = []
    for threads in (1, 3):
        batch = native.BattleBatch(PROTOCOL, fixtures, threads)
        batch.batch_step(727)
        snap = batch.save_state()
        before = batch.results()
        branch = batch.fork_state()
        branch.batch_step(1000)
        assert batch.results() == before
        branch.batch_rollout()
        batch.batch_rollout()
        assert batch.results() == branch.results()
        outputs.append(np.frombuffer(batch.results(), dtype="<u4").reshape(-1, 4))
        branch.load_state(snap)
        assert branch.results() == before
        branch.batch_step(4000)
        assert branch.results() == batch.results()
    np.testing.assert_array_equal(outputs[0], outputs[1])
    np.testing.assert_array_equal(outputs[0][:, 0], [1374, 2076, 3300, 1784])
    assert outputs[0][:, 3].all()
    with pytest.raises(ValueError, match="unsupported"):
        native.BattleBatch(PROTOCOL, [(14, 67)], 1)
