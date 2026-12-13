import gzip
import json
from pathlib import Path

import numpy as np
import pytest

native = pytest.importorskip("ash_battle_batch")
PROTOCOL = Path(__file__).resolve().parents[1] / "third_party/stronghold-protocol"


def test_prepared_fields_return_ordered_settlements_and_fail_closed() -> None:
    fixtures = Path(__file__).resolve().parents[1] / "research/v7/raw/v72"
    names = ("r13-unseen", "r13-from-zero", "r13-normal", "r13-variant")
    cases = [fixtures / name for name in names]
    inputs = [gzip.decompress((case / "input.json.gz").read_bytes()) for case in cases]
    expected = [
        json.loads(gzip.decompress((case / "result.json.gz").read_bytes())) for case in cases
    ]
    pool = native.NativeFieldPool(3)
    invalid = json.loads(inputs[0])
    invalid["state"]["hooks"]["battleStart"].insert(
        0, {"owner": None, "once": False, "rule": {"kind": "unknown", "symbol": "unported"}}
    )
    with pytest.raises(ValueError, match="field 0: tick 0: battleStart unported"):
        pool.resolve([json.dumps(invalid).encode(), inputs[1]])
    assert [json.loads(raw) for raw in pool.resolve(inputs)] == expected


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


def test_async_battle_receipts_and_snapshot_isolation() -> None:
    batch = native.BattleBatch(PROTOCOL, [(1, 603), (2, 43)], 2)
    pool = batch.async_pool(2)
    with pytest.raises(ValueError, match="no submitted"):
        pool.recv()
    start = batch.save_state()
    tickets = {pool.send(start)}
    batch.batch_step(727)
    tickets.add(pool.send(batch.save_state()))
    with pytest.raises(ValueError, match="full"):
        pool.send(start)
    batch.batch_rollout()
    expected = batch.results()
    for _ in range(2):
        ticket, done = pool.recv()
        tickets.remove(ticket)
        assert done.results() == expected
        batch.load_state(done)
        assert batch.results() == expected
    assert not tickets
    batch.load_state(start)
    assert batch.results() != expected


@pytest.mark.skipif(
    not hasattr(native.AsyncBattlePool, "recv_rows"), reason="requires the V5 wheel"
)
def test_recycled_rows_keep_the_submitted_snapshot_immutable() -> None:
    batch = native.BattleBatch(PROTOCOL, [(1, 67), (3, 362)], 2)
    start = batch.save_state()
    before = start.results()
    batch.batch_rollout()
    expected = batch.results()
    pool = batch.async_pool(1)
    for events in (True, False, True):
        ticket = pool.send(start, recycle=True, events=events)
        with pytest.raises(ValueError, match="full"):
            pool.send(start)
        assert pool.recv_rows() == (ticket, expected)
        assert start.results() == before
    with pytest.raises(ValueError, match="no submitted"):
        pool.recv_rows()
