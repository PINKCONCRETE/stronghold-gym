import json
from contextlib import closing

import pytest

from ash_rl.stronghold_bench import SUITE, DecisionPoint, capture, main, replay
from ash_sim.tactical_env import StrongholdTacticalEnv


def test_pinned_puzzles_and_exact_scoring(capsys: pytest.CaptureFixture[str]) -> None:
    main([])
    results = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    suite = json.loads(SUITE.read_bytes())
    assert {r["puzzle"] for r in results} == set(suite)
    for result in results:
        assert result["valid"]
        assert result["score"] == pytest.approx(suite[result["puzzle"]]["reference_score"])
    unite = next(r["unite"] for r in results if r["puzzle"] == "alliance_defense")
    assert "p_1" in unite["helpers"] and "p_0" in unite["leakers"]


def test_point_capture_replay_and_rejections() -> None:
    point = DecisionPoint.model_validate(json.loads(SUITE.read_bytes())["economy"]["point"])
    captured = capture(point.mode, point.seed, point.seats, point.start_round, [(0, 6, 0, 0)])
    assert captured.state_hash != point.state_hash
    with closing(captured.environment()) as env:
        replay(env, captured)
        with pytest.raises(ValueError, match="state hash"):
            replay(env, captured.model_copy(update={"prefix": []}))
        with pytest.raises(ValueError, match="rule fingerprint"):
            replay(env, captured.model_copy(update={"rule_fingerprint": "stale"}))
    with (
        closing(StrongholdTacticalEnv()) as training,
        pytest.raises(RuntimeError, match="Reserved"),
    ):
        training.reset(point.seed)
