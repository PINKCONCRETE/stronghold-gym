import json
from contextlib import closing
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from numpy.typing import NDArray

from ash_core import tactical_schema as tac
from ash_core.config import DEFAULT_GAME_VERSION
from ash_rl.competitive_eval import compare, summarize
from ash_rl.competitive_ppo import PRESETS, curriculum_mode, main, reward_streams
from ash_rl.competitive_rollout import (
    CompetitiveWorkers,
    Game,
    GraphInference,
    PackedGraphInference,
    Trajectory,
    play_batch,
)
from ash_rl.personal_outcome import PersonalOutcome, score_terminal
from ash_rl.tactical_eval import evaluation_mode
from ash_rl.tactical_model import StrongholdTacticalPolicy
from ash_sim.tactical_env import StrongholdTacticalEnv, TacticalWorkerDisconnectedError


def score(
    damages: list[int], alive: list[bool], actor: int, reason: str = "defeat"
) -> list[PersonalOutcome]:
    raw = np.zeros((1, tac.TACTICAL_BIN_BYTES), dtype=np.uint8)
    fields = tac.unpack_tactical_binary_batch(raw, torch.device("cpu"))
    fields["global_vec"][0, 1] = 1.0
    fields["global_vec"][0, 8] = sum(alive) / 4
    for i, s in enumerate(s for s in range(len(alive)) if s != actor):
        fields["teammate_tokens"][0, i, :2] = torch.tensor([1.0, alive[s]])
    frame = np.frombuffer(tac.pack_tactical_binary_obs(fields), dtype=np.uint8)
    total = sum(damages)
    return score_terminal(
        frame,
        actor,
        dict(
            has_full_summary=True,
            acting_seat=actor,
            exact_engine=True,
            surrogate_battles=0,
            terminal_reason=reason,
            sim_errors=0,
            match_errors=0,
            handler_errors=0,
            team_boss_damage=total,
            round=14,
            boss_damage=damages[actor],
            seat_boss_shares={
                f"seat_{s}": d / total if total else 0.0 for s, d in enumerate(damages)
            },
        ),
        len(damages),
    )


def test_r2_and_denominator() -> None:
    loss = score([500000, 0], [True, False], 1)
    win = score([7000000, 3000000], [True, False], 0, "victory")
    assert sum(loss[0].rewards(2, 1)) == 3 > sum(win[0].rewards(2, 1)) == 2.7
    assert win[1].share == 0.3 and win[1].rewards(2, 1) == (0, 0)
    assert score([0, 0], [True, True], 0)[0].rewards(2, 1) == (2, 0)
    assert score([0, 0], [False, False], 1, "eliminated")[0].rewards(2, 1) == (0, 0)
    with pytest.raises(ValueError, match="before the boss phase"):
        score([1, 0], [False, False], 0, "eliminated")
    with pytest.raises(ValueError, match="terminal"):
        score([0, 0], [True, True], 0, "timeout")


def test_personal_gate_counts_complete_matches() -> None:
    def panel(wins: bool, damage: int) -> list[Game]:
        return [
            Game(
                s,
                (0,),
                outcomes=[
                    PersonalOutcome(True, True, damage, 100, 1),
                    PersonalOutcome(True, True, 100 - damage, 100, 2),
                ],
                victory=wins,
            )
            for s in range(300)
        ]

    a, b = panel(False, 95), panel(True, 50)
    assert summarize(a)["first"] == 1 and summarize(a)["mvp"] == 0
    assert summarize(b)["mvp"] == 1
    rotated = Game(b[0].seed, (1,), outcomes=b[0].outcomes)
    assert summarize([rotated])["first"] == 0
    with pytest.raises(ValueError, match="matched pairs"):
        compare([rotated], b[:1], 0.02)
    assert compare(a, b, 0.02)["decision"] == "PROMOTE"
    assert compare(a[:2], b[:2], 0.02)["decision"] == "HOLD"
    for game in a[:150]:
        game.outcomes[0] = PersonalOutcome(False, False, 0, 100, 2)
    assert summarize(a)["unconditional_share"] == 0.475
    assert summarize(a)["conditional_share"] == 0.95
    assert compare(a, b, 0.02)["decision"] == "REJECT"
    with pytest.raises(ValueError, match="matched pairs"):
        compare(a, b[::-1], 0.02)


def test_preset_sizes() -> None:
    assert [StrongholdTacticalPolicy(preset).param_count() for preset in PRESETS] == [
        1196181,
        3822933,
        7588117,
        11500373,
        16666005,
    ]


def test_worker_reuse_and_ready_order_preserve_complete_trajectories(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mode = evaluation_mode(DEFAULT_GAME_VERSION)
    torch.manual_seed(123)
    torch.set_num_threads(1)
    actor = StrongholdTacticalPolicy("tiny_1m").eval()
    # Fix the numerical batch shape too. Near-tied logits can swap greedy actions
    # when BLAS dispatches a different kernel for a ready batch of one.
    forward = actor.forward

    def single_row_inference(
        obs: dict[str, torch.Tensor], **kwargs: Any
    ) -> tuple[torch.Tensor, ...]:
        rows = [
            forward({key: value[i : i + 1] for key, value in obs.items()}, **kwargs)
            for i in range(len(obs["global_vec"]))
        ]
        return tuple(torch.cat(col) if col[0].ndim else col[0] for col in zip(*rows, strict=True))

    monkeypatch.setattr(actor, "forward", single_row_inference)
    seats = tuple(range(4))
    opponents: list[StrongholdTacticalPolicy | None] = [None, None]
    args = (actor, mode, [73, 74], seats, opponents)
    expected = play_batch(*args, deterministic=True, collect=True, record_actions=True)
    with closing(CompetitiveWorkers(2)) as workers:
        for ready_first, limit in ((False, 2), (True, 2), (True, 1)):
            actual = play_batch(
                *args,
                deterministic=True,
                collect=True,
                record_actions=True,
                ready_first=ready_first,
                env_workers=limit,
                workers=workers,
            )
            for a, b in zip(expected, actual, strict=True):
                assert (a.replay, a.outcomes, a.victory) == (b.replay, b.outcomes, b.victory)
                for seat in seats:
                    orig, reused = a.trajectories[seat], b.trajectories[seat]
                    np.testing.assert_array_equal(orig.frames, reused.frames)
                    assert orig.legacy_survival == reused.legacy_survival
                    assert orig.legacy_comp == reused.legacy_comp
                    assert orig.nonforced == reused.nonforced


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graph regression")
@pytest.mark.parametrize("bf16", [False, True])
@torch.inference_mode()
def test_graph_uses_updated_learner_and_correct_logp(bf16: bool) -> None:
    if bf16 and not torch.cuda.is_bf16_supported():
        pytest.skip("needs BF16")
    device = torch.device("cuda")
    mode = evaluation_mode(DEFAULT_GAME_VERSION)
    with closing(StrongholdTacticalEnv(mode, exact_engine=True)) as env:
        raw = np.stack([env.reset(s)[0] for s in (73, 74, 75)])
    actor = StrongholdTacticalPolicy("tiny_1m").to(device).eval()
    cache = GraphInference(actor, bf16)
    for offset in (0.0, 2.0):
        actor.value_coop_head.bias.add_(offset)
        actions, lp, vs, vd = cache.sample(raw, device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
            _, check_lp, _, check_vs, check_vd, _, _ = actor(
                tac.unpack_tactical_binary_batch(raw, device), actions=actions
            )
        for actual, reference in zip((lp, vs, vd), (check_lp, check_vs, check_vd), strict=True):
            torch.testing.assert_close(
                actual.float(),
                reference.float(),
                atol=0.025 if bf16 else 1e-4,
                rtol=0.01 if bf16 else 1e-4,
            )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA inference regression")
@torch.inference_mode()
def test_packed_graph_keeps_eager_sampling_stream() -> None:
    device = torch.device("cuda")
    with closing(
        StrongholdTacticalEnv(evaluation_mode(DEFAULT_GAME_VERSION), exact_engine=True)
    ) as env:
        frames = np.stack([env.reset(s)[0] for s in (73, 74, 75)])
    actor = StrongholdTacticalPolicy("tiny_1m").to(device).eval()
    sampler = PackedGraphInference(actor, False)
    for size in (3, 1, 2, 3):
        raw = frames[-size:][::-1].copy()
        actor.value_coop_head.bias.add_(0.25)
        torch.manual_seed(2010 + size)
        expected = actor(tac.unpack_tactical_binary_batch(raw, device))
        rng_after = torch.cuda.get_rng_state()
        torch.manual_seed(2010 + size)
        actual = sampler.sample(raw, device)
        assert torch.equal(torch.cuda.get_rng_state(), rng_after)
        for result, index in zip(actual, (0, 1, 3, 4), strict=True):
            torch.testing.assert_close(result, expected[index], atol=1e-5, rtol=1e-5)


def test_full_match_resume(tmp_path: Path) -> None:
    args = [
        "--run-dir",
        str(tmp_path),
        "--model",
        "tiny_1m",
        "--decisions",
        "1",
        "--games-per-update",
        "1",
        "--epochs",
        "1",
        "--minibatch",
        "16",
        "--learner-seats",
        "4",
        "--device",
        "cpu",
        "--seed",
        "73",
    ]
    torch.set_num_threads(2)
    main(args)
    log = json.loads((tmp_path / "metrics.jsonl").read_text())
    assert log["env_decisions"] == log["learner_decisions"] == log["optimizer_samples"]
    assert 0 < log["nonforced_decisions"] <= log["learner_decisions"]
    assert len(log["matches"][0]["seats"]) == 4
    target = str(log["learner_decisions"] + 1)
    main([*args, "--resume", "--decisions", target])
    rows = [json.loads(line) for line in (tmp_path / "metrics.jsonl").read_text().splitlines()]
    assert [r["matches"][0]["seed"] for r in rows] == [73, 74]
    chk = torch.load(tmp_path / "latest.pt", weights_only=True)
    assert chk["counters"] == [
        sum(r["learner_decisions"] for r in rows),
        2,
        2,
        sum(r["optimizer_samples"] for r in rows),
    ]
    with pytest.raises(ValueError, match="Resume"):
        main([*args, "--resume", "--seed", "17"])


def test_disconnect_restarts_complete_batch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    torch.set_num_threads(1)
    args = [
        "--model",
        "tiny_1m",
        "--device",
        "cpu",
        "--games-per-update",
        "1",
        "--learner-seats",
        "4",
        "--epochs",
        "1",
        "--minibatch",
        "32",
        "--max-updates",
        "1",
        "--reuse-workers",
        "--seed",
        "73",
    ]
    original = StrongholdTacticalEnv.step
    main([*args, "--run-dir", str(tmp_path / "clean")])
    calls = 0

    def interrupted(
        env: StrongholdTacticalEnv, *action: int
    ) -> tuple[NDArray[np.uint8], int, float, bool, dict[str, Any]]:
        nonlocal calls
        calls += 1
        result = original(env, *action)
        if calls == 7:
            raise TacticalWorkerDisconnectedError("Lost reply after the action was applied")
        return result

    monkeypatch.setattr(StrongholdTacticalEnv, "step", interrupted)
    main([*args, "--run-dir", str(tmp_path / "retry")])
    clean, retry = [
        torch.load(tmp_path / n / "latest.pt", weights_only=True) for n in ("clean", "retry")
    ]
    assert clean["counters"] == retry["counters"]
    for key, value in clean["model_state_dict"].items():
        assert torch.equal(value, retry["model_state_dict"][key])
    assert json.loads((tmp_path / "retry/metrics.jsonl").read_text())["rollout_retries"] == 1


def test_frozen_opponents_get_no_learner_samples() -> None:
    torch.manual_seed(1)
    torch.set_num_threads(2)
    mode = evaluation_mode(DEFAULT_GAME_VERSION)
    model = StrongholdTacticalPolicy("tiny_1m").eval()
    opponent = StrongholdTacticalPolicy("tiny_1m").eval()
    (game,) = play_batch(model, mode, [72], (0,), [opponent], deterministic=True, collect=True)
    assert set(game.trajectories) == {0}
    assert 0 < len(game.trajectories[0].actions) < game.decisions
    assert len(game.outcomes) == 4


def test_annealing_and_solo_curriculum() -> None:
    frames = [np.zeros(1, dtype=np.uint8)] * 3
    tr = Trajectory(
        frames=frames,
        rounds=[1, 1, 2],
        legacy_survival=[1.0, 2.0, 3.0],
        legacy_comp=[0.0, 0.0, 0.5],
    )
    row = PersonalOutcome(True, True, 500_000, 2_000_000, 2)
    assert reward_streams(row, tr, "R0", False, 0) == (tr.legacy_survival, tr.legacy_comp)
    assert reward_streams(row, tr, "R1", False, 0)[1][-1] == 0.5
    assert reward_streams(row, tr, "R2", False, 0) == ([0, 0, 1], [0, 0, 0.25])
    assert reward_streams(row, tr, "R2", True, 0)[1][-1] == 0.5
    assert reward_streams(row, tr, "R4", False, 1)[0] == [0, 1 / 14, 1]
    assert reward_streams(row, tr, "R4", False, 0) == reward_streams(row, tr, "R2", False, 0)
    base = evaluation_mode(DEFAULT_GAME_VERSION)
    assert curriculum_mode(base, 4).mode_id == "mode_single_20"
    assert curriculum_mode(base, 5) is base


def test_history_and_curriculum_checkpoint(tmp_path: Path) -> None:
    torch.set_num_threads(2)
    args = [
        "--model",
        "tiny_1m",
        "--device",
        "cpu",
        "--decisions",
        "1",
        "--games-per-update",
        "1",
        "--epochs",
        "1",
        "--minibatch",
        "16",
        "--seed",
        "73",
        "--snapshot-every",
        "1",
        "--history-size",
        "1",
    ]
    main(
        [
            *args,
            "--run-dir",
            str(tmp_path / "solo"),
            "--curriculum",
            "--curriculum-survival",
            "0",
            "--curriculum-games",
            "1",
        ]
    )
    solo = torch.load(tmp_path / "solo/latest.pt", weights_only=True)
    assert solo["curriculum"] == [1, []] and solo["history"] == []
    main([*args, "--run-dir", str(tmp_path / "multi")])
    checkpoint = torch.load(tmp_path / "multi/latest.pt", weights_only=True)
    frozen = tmp_path / "multi" / checkpoint["history"][0]["name"]
    assert frozen.is_file()
    frozen.write_bytes(b"wrong policy")
    with pytest.raises(ValueError, match="opponent checkpoint"):
        main([*args, "--run-dir", str(tmp_path / "multi"), "--resume"])
