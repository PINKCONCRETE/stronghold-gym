"""Check that parallel exact evaluation preserves the original inference batches."""

import json
from collections import Counter
from contextlib import closing
from importlib import import_module
from pathlib import Path
from threading import Event, Lock
from typing import Any

import numpy as np
import pytest
import torch
from numpy.typing import NDArray

from ash_core import tactical_schema as tac
from ash_core.config import DEFAULT_GAME_VERSION
from ash_rl import competitive_rollout as rollout
from ash_rl.competitive_ppo import main as train
from ash_rl.tactical_eval import evaluation_mode
from ash_rl.tactical_model import StrongholdTacticalPolicy
from ash_sim.tactical_env import StrongholdTacticalEnv, TacticalWorkerDisconnectedError


@pytest.mark.parametrize("missing", ["--bf16", "--exact-graph-inference"])
def test_bf16_sampling_cache_requires_both_graph_and_precision(
    missing: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    flags = [flag for flag in ("--bf16", "--exact-graph-inference") if flag != missing]
    with pytest.raises(SystemExit) as exc:
        train(["--run-dir", str(tmp_path), "--cache-bf16-actor", *flags])
    assert exc.value.code == 2
    assert "--cache-bf16-actor requires" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("flag", "extra"),
    [
        ("--exponential-sampling", []),
        ("--fused-bf16-training", ["--bf16"]),
        ("--fused-bf16-training", ["--training-graph"]),
    ],
)
def test_sampling_and_training_fast_paths_require_matching_graphs(
    flag: str, extra: list[str], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as exc:
        train(["--run-dir", str(tmp_path), flag, *extra])
    assert exc.value.code == 2
    assert flag + " requires" in capsys.readouterr().err


@pytest.mark.parametrize("prior", [False, True])
def test_fill_setting_is_restored_on_failed_setup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, prior: bool
) -> None:
    settings = import_module("torch.utils.deterministic")
    monkeypatch.setattr(settings, "fill_uninitialized_memory", prior)
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    original = torch.are_deterministic_algorithms_enabled()

    def interrupt(command_actions: bool) -> None:
        assert not settings.fill_uninitialized_memory
        assert torch.are_deterministic_algorithms_enabled()
        raise RuntimeError("interrupted after setup")

    monkeypatch.setattr("ash_rl.competitive_ppo.pinned_competitive_mode", interrupt)
    flags = ["--run-dir", str(tmp_path), "--device", "cuda", "--skip-uninitialized-fill"]
    with pytest.raises(SystemExit):
        train(flags)
    with pytest.raises(RuntimeError, match="interrupted after setup"):
        train([*flags, "--deterministic-training"])
    assert settings.fill_uninitialized_memory == prior
    assert torch.are_deterministic_algorithms_enabled() == original


def test_async_readback_requires_grouped_packed_graphs(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as exc:
        train(["--run-dir", str(tmp_path), "--async-actor-readback"])
    assert exc.value.code == 2
    assert "--async-actor-readback needs" in capsys.readouterr().err


@pytest.mark.parametrize("parallel", [0, 2, 4])
def test_headless_exact_matches_all_decisions(parallel: int) -> None:
    mode = evaluation_mode(DEFAULT_GAME_VERSION)
    seats = tuple(range(4))
    with (
        closing(
            StrongholdTacticalEnv(
                mode, controlled_seats=seats, exact_engine=True, wait_full_match=True
            )
        ) as oracle,
        closing(
            StrongholdTacticalEnv(
                mode,
                controlled_seats=seats,
                exact_engine=True,
                wait_full_match=True,
                omit_renderer=True,
                parallel_fields=parallel,
            )
        ) as headless,
    ):
        left, right = oracle.reset(73), headless.reset(73)
        assert left[1:] == right[1:]
        np.testing.assert_array_equal(left[0], right[0])
        frame = left[0]
        size = (
            tac.TACTICAL_NUM_PRIMARY
            + (tac.TACTICAL_NUM_EQUIP + tac.TACTICAL_NUM_TILES) * tac.TACTICAL_NUM_PLACE_UNITS
        )
        for _ in range(500):
            legal = frame[-size:][: tac.TACTICAL_NUM_PRIMARY]
            primary = (
                tac.TACTICAL_READY if legal[tac.TACTICAL_READY] else int(np.flatnonzero(legal)[0])
            )
            step, comparison = oracle.step(primary), headless.step(primary)
            frame = step[0]
            assert step[1:] == comparison[1:]
            assert step[4]["exec_ok"]
            np.testing.assert_array_equal(frame, comparison[0])
            if step[3]:
                return
        pytest.fail("Did not reach a natural terminal")


def test_headless_requires_exact_worker() -> None:
    with pytest.raises(ValueError, match="frozen exact Node backend"):
        StrongholdTacticalEnv(omit_renderer=True)
    with pytest.raises(ValueError, match="frozen exact Node backend"):
        StrongholdTacticalEnv(parallel_fields=True)
    with pytest.raises(ValueError, match="parallel field threads"):
        StrongholdTacticalEnv(exact_engine=True, parallel_fields=3)
    with pytest.raises(ValueError, match="pure Node"):
        StrongholdTacticalEnv(exact_engine=True, parallel_fields=True, match_library=Path(__file__))
    actor = StrongholdTacticalPolicy(None, d_model=32, nhead=4, num_layers=1).eval()
    with (
        closing(rollout.CompetitiveWorkers(1, omit_renderer=True)) as workers,
        pytest.raises(ValueError, match="Conflicting match"),
    ):
        rollout.play_batch(
            actor,
            evaluation_mode(DEFAULT_GAME_VERSION),
            [1],
            (0,),
            [None],
            deterministic=True,
            collect=False,
            workers=workers,
        )


@pytest.mark.parametrize("sampled", [False, True])
@pytest.mark.parametrize("rolling", [False, True])
def test_independent_batches_advance_while_another_match_is_busy(
    monkeypatch: pytest.MonkeyPatch,
    rolling: bool,
    sampled: bool,
) -> None:
    mode = evaluation_mode(DEFAULT_GAME_VERSION)
    actor = StrongholdTacticalPolicy(None, d_model=32, nhead=4, num_layers=1).eval()
    calls: list[tuple[int, ...]] = []
    second_ready = Event()
    instances: list[object] = []
    seeds = list(range(1, 8 if rolling else 6))

    class Match:
        def __init__(self, *_: Any, **kwargs: Any):
            instances.append(self)
            self.frame = np.zeros(tac.TACTICAL_BIN_BYTES, dtype=np.uint8)

        def reset(self, seed: int) -> tuple[NDArray[np.uint8], int, dict[str, int]]:
            self.steps = 0
            self.seed = seed
            if rolling and seed == 5:
                assert (3,) in calls, "Recycled a partially active group"
                second_ready.set()
            self.frame[:4].view("<f4")[0] = seed
            if seed == 2:
                assert second_ready.wait(5), "First batch blocked unrelated environments"
            return self.frame, 0, {"seed": seed, "start_round": 1}

        def step(
            self, p: int, slot: int, facing: int
        ) -> tuple[NDArray[np.uint8], int, int, bool, dict[str, Any]]:
            assert p == self.seed
            if self.seed == 4 and not rolling:
                second_ready.set()
            self.steps += 1
            return (
                self.frame,
                0,
                0,
                self.steps == 1 + self.seed % 2,
                dict(exec_ok=True, round=1, victory=False),
            )

        def close(self) -> None:
            pass

    def decide(obs: dict[str, torch.Tensor], **kwargs: Any) -> tuple[torch.Tensor, ...]:
        batch = obs["global_vec"][:, 0].long()
        calls.append(tuple(batch.tolist()))
        z = torch.zeros_like(batch)
        slot = torch.randint(10_000, batch.shape) if sampled else z
        return torch.stack((batch, slot, z), dim=1), z, z, z, z, z, z

    monkeypatch.setattr(rollout, "StrongholdTacticalEnv", Match)
    monkeypatch.setattr(rollout, "score_terminal", lambda *_: [])
    monkeypatch.setattr(actor, "forward", decide)

    def play(workers: int, seed: int) -> list[rollout.Game]:
        return rollout.play_batch(
            actor,
            mode,
            seeds,
            (0,),
            [None] * len(seeds),
            deterministic=not sampled,
            collect=False,
            record_actions=True,
            eval_batch_size=0 if sampled else 2,
            sample_batch_size=2 if sampled else 0,
            sample_seed=seed if sampled else None,
            env_workers=workers,
        )

    before = torch.get_rng_state()
    games = play(4 if rolling else 0, 591)
    assert torch.equal(before, torch.get_rng_state())
    assert len(instances) == (4 if rolling else 5)
    expected = [(1, 2), (1,), (3, 4), (3,)]
    expected += [(5, 6), (5,), (7,), (7,)] if rolling else [(5,), (5,)]
    assert Counter(calls) == Counter(expected)
    assert [g.seed for g in games] == seeds
    assert [g.decisions for g in games] == [1 + seed % 2 for seed in seeds]
    if sampled:
        # The event is now set. A serial run uses a different arrival order
        # and fewer workers while keeping the same inference group boundaries.
        calls.clear()
        serial = play(2, 591)
        assert Counter(calls) == Counter(expected)
        assert [g.replay for g in games] == [g.replay for g in serial]
        assert [g.replay for g in games] != [g.replay for g in play(2, 592)]
        assert torch.equal(before, torch.get_rng_state())
    else:
        assert all(g.replay == [(0, g.seed, 0, 0)] * g.decisions for g in games)


@pytest.mark.parametrize(
    ("deterministic", "ready_first", "workers"),
    [(False, False, 0), (True, True, 0), (True, False, 1)],
)
def test_evaluation_groups_require_fixed_deterministic_slots(
    deterministic: bool, ready_first: bool, workers: int
) -> None:
    mode = evaluation_mode(DEFAULT_GAME_VERSION)
    actor = StrongholdTacticalPolicy(None, d_model=32, nhead=4, num_layers=1).eval()
    with pytest.raises(ValueError, match="Independent evaluation batches"):
        rollout.play_batch(
            actor,
            mode,
            [1, 2],
            (0,),
            [None, None],
            deterministic=deterministic,
            collect=False,
            ready_first=ready_first,
            env_workers=workers,
            eval_batch_size=1,
        )


@pytest.mark.parametrize(
    ("seed", "width", "workers", "ready_first"),
    [(None, 1, 0, False), (7, 0, 0, False), (7, 2, 3, False), (7, 1, 4, True), (7, 3, 2, False)],
)
def test_sample_groups_reject_missing_seeds_and_reordered_rows(
    seed: int | None,
    width: int,
    workers: int,
    ready_first: bool,
) -> None:
    actor = StrongholdTacticalPolicy(None, d_model=32, nhead=4, num_layers=1).eval()
    with pytest.raises(ValueError, match="Independent sampling"):
        rollout.play_batch(
            actor,
            evaluation_mode(DEFAULT_GAME_VERSION),
            [1, 2, 3, 4],
            (0,),
            [None] * 4,
            deterministic=False,
            collect=True,
            ready_first=ready_first,
            env_workers=workers,
            sample_batch_size=width,
            sample_seed=seed,
        )


def test_grouped_ppo_restores_the_full_update_after_losing_a_reply(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    args = [
        "--device",
        "cpu",
        "--model",
        "tiny_1m",
        "--seed",
        "73",
        "--games-per-update",
        "2",
        "--learner-seats",
        "4",
        "--epochs",
        "1",
        "--minibatch",
        "32",
        "--reuse-workers",
        "--omit-renderer",
        "--audit-tape",
        "--snapshot-every",
        "0",
    ]
    control, retry = tmp_path / "control", tmp_path / "retry"
    original = StrongholdTacticalEnv.step
    lock = Lock()
    replies = 0

    def lose_reply(env: StrongholdTacticalEnv, *action: int) -> Any:
        nonlocal replies
        result = original(env, *action)
        with lock:
            replies += 1
            if replies == 7:
                raise TacticalWorkerDisconnectedError("Lost reply after the action was applied")
        return result

    def run(folder: Path, updates: int, *, resume: bool = False, width: int = 1) -> None:
        train(
            [
                *args,
                "--run-dir",
                str(folder),
                "--sample-batch-size",
                str(width),
                "--max-updates",
                str(updates),
                *(["--resume"] if resume else []),
            ]
        )

    previous_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        run(control, 2)
        with monkeypatch.context() as patch:
            patch.setattr(StrongholdTacticalEnv, "step", lose_reply)
            run(retry, 1)
        run(retry, 2, resume=True)
        with pytest.raises(ValueError, match="Resume"):
            run(retry, 3, resume=True, width=2)
    finally:
        torch.set_num_threads(previous_threads)

    a, b = [
        torch.load(path / "latest.pt", map_location="cpu", weights_only=True)
        for path in (control, retry)
    ]
    for key in ("spec", "counters", "history", "curriculum", "global_step"):
        assert a[key] == b[key]
    for key in ("model_state_dict", "optimizer"):
        torch.testing.assert_close(a[key], b[key], rtol=0, atol=0)
    clean, resumed = [
        list(map(json.loads, (path / "metrics.jsonl").read_bytes().splitlines()))
        for path in (control, retry)
    ]
    assert [r["rollout_retries"] for r in resumed] == [1, 0]
    for left, right in zip(clean, resumed, strict=True):
        for key in ("matches", "tape_sha256", "scores_sha256", "optimizer_samples", "approx_kl"):
            assert left[key] == right[key]
