"""Verify pipelined CUDA readback, group identity and the masked choice fast path."""

from contextlib import closing

import numpy as np
import pytest
import torch
from numpy.typing import NDArray

from ash_core import tactical_schema as tac
from ash_rl.competitive_rollout import pinned_competitive_mode
from ash_rl.native_inference import PipelinedInference, can_skip_choices, run_window
from ash_rl.tactical_model import StrongholdTacticalPolicy
from ash_sim.tactical_env import AsyncTacticalVecEnv, TacticalBatchError, TacticalMatchSpec

native = pytest.importorskip("ash_battle_batch")
cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")


def environments(count: int) -> AsyncTacticalVecEnv:
    mode = pinned_competitive_mode()[0]
    spec = TacticalMatchSpec("test", mode, (0, 1, 2, 3), 0.0, 0, 0.0)
    return AsyncTacticalVecEnv(
        count,
        lambda *_: spec,
        base_seed=97330,
        native_opening=True,
        native_prep_pool=native.NativeFieldPool(2),
    )


def test_no_compaction_for_live_choices_or_empty_primary_mask() -> None:
    raw = np.zeros((2, tac.TACTICAL_BIN_BYTES), dtype=np.uint8)
    schema = tac.unpack_tactical_binary_batch(raw, torch.device("cpu"))
    primary = tac.TACTICAL_I8_BYTE_OFF + schema["primary_mask"].storage_offset()
    choice = tac.TACTICAL_I8_BYTE_OFF + schema["choice_mask"].storage_offset()
    assert not can_skip_choices(raw)
    raw[:, primary + tac.TACTICAL_READY] = 1
    assert can_skip_choices(raw)
    raw[0, choice] = 1
    assert not can_skip_choices(raw)
    raw[0, choice] = 0
    raw[1, primary + tac.TACTICAL_EXTRA_SHOP] = 1
    assert not can_skip_choices(raw)


def policy() -> StrongholdTacticalPolicy:
    torch.manual_seed(904)
    return StrongholdTacticalPolicy(None, d_model=64, nhead=4, num_layers=1).cuda().eval()


@torch.inference_mode()
def reference(
    actor: StrongholdTacticalPolicy,
    frames: list[NDArray[np.uint8]],
) -> tuple[NDArray[np.int64], NDArray[np.float32]]:
    obs = tac.unpack_tactical_binary_batch(np.stack(frames), torch.device("cuda"))
    actions, logp, _, survival, share, _, _ = actor(obs, deterministic=True)
    return actions.cpu().numpy(), torch.stack((logp, survival, share), dim=1).cpu().numpy()


@cuda
@torch.inference_mode()
def test_graph_slots_preserve_order_and_return_owned_data(request: pytest.FixtureRequest) -> None:
    # Earlier training jobs may leave TF32 enabled. Compare dense and compact
    # attention at full FP32 precision, independent of test execution order.
    previous = torch.get_float32_matmul_precision()
    request.addfinalizer(lambda: torch.set_float32_matmul_precision(previous))
    torch.set_float32_matmul_precision("highest")
    actor = policy()
    with (
        closing(environments(2)) as vector,
        closing(PipelinedInference(actor, 2, compact=True)) as sampler,
    ):
        draft = [row[2] for row in vector.reset_all()]
        for _ in range(4):
            results = vector.step_batch([0, 1], np.array([[64, 0, 0], [64, 0, 0]]))
        prep = [row.next_obs_u8 for row in results]
        assert can_skip_choices(np.stack(prep))
        sampler.submit(draft)
        sampler.submit(prep)
        with pytest.raises(RuntimeError, match="third"):
            sampler.submit(draft)
        actions, scores = sampler.receive()
        sampler.submit(prep[::-1])
        for frames, output in (
            (draft, (actions, scores)),
            (prep, sampler.receive()),
            (prep[::-1], sampler.receive()),
        ):
            expected = reference(actor, frames)
            np.testing.assert_array_equal(output[0], expected[0])
            np.testing.assert_allclose(output[1], expected[1], atol=1e-5, rtol=1e-5)
        assert sampler.pending == 0
        with pytest.raises(RuntimeError, match="No pending"):
            sampler.receive()


@cuda
@torch.inference_mode()
@pytest.mark.parametrize("overlap", [False, True])
def test_odd_number_of_groups_preserves_distinct_environment_sequences(overlap: bool) -> None:
    actor = policy()
    with (
        closing(environments(6)) as vector,
        closing(environments(6)) as direct,
        closing(PipelinedInference(actor, 2)) as sampler,
    ):
        resets = vector.reset_all()
        assert [row[3]["seed"] for row in resets] == list(range(97330, 97336))
        initial = [row[2] for row in resets]
        assert len({np.stack(initial[offset : offset + 2]).tobytes() for offset in (0, 2, 4)}) == 3
        with pytest.raises(ValueError, match="complete groups"):
            run_window(vector, sampler, initial[:-1], 3)
        output = run_window(vector, sampler, initial, 3, overlap_preparation=overlap)
        frames = [row[2] for row in direct.reset_all()]
        for step in range(3):
            for start in range(0, 6, 2):
                interval = slice(start, start + 2)
                acts, scores = reference(actor, frames[interval])
                np.testing.assert_array_equal(output.actions[step, interval], acts)
                np.testing.assert_allclose(output.scores[step, interval], scores, atol=1e-5)
            expected = direct.step_batch(range(6), output.actions[step])
            frames = [row.next_obs_u8 for row in expected]
        for result, baseline in zip(output.final, expected, strict=True):
            np.testing.assert_array_equal(result.next_obs_u8, baseline.next_obs_u8)
            assert result.info == baseline.info and result.reward == baseline.reward
        assert not vector.pending_count and not sampler.pending


@cuda
@torch.inference_mode()
def test_overlapping_preparation_stops_after_a_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    actor = policy()
    with (
        closing(environments(6)) as vector,
        closing(PipelinedInference(actor, 2)) as sampler,
        closing(PipelinedInference(actor, 2, deterministic=False)) as stochastic,
    ):
        frames = [row[2] for row in vector.reset_all()]
        with pytest.raises(ValueError, match="deterministic"):
            run_window(vector, stochastic, frames, 3, overlap_preparation=True)
        attempted: list[list[int]] = []
        step = vector.step_observations

        def fail(indices: range, actions: NDArray[np.int64]) -> list[NDArray[np.uint8]]:
            attempted.append(list(indices))
            corrupted = actions.copy()
            corrupted[0, 0] = 0  # Buying is illegal during the opening draft.
            return step(indices, corrupted)

        with monkeypatch.context() as patch:
            patch.setattr(vector, "step_observations", fail)
            with pytest.raises(TacticalBatchError) as caught:
                run_window(vector, sampler, frames, 3, overlap_preparation=True)
        assert attempted == [[0, 1]]
        assert set(caught.value.failures) == {0}
        assert [row.env_idx for row in vector.recv_ready(wait_all=True)] == [1]
        assert not sampler.pending and not vector.pending_count

        # Reuse the graph after draining it. A one-step window goes straight
        # to batch settlement and still returns every result in input order.
        frames = [row[2] for row in vector.reset_all()]
        result = run_window(vector, sampler, frames, 1, overlap_preparation=True)
        assert [row.env_idx for row in result.final] == list(range(6))
        assert not sampler.pending and not vector.pending_count


@cuda
@torch.inference_mode()
@pytest.mark.parametrize("horizon,overlap", [(1, False), (2, True), (4, False), (5, True)])
def test_draft_inference_shares_only_equal_rows_at_the_same_step(
    horizon: int, overlap: bool
) -> None:
    actor = policy()
    # The first preparation step should always stay in the native subset.
    # Ready is masked throughout the draft, so choices remain policy-driven.
    assert actor.global_act_head.bias is not None
    actor.global_act_head.bias[-1] = 100.0
    with (
        closing(environments(32)) as vector,
        closing(environments(32)) as direct,
        closing(
            PipelinedInference(actor, 4, compact=True, token_limit=72, draft_limit=128)
        ) as sampler,
    ):
        frames = [row[2] for row in vector.reset_all()]
        expected = run_window(
            direct,
            sampler,
            [row[2] for row in direct.reset_all()],
            horizon,
            overlap_preparation=overlap,
        )
        sampler.graph_batches.clear()
        result = run_window(
            vector,
            sampler,
            frames,
            horizon,
            overlap_preparation=overlap,
            coalesce_drafts=True,
        )
        assert result.draft_unique[0] == len({frame.tobytes() for frame in frames})
        assert len(result.draft_unique) == min(4, horizon)
        evaluated = sum((n + 3) // 4 for n in result.draft_unique)
        assert sum(sampler.graph_batches.values()) == evaluated + max(0, horizon - 4) * 8
        np.testing.assert_array_equal(result.actions, expected.actions)
        np.testing.assert_array_equal(result.scores, expected.scores)
        for idx, (actual, baseline) in enumerate(zip(result.final, expected.final, strict=True)):
            assert actual.env_idx == idx and actual.info == baseline.info
            assert actual.reward == baseline.reward and actual.terminated == baseline.terminated
            assert (
                actual.acting_seat == baseline.acting_seat
                and actual.next_seat == baseline.next_seat
            )
            assert (
                actual.coop_reward == baseline.coop_reward
                and actual.comp_reward == baseline.comp_reward
            )
            np.testing.assert_array_equal(actual.next_obs_u8, baseline.next_obs_u8)
        assert not sampler.pending and not vector.pending_count


@cuda
@torch.inference_mode()
def test_draft_sharing_rejects_sampling_and_drains_after_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    actor = policy()
    with (
        closing(environments(32)) as vector,
        closing(PipelinedInference(actor, 2, compact=True)) as sampler,
        closing(PipelinedInference(actor, 2, compact=True, deterministic=False)) as stochastic,
    ):
        frames = [row[2] for row in vector.reset_all()]
        with pytest.raises(ValueError, match="deterministic"):
            run_window(vector, stochastic, frames, 1, coalesce_drafts=True)
        receive = sampler.receive

        def nonfinite() -> tuple[NDArray[np.int64], NDArray[np.float32]]:
            actions, scores = receive()
            scores[0, 1] = np.nan
            return actions, scores

        with monkeypatch.context() as patch:
            patch.setattr(sampler, "receive", nonfinite)
            with pytest.raises(FloatingPointError, match="draft"):
                run_window(vector, sampler, frames, 1, coalesce_drafts=True)
        assert not sampler.pending and not vector.pending_count
        result = run_window(vector, sampler, frames, 1, coalesce_drafts=True)
        assert [row.env_idx for row in result.final] == list(range(32))
