import argparse
import copy

import numpy as np
import pytest
import torch

from ash_core.tactical_schema import TACTICAL_BIN_BYTES, unpack_tactical_binary_batch
from ash_rl.competitive_ppo import update_policy
from ash_rl.competitive_rollout import pinned_competitive_mode, play_batch
from ash_rl.rollout_cache import RolloutCache
from ash_rl.tactical_model import StrongholdTacticalPolicy


@pytest.mark.parametrize("rows", [1, 13])
@pytest.mark.parametrize(
    "backend",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable"),
        ),
    ],
)
def test_cached_fields_are_bitwise_equal_for_tail_and_repeated_rows(
    rows: int, backend: str
) -> None:
    device = torch.device(backend)
    raw = np.random.default_rng(18).integers(256, size=(rows, TACTICAL_BIN_BYTES), dtype=np.uint8)
    cache = RolloutCache(raw, device)
    for idx in ([rows - 1], [0, rows - 1, 0], list(reversed(range(rows)))):
        expected = unpack_tactical_binary_batch(raw[idx], device)
        actual = cache.gather(torch.tensor(idx, device=device))
        assert expected.keys() == actual.keys()
        for name, v in expected.items():
            # Random wire bytes may encode NaNs. Compare their bits as well.
            ref, got = v.contiguous(), actual[name].contiguous()
            assert ref.dtype == got.dtype and ref.shape == got.shape
            assert torch.equal(ref.view(torch.uint8), got.view(torch.uint8)), name


def test_cached_update_preserves_gradients_and_kl_stop() -> None:
    torch.set_num_threads(1)
    torch.manual_seed(44)
    model = StrongholdTacticalPolicy("tiny_1m").eval()
    mode, _, _ = pinned_competitive_mode()
    games = play_batch(
        model, mode, [44], (0, 1, 2, 3), [None], deterministic=False, collect=True, bf16=False
    )
    # Force a known non-unit ratio in the stored behavior log-probs to exercise early exit.
    for trajectory in games[0].trajectories.values():
        trajectory.logp = [v + 0.5 for v in trajectory.logp]
    cfg = argparse.Namespace(
        reward="R2",
        shaping_decisions=100,
        gae_lambda=0.99,
        survival_weight=2.0,
        share_weight=1.0,
        entropy=0.008,
        target_kl=0.0001,
        epochs=3,
        minibatch=13,
        loss_metrics=True,
        device_shuffle=False,
        cache_rollout=False,
    )
    outputs = []
    for cache, preallocate, compact in (
        (False, False, False),
        (True, False, False),
        (True, True, False),
        (True, True, True),
    ):
        cfg.cache_rollout = cache
        cfg.preallocate_gather = preallocate
        cfg.compact_tokens = compact
        policy = copy.deepcopy(model)
        optimizer = torch.optim.AdamW(policy.parameters(), lr=7.5e-5)
        metrics = update_policy(
            policy, optimizer, games, cfg, np.random.default_rng(4), torch.device("cpu"), False, 0
        )
        assert metrics["optimizer_samples"] == metrics["learner_decisions"]
        assert metrics["approx_kl"] > cfg.target_kl
        outputs.append((policy, metrics))
    reference, before = outputs[0]
    for cached, after in outputs[1:]:
        assert before == pytest.approx(after, abs=1e-6)
        for a, b in zip(reference.parameters(), cached.parameters(), strict=True):
            torch.testing.assert_close(a, b)
            if a.grad is not None:
                torch.testing.assert_close(a.grad, b.grad)
