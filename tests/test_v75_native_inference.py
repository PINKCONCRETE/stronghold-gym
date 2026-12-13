"""The encoder plan must preserve all visible inputs and all legal pointer queries."""

import sys
from contextlib import closing
from copy import deepcopy

import numpy as np
import pytest
import torch
from numpy.typing import NDArray

from ash_core import tactical_schema as tac
from ash_rl.competitive_ppo import bf16_sampling_actor
from ash_rl.competitive_rollout import (
    CompetitiveWorkers,
    PackedGraphInference,
    _decide,
    _sampling_streams,
)
from ash_rl.fused_inference import _FusedStack, frozen_fp16
from ash_rl.fused_training import enable_fused_training
from ash_rl.models import MASK_FILL_VALUE, FlashEntityBlock, RMSNorm
from ash_rl.native_inference import (
    PipelinedInference,
    _all_visible,
    _compact_mode,
    _draft_plan,
    _needs_equipment,
)
from ash_rl.ppo_graph import TrainingGraph, backward
from ash_rl.tactical_model import (
    StrongholdTacticalPolicy,
    _compact_sequence,
    _restore_sequence,
    greedy_scores,
    sample_scores,
)
from ash_rl.token_plan import TOKENS, TokenPlan, plan_tokens


def blank(n: int) -> tuple[NDArray[np.uint8], dict[str, torch.Tensor]]:
    raw = np.zeros((n, tac.TACTICAL_BIN_BYTES), dtype=np.uint8)
    schema = tac.unpack_tactical_binary_batch(raw, torch.device("cpu"))
    return raw, schema


def mask(raw: NDArray[np.uint8], view: torch.Tensor) -> NDArray[np.uint8]:
    start = tac.TACTICAL_I8_BYTE_OFF + view.storage_offset()
    return raw[:, start : start + view[0].numel()].reshape(tuple(view.shape))


def test_draft_plan_requires_uniform_graphs_and_exact_bytes() -> None:
    raw, schema = blank(8)
    primary = mask(raw, schema["primary_mask"])
    primary[:, tac.TACTICAL_PICK_OPTION_BASE] = 1
    raw[2, -1] = 1
    raw[3, 0] = 1
    frames = list(raw)
    # One immutable full wire, one offset view into a larger byte string
    # and one non-contiguous view represent the same observation.
    wire = raw[0].tobytes()
    frames[1] = np.frombuffer(wire, dtype=np.uint8)
    frames[4] = np.frombuffer(b"!" + wire, dtype=np.uint8, offset=1)
    frames[6] = np.repeat(raw[6], 2)[::2]
    plan = _draft_plan(frames, 4, 128)
    assert plan is not None
    unique, inverse = plan
    assert len(unique) == 3
    np.testing.assert_array_equal(inverse, [0, 0, 1, 2, 0, 0, 0, 0])
    np.testing.assert_array_equal(np.stack(unique)[inverse], raw)
    # Repeated collisions on the short lookup key must resolve to the second
    # and third full wires, not just the first matching hint.
    collided = _draft_plan([*frames[:4], *frames[:4]], 4, 128)
    assert collided is not None
    np.testing.assert_array_equal(collided[1], [0, 0, 1, 2, 0, 0, 1, 2])
    assert _draft_plan(frames, 8, 128) is None  # No complete group saved
    assert _draft_plan(frames, 4, 1 + tac.TACTICAL_NUM_TILES) is None
    assert _draft_plan([*frames[:3], frames[3][:-1]], 2, None) is None
    primary[5, tac.TACTICAL_READY] = 1
    assert _draft_plan(frames, 4, None) is None
    primary[5, :] = 0
    assert _draft_plan(frames, 4, None) is None
    primary[5, tac.TACTICAL_PICK_OPTION_BASE] = 1
    assert _draft_plan(frames, 4, None) is not None
    raw[:, 0] = np.arange(8)
    assert _draft_plan(list(raw), 4, 128) is None


def test_token_plan_keeps_pointer_queries_even_when_key_mask_is_empty() -> None:
    raw, schema = blank(6)
    primary = mask(raw, schema["primary_mask"])
    primary[0, 2] = 1
    primary[1, tac.TACTICAL_SELL_BOARD_BASE + 2] = 1
    primary[2, tac.TACTICAL_PLACE_BASE + 4] = 1
    primary[3, tac.TACTICAL_RETREAT_BASE + 1] = 1
    primary[4, tac.TACTICAL_EXTRA_SHOP] = 1
    primary[5, tac.TACTICAL_EQUIP_BASE + 2] = 1
    targets = mask(raw, schema["equip_target_mask"])
    targets[5, 2, 10] = 1
    fixed = 1 + tac.TACTICAL_NUM_TILES
    shop = fixed + tac.TACTICAL_NUM_BONDS
    unit = shop + tac.TACTICAL_NUM_SHOP
    choice = unit + tac.TACTICAL_NUM_UNITS
    out = np.empty((len(raw), fixed + 2), dtype=np.int64)
    assert plan_tokens(raw, out)
    assert out[:, fixed].tolist() == [
        shop + 2,
        unit + tac.TACTICAL_NUM_BENCH + 2,
        unit + 4,
        unit + tac.TACTICAL_NUM_BENCH + 1,
        choice + tac.TACTICAL_NUM_CHOICES - 1,
        unit + 10,
    ]
    assert out[5, fixed + 1] == unit + tac.TACTICAL_NUM_PLACE_UNITS + 2
    # Empty conditional masks activate all targets. The short graph no longer fits.
    targets[5] = 0
    assert not plan_tokens(raw, out)
    primary[5] = 0
    assert not plan_tokens(raw, np.empty((6, 96), dtype=np.int64))


@torch.inference_mode()
def test_unmasked_attention_needs_visible_keys_for_the_entire_compact_plan() -> None:
    raw, schema = blank(3)
    rows = np.arange(len(raw))
    mask(raw, schema["primary_mask"])[rows, rows] = 1
    shop = mask(raw, schema["shop_mask"])
    # Each row has the same number of visible keys but different indices.
    shop[rows, rows] = 1
    width = 1 + tac.TACTICAL_NUM_TILES + 1
    indices = np.empty((len(raw), width), dtype=np.int64)
    assert plan_tokens(raw, indices)
    assert _all_visible(raw, width)
    torch.manual_seed(166)
    actor = StrongholdTacticalPolicy(None, d_model=64, nhead=4, num_layers=1).eval()
    obs = tac.unpack_tactical_binary_batch(raw, torch.device("cpu"))
    obs["encoder_indices"] = torch.from_numpy(indices)
    reference = greedy_scores(actor, obs, mode="compact")
    actual = greedy_scores(actor, obs, mode="compact", all_visible=True)
    for a, b in zip(reference, actual, strict=True):
        torch.testing.assert_close(a, b, atol=2e-6, rtol=2e-6)
    # One hidden but legal shop pointer still fills the plan, yet requires a mask.
    shop[0, 0] = 0
    assert plan_tokens(raw, indices)
    assert not _all_visible(raw, width)
    shop[0, 0] = 1
    assert plan_tokens(raw, np.empty((3, width + 1), dtype=np.int64))
    assert not _all_visible(raw, width + 1)


def observations() -> NDArray[np.uint8]:
    raw, schema = blank(8)
    primary = mask(raw, schema["primary_mask"])
    for row, action in enumerate([1, 6, 9, 29, 33, 44, 55, 70]):
        primary[row, action] = 1
    mask(raw, schema["equip_target_mask"])[4, 1, [3, 5, 11]] = 1
    mask(raw, schema["place_tile_mask"])[5, 7, [0, 1, 20]] = 1
    mask(raw, schema["teammate_mask"])[:, 0] = 1
    mask(raw, schema["bond_mask"])[:, 1] = 1
    mask(raw, schema["wave_mask"])[:, -1] = 1
    return raw


@pytest.mark.parametrize("mode", ["full", "draft", "compact", "no_items"])
def test_each_primary_head_occupies_its_schema_range(mode: str) -> None:
    torch.manual_seed(753)
    actor = StrongholdTacticalPolicy(None, d_model=64, nhead=4, num_layers=1).eval()
    # Empty masks expose every primary logit, including the uncomputed ranges.
    _, obs = blank(2)
    compact = mode in ("compact", "no_items")
    encoded, ctx, _ = actor.encode_tokens(obs, omit_choices=compact)
    shop = 1 + tac.TACTICAL_NUM_TILES + tac.TACTICAL_NUM_BONDS
    units = shop + tac.TACTICAL_NUM_SHOP
    choices = units + tac.TACTICAL_NUM_UNITS
    board = units + tac.TACTICAL_NUM_BENCH
    items = units + tac.TACTICAL_NUM_PLACE_UNITS
    expected = torch.full((2, tac.TACTICAL_NUM_PRIMARY), MASK_FILL_VALUE)

    def put(start: int, scores: torch.Tensor) -> None:
        expected[:, start : start + scores.size(1)] = scores.float()

    if mode != "draft":
        ids = [
            tac.TACTICAL_REFRESH,
            tac.TACTICAL_UPGRADE,
            tac.TACTICAL_FREEZE,
            tac.TACTICAL_USE_COMMAND,
            tac.TACTICAL_READY,
        ]
        expected[:, ids] = actor.global_act_head(ctx).float()
        put(tac.TACTICAL_BUY_BASE, actor.buy_head(ctx, encoded[:, shop:units]))
        put(tac.TACTICAL_SELL_BENCH_BASE, actor.sell_bench_head(ctx, encoded[:, units:board]))
        put(tac.TACTICAL_SELL_BOARD_BASE, actor.sell_board_head(ctx, encoded[:, board:items]))
        if mode != "no_items":
            put(
                tac.TACTICAL_DESTROY_EQUIP_BASE,
                actor.destroy_equip_head(ctx, encoded[:, items:choices]),
            )
            put(tac.TACTICAL_EQUIP_BASE, actor.equip_select_head(ctx, encoded[:, items:choices]))
        put(tac.TACTICAL_PLACE_BASE, actor.place_select_head(ctx, encoded[:, units:items]))
        put(tac.TACTICAL_RETREAT_BASE, actor.retreat_head(ctx, encoded[:, board:items]))
    if not compact:
        put(
            tac.TACTICAL_PICK_OPTION_BASE,
            actor.choice_head(ctx, encoded[:, choices : choices + tac.TACTICAL_NUM_CHOICES]),
        )
    actual = actor._primary_and_values(
        obs, omit_choices=compact, only_choices=mode == "draft", omit_equipment=mode == "no_items"
    )[0]
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    if mode == "full":
        # Sell, retreat and placement overlap. Check the sum of their gradients,
        # not only the output ordering or each projection in isolation.
        probe = torch.randn_like(expected)
        weights = tuple(actor.unit_proj.parameters())
        result = torch.autograd.grad(actual, weights, probe)
        reference = torch.autograd.grad(expected, weights, probe)
        torch.testing.assert_close(result, reference, atol=0, rtol=0)


@torch.inference_mode()
def test_exponential_sampling_checks_even_unused_distributions() -> None:
    actor = StrongholdTacticalPolicy(None, d_model=64, nhead=4, num_layers=1).eval()
    with pytest.raises(ValueError, match="stochastic"):
        PackedGraphInference(actor, False, deterministic=True, exponential=True)
    obs = tac.unpack_tactical_binary_batch(observations()[:1], torch.device("cpu"))
    for param in actor.dir_head.parameters():
        param.fill_(torch.nan)
    with pytest.raises(RuntimeError, match="Non-finite actor likelihood"):
        sample_scores(actor, obs, exponential=True)


def test_bf16_sampling_copy_preserves_policy_and_non_linear_weights() -> None:
    actor = StrongholdTacticalPolicy(None, d_model=64, nhead=4, num_layers=1)
    cached = bf16_sampling_actor(actor)
    assert actor.training and not cached.training
    assert all(p.requires_grad and p.dtype == torch.float32 for p in actor.parameters())
    assert all(not p.requires_grad for p in cached.parameters())
    assert cached.value_coop_head.weight.dtype == torch.bfloat16
    assert cached.entity_emb.weight.dtype == torch.float32
    assert cached.final_norm.weight.dtype == torch.float32
    for src, dest in zip(actor.parameters(), cached.parameters(), strict=True):
        assert src.data_ptr() != dest.data_ptr()
        assert torch.equal(src.to(dest.dtype), dest)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
@pytest.mark.parametrize("fused", [False, True])
@pytest.mark.parametrize("exponential", [False, True])
@torch.inference_mode()
def test_bf16_sampling_refresh_updates_all_captured_shapes(fused: bool, exponential: bool) -> None:
    if not torch.cuda.is_bf16_supported():
        pytest.skip("BF16 unavailable")
    device = torch.device("cuda")
    torch.manual_seed(9327)
    if fused:
        _require_nvrtc()
        if torch.cuda.get_device_capability(device)[0] < 8:
            pytest.skip("Fused BF16 unavailable")
    actor = (
        StrongholdTacticalPolicy(None, d_model=192 if fused else 64, nhead=4, num_layers=2)
        .to(device)
        .eval()
    )
    cached = bf16_sampling_actor(actor, fused=fused)
    assert list(cached.state_dict()) == list(actor.state_dict())
    assert (cached._fused_stack is not None) == fused
    reference = PackedGraphInference(actor, True)
    sampler = PackedGraphInference(cached, True, exponential=exponential)
    pointers = [p.data_ptr() for p in cached.parameters()]
    raw = observations()
    # Give the sampler nontrivial primary probabilities as well as forced actions.
    layout = tac.unpack_tactical_binary_batch(raw, torch.device("cpu"))
    mask(raw, layout["primary_mask"])[::2, :6] = 1
    for iteration in range(3):
        actor.value_coop_head.bias.add_(0.5)
        actor.entity_emb.weight.mul_(0.875)
        block = actor.blocks[1]
        assert isinstance(block, FlashEntityBlock)
        block.qkv.weight.mul_(0.9)
        actor.final_norm.weight.add_(0.015625)
        cached.load_state_dict(actor.state_dict())
        assert [p.data_ptr() for p in cached.parameters()] == pointers
        for frames in (raw[:1], raw[:3], raw):
            torch.manual_seed(148 + iteration)
            expected = reference.sample_packed(list(frames), device).copy()
            state = torch.cuda.get_rng_state()
            torch.manual_seed(148 + iteration)
            actual = sampler.sample_packed(list(frames), device)
            assert torch.equal(state, torch.cuda.get_rng_state())
            np.testing.assert_array_equal(actual, expected)
    assert len(sampler.cache) == 3


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
@pytest.mark.parametrize("bf16", [False, True])
@torch.inference_mode()
def test_packed_io_preserves_sampler_rng_weights_and_saved_actions(bf16: bool) -> None:
    torch.manual_seed(942)
    device = torch.device("cuda")
    actor = StrongholdTacticalPolicy(None, d_model=64, nhead=4, num_layers=1).to(device).eval()
    sampler = PackedGraphInference(actor, bf16)
    raw = observations()
    saved = []
    for i, size in enumerate((8, 1, 3, 8, 3, 1, 2, 5)):
        # Mix rows, branch masks, parameter updates and an uncached tail shape.
        frames = np.roll(raw, i, axis=0)[:size]
        actor.value_coop_head.bias.add_(0.25)
        torch.manual_seed(i + 3837)
        a, lp, vs, vd = sampler.sample(frames, device)
        expected = a.cpu().numpy(), torch.stack((lp, vs, vd), dim=-1).float().cpu().numpy()
        expected_rng = torch.cuda.get_rng_state()
        torch.manual_seed(i + 3837)
        actual = _decide(
            actor,
            list(frames),
            device,
            sampler,
            deterministic=False,
            collect=True,
            packed=True,
            bf16=bf16,
        )
        assert torch.equal(expected_rng, torch.cuda.get_rng_state())
        assert actual[0].dtype == np.int64
        saved.append((actual, expected))
    assert len(sampler.cache) == 8
    for actual, expected in saved:
        np.testing.assert_array_equal(actual[0], expected[0])
        np.testing.assert_array_equal(actual[1], expected[1])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
@torch.inference_mode()
def test_sampling_streams_replay_the_same_draws_after_interleaving_and_failure() -> None:
    torch.manual_seed(182)
    device = torch.device("cuda", torch.cuda.current_device())
    actor = StrongholdTacticalPolicy(None, d_model=64, nhead=4, num_layers=1).to(device).eval()
    sampler = PackedGraphInference(actor, False)
    raw, schema = blank(3)
    mask(raw, schema["primary_mask"])[:, :12] = 1
    expected: dict[int, list[NDArray[np.float32]]] = {}
    for group in (0, 1):
        torch.manual_seed(8281 + group)
        expected[group] = [
            sampler.sample_packed(list(raw[:width]), device).copy() for width in (3, 1, 1)
        ]
    assert not np.array_equal(expected[0][0], expected[1][0])
    before = torch.cuda.get_rng_state(device)
    for order in ((1, 0, 0), (0, 1, 0, 1, 1, 0)):
        counts = [0, 0]
        with pytest.raises(ConnectionResetError), _sampling_streams(device, 8281) as select:
            for group in order:
                select(group)
                row = expected[group][counts[group]]
                actual = sampler.sample_packed(list(raw[: len(row)]), device)
                np.testing.assert_array_equal(row, actual)
                counts[group] += 1
            raise ConnectionResetError("lost reply")
        assert torch.equal(torch.cuda.get_rng_state(device), before)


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
def test_row_indices_preserve_padded_tokens_and_gradients(backend: str) -> None:
    device = torch.device(backend)
    torch.manual_seed(103)
    # Both plans retain the global token. Repeated 7s point to the dummy
    # slot. The narrow plan is a strided view into a resident wider table.
    plan = torch.tensor([[0, 2, 4, 7, 7, 7], [0, 3, 7, 7, 7, 7]], device=device)[:, :5]
    values = torch.randn(2, 7, 192, device=device)
    weight = torch.randn_like(values)
    previous = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    results = []
    try:
        torch.use_deterministic_algorithms(True)
        for rows in (None, torch.arange(2, device=device)[:, None]):
            seq = values.clone().requires_grad_(True)
            short = _compact_sequence(seq, plan, rows)
            full = _restore_sequence(short.square(), plan, rows, seq.size(1))
            (grad,) = torch.autograd.grad((full * weight).sum(), seq)
            results.append((short, full, grad))
    finally:
        torch.use_deterministic_algorithms(previous, warn_only=warn_only)
    for expected, actual in zip(*results, strict=True):
        assert torch.equal(expected, actual)
    assert torch.count_nonzero(results[1][2][:, [1, 5, 6]]) == 0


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
def test_actor_embeddings_track_mutations_and_keep_training_lookups(
    backend: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    torch.manual_seed(506)
    device = torch.device(backend)
    policy = StrongholdTacticalPolicy(None, d_model=64, nhead=4, num_layers=1).to(device).eval()
    obs = tac.unpack_tactical_binary_batch(observations(), device)
    names = {name for name in obs if name.endswith("_ids")}
    for name in names:
        obs[name].random_(0, 13)
    called: list[torch.Size] = []
    lookup = policy.entity_emb.forward

    def track(ids: torch.Tensor) -> torch.Tensor:
        called.append(ids.shape)
        return lookup(ids)

    monkeypatch.setattr(policy.entity_emb, "forward", track)
    for omit in (False, True):
        if omit:
            obs.pop("choice_ids")
            names.remove("choice_ids")
        for training in (False, True):
            policy.train(training)
            for grad in (False, True):
                with torch.no_grad():
                    policy.entity_emb.weight.add_(0.25)
                    expected = {name: lookup(obs[name]) for name in names}
                called.clear()
                with torch.set_grad_enabled(grad):
                    actual = policy._entity_vectors(obs, omit)
                assert actual.keys() == names
                assert len(called) == (
                    1 if backend == "cuda" and not grad and not training else len(names)
                )
                for name, v in actual.items():
                    assert v.requires_grad == grad
                    assert torch.equal(v, expected[name])


def test_bucketed_training_preserves_empty_primary_and_padding() -> None:
    raw, layout = blank(3)
    mask(raw, layout["primary_mask"])[:2, 0] = 1
    mask(raw, layout["choice_mask"])[1, :] = 1
    plan = TokenPlan(raw, bucketed=True)
    cpu = torch.device("cpu")
    assert plan.batch(torch.tensor([0]), cpu).shape == (1, 96)
    assert plan.batch(torch.tensor([1, 0]), cpu).shape == (2, 128)
    assert plan.batch(torch.tensor([1, 2]), cpu).shape == (2, TOKENS)
    # Primary fallback enables every action even when no keys are visible.
    expected = 1 + tac.TACTICAL_NUM_TILES + tac.TACTICAL_NUM_SHOP + tac.TACTICAL_NUM_UNITS
    assert (plan.indices[2] < TOKENS).sum() == expected + tac.TACTICAL_NUM_CHOICES
    assert plan.indices[0, -1] == TOKENS


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
@pytest.mark.parametrize(("bf16", "fused"), [(False, False), (True, False), (True, True)])
@pytest.mark.parametrize("max_norm", [None, 0.5])
def test_ppo_graph_switches_widths_and_handles_tails_without_stale_gradients(
    bf16: bool, fused: bool, max_norm: float | None
) -> None:
    if bf16 and not torch.cuda.is_bf16_supported():
        pytest.skip("BF16 unavailable")
    torch.manual_seed(97)
    device = torch.device("cuda")
    if fused:
        _require_nvrtc()
        if torch.cuda.get_device_capability(device)[0] < 8:
            pytest.skip("Fused BF16 unavailable")
    actor = StrongholdTacticalPolicy(
        None, d_model=192 if fused else 64, nhead=4, num_layers=2 if fused else 1
    ).to(device)
    other = deepcopy(actor)
    if fused:
        enable_fused_training(other)
        assert other._fused_training
        for cache in (True, False):
            assert not bf16_sampling_actor(other, fused=cache)._fused_training
    graph = TrainingGraph(other, 8)
    for n, choices in [(8, 0), (8, 64), (8, 0), (8, 64), (3, 0), (8, 64), (8, 0)]:
        raw = observations()[:n].copy()
        layout = tac.unpack_tactical_binary_batch(raw, torch.device("cpu"))
        mask(raw, layout["choice_mask"])[:, :choices] = 1
        obs = tac.unpack_tactical_binary_batch(raw, device)
        obs["encoder_indices"] = TokenPlan(raw, bucketed=True).batch(torch.arange(n), device)
        with torch.no_grad():
            actions, lp, *_ = actor(obs, deterministic=True)
        inputs = actions, lp, torch.randn(n, device=device), torch.randn(n, 2, device=device)
        actor.zero_grad(set_to_none=True)
        other.zero_grad(set_to_none=True)
        reference = backward(actor, obs, *inputs, bf16, 0.008)
        if max_norm is not None:
            torch.nn.utils.clip_grad_norm_(actor.parameters(), max_norm, error_if_nonfinite=True)
        actual = graph.run(obs, inputs, bf16, 0.008, max_norm=max_norm)
        torch.testing.assert_close(actual, reference)
        with torch.no_grad():
            for a, b in zip(actor.parameters(), other.parameters(), strict=True):
                torch.testing.assert_close(a.grad, b.grad)
                if a.grad is not None and b.grad is not None:
                    a.add_(a.grad, alpha=-0.01)
                    b.add_(b.grad, alpha=-0.01)
    assert sum(v is not None for v in graph._captures.values()) == 2


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_ppo_graph_rejects_nonfinite_gradients_before_the_optimizer_step() -> None:
    torch.manual_seed(907)
    device = torch.device("cuda")
    actor = StrongholdTacticalPolicy(None, d_model=64, nhead=4, num_layers=1).to(device)
    graph = TrainingGraph(actor, 8)
    obs = tac.unpack_tactical_binary_batch(observations(), device)
    optimizer = torch.optim.AdamW(actor.parameters())
    with torch.no_grad():
        actions, lp, *_ = actor(obs, deterministic=True)
    adv = torch.randn(8, device=device)
    targets = torch.randn(8, 2, device=device)

    def run(target: torch.Tensor) -> None:
        optimizer.zero_grad(set_to_none=True)
        graph.run(obs, (actions, lp, adv, target), False, 0.008, max_norm=0.5)

    run(targets)
    run(targets)
    for value in (float("nan"), float("inf")):
        with pytest.raises(RuntimeError, match="non-finite"):
            run(torch.full_like(targets, value))
            optimizer.step()
        assert not optimizer.state
    run(targets)
    norm = torch.nn.utils.clip_grad_norm_(actor.parameters(), 1.0, error_if_nonfinite=True)
    assert 0 < norm.item() <= 0.50001


@torch.inference_mode()
def test_greedy_heads_match_all_components_of_rollout() -> None:
    torch.manual_seed(183)
    actor = StrongholdTacticalPolicy(None, d_model=64, nhead=4, num_layers=1).eval()
    raw = observations()
    obs = tac.unpack_tactical_binary_batch(raw, torch.device("cpu"))
    for seed in (559, 786):
        torch.manual_seed(seed)
        sampled = actor(obs)
        state = torch.get_rng_state()
        torch.manual_seed(seed)
        for result, index in zip(sample_scores(actor, obs), [0, 1, 3, 4], strict=True):
            torch.testing.assert_close(result, sampled[index], rtol=0, atol=0)
        assert torch.equal(state, torch.get_rng_state())
    expected = actor(obs, deterministic=True)
    actual = greedy_scores(actor, obs)
    for result, index in zip(actual, [0, 1, 3, 4], strict=True):
        torch.testing.assert_close(result, expected[index], rtol=0, atol=0)
    small = np.empty((len(raw), 48), dtype=np.int64)
    assert plan_tokens(raw, small)
    obs["encoder_indices"] = torch.from_numpy(small)
    for result, reference in zip(greedy_scores(actor, obs), actual, strict=True):
        torch.testing.assert_close(result, reference, rtol=1e-5, atol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
@torch.inference_mode()
def test_shared_workers_keep_full_width_graphs_separate_for_each_opponent() -> None:
    torch.manual_seed(85)
    device = torch.device("cuda")
    actors = [
        StrongholdTacticalPolicy(None, d_model=64, nhead=4, num_layers=1).to(device).eval()
        for _ in range(2)
    ]
    raw = observations()
    with closing(CompetitiveWorkers(1)) as workers:
        for index, size in [(0, 8), (1, 8), (0, 3), (0, 8), (1, 8)]:
            actor = actors[index]
            actor.value_coop_head.bias.add_(0.25)
            graph = workers.greedy_sampler(actor, False)
            frames = raw[::-1][:size].copy()
            expected = actor(tac.unpack_tactical_binary_batch(frames, device), deterministic=True)
            rng = torch.cuda.get_rng_state()
            actual = graph.sample(frames, device)
            assert torch.equal(torch.cuda.get_rng_state(), rng)
            for result, i in zip(actual, (0, 1, 3, 4), strict=True):
                torch.testing.assert_close(result, expected[i], rtol=0, atol=0)
        assert len(workers.greedy_sampler(actors[0], False).cache) == 2
        assert len(workers.greedy_sampler(actors[1], False).cache) == 1


def equipment_frames() -> tuple[NDArray[np.uint8], int]:
    raw, schema = blank(4)
    width = 1 + tac.TACTICAL_NUM_TILES + 2
    legal = mask(raw, schema["primary_mask"])
    units = mask(raw, schema["unit_mask"])
    units[:, (0, tac.TACTICAL_NUM_PLACE_UNITS)] = 1
    mask(raw, schema["place_tile_mask"])[:, 0, :3] = 1
    mask(raw, schema["equip_target_mask"])[:, 0, 0] = 1
    legal[0, tac.TACTICAL_PLACE_BASE] = 1
    legal[1, tac.TACTICAL_SELL_BENCH_BASE] = 1
    legal[2:, tac.TACTICAL_READY] = 1
    return raw, width


@torch.inference_mode()
def test_no_equipment_graph_requires_both_inactive_primary_ranges() -> None:
    torch.manual_seed(312)
    actor = StrongholdTacticalPolicy(None, d_model=64, nhead=4, num_layers=1).eval()
    raw, width = equipment_frames()
    assert _compact_mode(raw) == "compact" and not _needs_equipment(raw)
    indices = np.empty((len(raw), width), dtype=np.int64)
    assert plan_tokens(raw, indices) and _all_visible(raw, width)
    obs = tac.unpack_tactical_binary_batch(raw, torch.device("cpu"))
    obs["encoder_indices"] = torch.from_numpy(indices)
    control = greedy_scores(actor, obs, mode="compact", all_visible=True)
    actual = greedy_scores(actor, obs, mode="compact", all_visible=True, omit_equipment=True)
    for x, y in zip(actual, control, strict=True):
        torch.testing.assert_close(x, y, rtol=0, atol=0)
    with pytest.raises(ValueError, match="compact evaluation"):
        greedy_scores(actor, obs, omit_equipment=True)
    legal = mask(raw, obs["primary_mask"])
    for start in (tac.TACTICAL_EQUIP_BASE, tac.TACTICAL_DESTROY_EQUIP_BASE):
        for i in range(start, start + tac.TACTICAL_NUM_EQUIP):
            legal[-1, i] = 1
            assert _needs_equipment(raw)
            legal[-1, i] = 0
    legal[-1, tac.TACTICAL_USE_COMMAND] = 1
    assert not _needs_equipment(raw)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
@torch.inference_mode()
def test_equipment_actions_restore_the_full_heads_for_the_whole_batch() -> None:
    torch.manual_seed(318)
    actor = StrongholdTacticalPolicy(None, d_model=64, nhead=4, num_layers=1).cuda().eval()
    raw, width = equipment_frames()
    batches = [raw]
    for action in (tac.TACTICAL_EQUIP_BASE, tac.TACTICAL_DESTROY_EQUIP_BASE):
        batch = raw.copy()
        schema = tac.unpack_tactical_binary_batch(batch, torch.device("cpu"))
        legal = mask(batch, schema["primary_mask"])
        legal[-1] = 0
        legal[-1, action] = 1
        batches.append(batch)
    with closing(PipelinedInference(actor, len(raw), compact=True, token_limit=width)) as sampler:
        for batch in [*batches, raw]:
            sampler.submit(list(batch))
            actions, scores = sampler.receive()
            indices = np.empty((len(batch), width), dtype=np.int64)
            assert plan_tokens(batch, indices)
            obs = tac.unpack_tactical_binary_batch(batch, torch.device("cuda"))
            obs["encoder_indices"] = torch.from_numpy(indices).cuda()
            expected, logp, survival, share = greedy_scores(
                actor, obs, mode="compact", all_visible=True
            )
            np.testing.assert_array_equal(actions, expected.cpu().numpy())
            np.testing.assert_array_equal(
                scores, torch.stack((logp, survival, share), dim=1).cpu().numpy()
            )
        assert sampler.graph_batches == {
            "indexed_compact_visible_no_equip": 2,
            "indexed_compact_visible": 2,
        }


@torch.inference_mode()
def test_graph_specialization_checks_legal_actions_and_visible_keys() -> None:
    torch.manual_seed(19)
    actor = StrongholdTacticalPolicy(None, d_model=64, nhead=4, num_layers=1).eval()
    raw, layout = blank(3)
    legal = mask(raw, layout["primary_mask"])
    choices = mask(raw, layout["choice_mask"])
    assert _compact_mode(raw) == "full"
    legal[:, 65:70] = 1
    choices[:, :2] = 1
    for expected in ("draft", "compact"):
        assert _compact_mode(raw) == expected
        obs = tac.unpack_tactical_binary_batch(raw, torch.device("cpu"))
        fast = greedy_scores(actor, obs, mode=expected)
        for result, ref in zip(fast, greedy_scores(actor, obs), strict=True):
            torch.testing.assert_close(result, ref, rtol=1e-5, atol=1e-5)
        legal[0, 1] = 1
        if expected == "draft":
            assert _compact_mode(raw) == "full"
            legal[:, 65:70] = 0
            legal[:, :4] = 1
            assert _compact_mode(raw) == "full"
            choices[:] = 0
    legal[1] = 0
    assert _compact_mode(raw) == "full"
    legal[1, 0] = 255  # signed -1 still leaves the policy's fallback enabled
    assert _compact_mode(raw) == "full"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
@torch.inference_mode()
def test_alternating_short_and_full_cuda_batches_preserve_slot_ownership() -> None:
    torch.manual_seed(37)
    actor = StrongholdTacticalPolicy(None, d_model=64, nhead=4, num_layers=1).cuda().eval()
    short = observations()
    full = short.copy()
    schema = tac.unpack_tactical_binary_batch(full, torch.device("cpu"))
    mask(full, schema["choice_mask"])[:] = 1
    with closing(PipelinedInference(actor, len(short), token_limit=48)) as sampler:
        sampler.submit(list(short))
        sampler.submit(list(full))
        results = [sampler.receive()]
        sampler.submit(list(short[::-1]))
        results.extend([sampler.receive(), sampler.receive()])
        assert set(sampler.graphs) == {"indexed", "full"}
        for frames, (actions, scores) in zip((short, full, short[::-1]), results, strict=True):
            obs = tac.unpack_tactical_binary_batch(frames.copy(), torch.device("cuda"))
            reference = actor(obs, deterministic=True)
            np.testing.assert_array_equal(actions, reference[0].cpu().numpy())
            expected = torch.stack([reference[k] for k in (1, 3, 4)], dim=1).cpu().numpy()
            np.testing.assert_allclose(scores, expected, rtol=1e-5, atol=1e-5)


def test_fusion_rejects_non_cuda_models_before_compilation() -> None:
    actor = StrongholdTacticalPolicy(None, d_model=64, nhead=4, num_layers=1).eval()
    with pytest.raises(ValueError, match="192-wide"):
        frozen_fp16(actor)
    with pytest.raises(ValueError, match="192-wide"):
        bf16_sampling_actor(actor, fused=True)
    with pytest.raises(ValueError, match="192-wide"):
        enable_fused_training(actor)
    assert not actor._fused_training


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
@torch.inference_mode()
def test_different_draft_and_prep_widths_fall_back_without_reusing_stale_indices() -> None:
    torch.manual_seed(109)
    actor = StrongholdTacticalPolicy(None, d_model=64, nhead=4, num_layers=1).cuda().eval()
    prep = observations()
    layout = tac.unpack_tactical_binary_batch(prep, torch.device("cpu"))
    legal = mask(prep, layout["primary_mask"])
    legal[-1] = 0
    legal[-1, 7] = 1
    draft = prep.copy()
    picks = mask(draft, layout["primary_mask"])
    picks[:] = 0
    picks[:, 64:121] = 1
    mask(draft, layout["choice_mask"])[:, :57] = 1
    overflow = draft.copy()
    for key in ("choice", "bond", "shop", "unit", "teammate", "wave"):
        mask(overflow, layout[key + "_mask"])[:] = 1
    mixed = draft.copy()
    mixed[0] = prep[0]
    batches = [prep, draft, overflow, mixed, prep[::-1], draft[::-1]]
    with closing(
        PipelinedInference(actor, 8, compact=True, token_limit=48, draft_limit=128)
    ) as sampler:
        for first in range(0, len(batches), 2):
            for raw in batches[first : first + 2]:
                sampler.submit(list(raw))
            for raw in batches[first : first + 2]:
                actions, scores = sampler.receive()
                obs = tac.unpack_tactical_binary_batch(raw.copy(), torch.device("cuda"))
                reference = actor(obs, deterministic=True)
                np.testing.assert_array_equal(actions, reference[0].cpu().numpy())
                expected = torch.stack([reference[k] for k in (1, 3, 4)], dim=1).cpu().numpy()
                np.testing.assert_allclose(scores, expected, rtol=1e-5, atol=1e-5)
        assert sampler.graph_batches == {
            "indexed_compact": 2,
            "indexed_draft": 2,
            "draft": 1,
            "full": 1,
        }


def _require_nvrtc() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    if not hasattr(torch.cuda, "_compile_kernel") or torch.version.hip:
        pytest.skip("PyTorch NVRTC support unavailable")
    from torch.utils.cpp_extension import CUDA_HOME

    if sys.platform != "win32" and CUDA_HOME is None:
        pytest.skip("NVRTC include root not configured")


@pytest.mark.parametrize("with_choices", [False, True])
@torch.inference_mode()
def test_fused_token_gather_preserves_positions_and_padding(with_choices: bool) -> None:
    _require_nvrtc()
    torch.manual_seed(11)
    actor = StrongholdTacticalPolicy(None, d_model=192, nhead=6, num_layers=1).cuda().eval()
    stack = frozen_fp16(actor)._fused_stack
    assert isinstance(stack, _FusedStack)
    counts = (1, 36, 26, 5, 23, 64, 3, 16)
    types = actor.type_emb.weight
    pos = actor.tile_pos_emb
    projections = []
    assembled = []
    for k, size in enumerate(counts):
        if k == 5 and not with_choices:
            continue
        x = torch.randn((3, size, 192), device="cuda", dtype=torch.float16)
        projections.append(x)
        assembled.append((x + pos if k == 1 else x) + types[k])
    seq = torch.cat(assembled, dim=1)
    width = seq.size(1)
    # Visit all slot boundaries. Include repeated padding and plans wider
    # than the choice-free sequence, as well as different index strides.
    plan = torch.arange(TOKENS, device="cuda").expand(3, -1).clone()
    plan[1] += 1
    plan[2] = torch.randint(width + 1, (TOKENS,), device="cuda")
    plan.clamp_max_(width)
    for ids in (plan, plan[:, :73], plan[:, ::2], plan[:1].expand(3, -1)):
        actual = stack.gather_tokens(projections, ids, types, pos)
        torch.testing.assert_close(actual, _compact_sequence(seq, ids, None), rtol=0, atol=0)
    with pytest.raises(ValueError, match="layout"):
        stack.gather_tokens(projections, plan.int(), types, pos)
    with pytest.raises(ValueError, match="shape"):
        stack.gather_tokens([projections[1], *projections[1:]], plan, types, pos)
    with pytest.raises(ValueError, match="alignment"):
        stack.gather_tokens([projections[0].float(), *projections[1:]], plan, types, pos)


@torch.inference_mode()
def test_fused_residual_and_swiglu_and_frozen_graph() -> None:
    _require_nvrtc()
    torch.manual_seed(811)
    actor = StrongholdTacticalPolicy(None, d_model=192, nhead=6, num_layers=2).cuda().eval()
    block = actor.blocks[0]
    assert isinstance(block, FlashEntityBlock)
    original = block.qkv.weight
    saved = original.clone()
    with (
        closing(PipelinedInference(actor, 8, precision="fp16", token_limit=48)) as dense,
        closing(
            PipelinedInference(actor, 8, precision="fp16", token_limit=48, fused_cuda=True)
        ) as fast,
    ):
        stack = fast.actor._fused_stack
        assert isinstance(stack, _FusedStack) and len(actor.blocks) == 2
        assert original.dtype == torch.float32 and original.requires_grad
        assert not any(p.requires_grad for p in fast.actor.parameters())
        norm = RMSNorm(192).cuda()
        norm.weight.uniform_(0.7, 1.3)
        x = torch.randn((137, 192), device="cuda")
        y = torch.randn_like(x, dtype=torch.float16)
        torch.testing.assert_close(stack.first_norm(x, norm), norm(x).half(), rtol=0, atol=0)
        stack.final_norm.weight.uniform_(0.7, 1.3)
        torch.testing.assert_close(stack.last_norm(x, y), stack.final_norm(x + y), rtol=0, atol=0)
        stack.final_norm.weight.copy_(actor.final_norm.weight)
        residual, scaled = stack.add_norm(x, y, norm)
        torch.testing.assert_close(residual, x + y, rtol=0, atol=0)
        torch.testing.assert_close(scaled, norm(x + y).half(), rtol=0, atol=0)
        private_x, private_y = x.clone(), y.clone()
        inplace = stack.add_norm(private_x, private_y, norm, reuse=True)
        assert inplace[0] is private_x and inplace[1] is private_y
        torch.testing.assert_close(inplace, (residual, scaled), rtol=0, atol=0)
        # A second forward must still see the original input residual.
        state = torch.randn((3, 72, 192), device="cuda")
        before = state.clone()
        one, _ = stack.forward(state, None)
        two, _ = stack.forward(state, None)
        torch.testing.assert_close(state, before, rtol=0, atol=0)
        torch.testing.assert_close(one, two, rtol=0, atol=0)
        for n in (1, 3, 4, 781, 1023, 1024, 1025, 3072):
            gate = torch.randn(n, device="cuda", dtype=torch.float16)
            up = torch.randn_like(gate)
            torch.testing.assert_close(
                stack.silu_mul(gate, up), torch.nn.functional.silu(gate) * up, rtol=0, atol=0
            )
            target = up.clone()
            assert stack.silu_mul(gate, target, reuse_up=True) is target
            torch.testing.assert_close(target, torch.nn.functional.silu(gate) * up, rtol=0, atol=0)
        # Exercise both half lanes, including subnormals and exceptional inputs.
        bits = torch.arange(-32768, 32768, device="cuda", dtype=torch.int32)
        values = bits.short().view(torch.float16)
        factors = torch.randn_like(values)
        torch.testing.assert_close(
            stack.silu_mul(values, factors),
            torch.nn.functional.silu(values) * factors,
            rtol=0,
            atol=0,
            equal_nan=True,
        )
        with pytest.raises(ValueError, match="192-wide"):
            stack.first_norm(x, RMSNorm(191).cuda())
        with pytest.raises(ValueError, match="shaped"):
            stack.last_norm(x, y[:1])
        with pytest.raises(ValueError, match="alignment"):
            stack.add_norm(x, y.float(), norm)
        with pytest.raises(ValueError, match="alignment"):
            stack.silu_mul(gate[1:], up[1:])
        frames = observations()
        for sampler in (fast, dense):
            sampler.submit(list(frames))
            sampler.submit(list(frames[::-1]))
        for _ in range(2):
            for a, b in zip(dense.receive(), fast.receive(), strict=True):
                np.testing.assert_array_equal(a, b)
        torch.testing.assert_close(original, saved, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
@pytest.mark.parametrize("greedy", [False, True])
@torch.inference_mode()
def test_staged_readback_keeps_worker_groups_independent(greedy: bool) -> None:
    torch.manual_seed(796)
    device = torch.device("cuda", torch.cuda.current_device())
    actor = StrongholdTacticalPolicy(None, d_model=64, nhead=4, num_layers=1).to(device).eval()
    sampler = PackedGraphInference(actor, False, deterministic=greedy)
    frames = list(observations())
    batches = [frames[:3], frames[-3:], frames[:1]]
    torch.manual_seed(98)
    expected = [sampler.sample_packed(rows, device).copy() for rows in batches]
    rng = torch.cuda.get_rng_state()
    torch.manual_seed(98)
    # Reuse one captured graph on two groups, then capture another size
    # before either worker has handled the first result.
    pending = [sampler._enqueue_group(rows, device, i) for i, rows in enumerate(batches)]
    assert torch.equal(rng, torch.cuda.get_rng_state())
    assert len({slot.output.data_ptr() for slot in pending}) == len(pending)
    for i in (2, 0, 1):
        pending[i].ready.synchronize()
        np.testing.assert_array_equal(pending[i].rows, expected[i])
    saved = pending[1].rows.copy()
    # Simulate an uncollected, cancelled worker and a smaller retry.
    sampler._enqueue_group(frames[:3], device, 0)
    torch.manual_seed(754)
    reference = sampler.sample_packed(frames[:1], device).copy()
    torch.manual_seed(754)
    retry = sampler._enqueue_group(frames[:1], device, 0)
    assert retry is pending[0]
    retry.ready.synchronize()
    np.testing.assert_array_equal(retry.rows[:1], reference)
    np.testing.assert_array_equal(pending[1].rows, saved)
