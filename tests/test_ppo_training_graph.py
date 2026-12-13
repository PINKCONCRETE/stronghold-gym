import copy
from typing import Any

import pytest
import torch

from ash_rl.ppo_graph import TrainingGraph, backward


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
@pytest.mark.parametrize("bf16", [False, True])
def test_graph_reuses_updated_parameters_and_restores_its_grads_after_tail(bf16: bool) -> None:
    if bf16 and not torch.cuda.is_bf16_supported():
        pytest.skip("BF16 unavailable")

    class Policy(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.head = torch.nn.Linear(6, 4)

        def forward(
            self, obs: dict[str, torch.Tensor], actions: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int, int]:
            logits = self.head(obs["x"])
            dist: Any = torch.distributions.Categorical(logits=logits.float(), validate_args=False)
            return actions, dist.log_prob(actions), dist.entropy(), logits[:, 0], logits[:, 1], 0, 0

    torch.manual_seed(81)
    eager = Policy().cuda()
    capture = copy.deepcopy(eager)
    graph = TrainingGraph(capture, 8)
    opts = [torch.optim.AdamW(p.parameters(), lr=1e-3, fused=True) for p in (eager, capture)]
    for n in (8, 8, 3, 8, 8, 1, 8):
        obs = {"x": torch.randn(n, 6, device="cuda")}
        inp = (
            torch.randint(4, (n,), device="cuda"),
            torch.randn(n, device="cuda"),
            torch.randn(n, device="cuda"),
            torch.randn(n, 2, device="cuda"),
        )
        for opt in opts:
            opt.zero_grad(set_to_none=True)
        ref = backward(eager, obs, *inp, bf16, 0.008)
        got = graph.run(obs, inp, bf16, 0.008)
        torch.testing.assert_close(got, ref)
        for a, b in zip(eager.parameters(), capture.parameters(), strict=True):
            torch.testing.assert_close(a.grad, b.grad)
        for opt in opts:
            opt.step()
        for a, b in zip(eager.parameters(), capture.parameters(), strict=True):
            torch.testing.assert_close(a, b)
