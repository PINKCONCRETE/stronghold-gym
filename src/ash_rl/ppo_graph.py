"""Fixed-minibatch PPO forward/backward capture with live FP32 parameters."""

import torch

TensorBatch = tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]


def backward(
    policy: torch.nn.Module,
    obs: dict[str, torch.Tensor],
    actions: torch.Tensor,
    old: torch.Tensor,
    advantage: torch.Tensor,
    target: torch.Tensor,
    bf16: bool,
    entropy_weight: float,
) -> TensorBatch:
    with torch.autocast(
        actions.device.type, dtype=torch.bfloat16, enabled=bf16, cache_enabled=False
    ):
        _, lp, ent, vs, vd, _, _ = policy(obs, actions=actions)
    delta = lp.float() - old
    ratio = delta.exp()
    pg = -torch.minimum(ratio * advantage, ratio.clamp(0.8, 1.2) * advantage).mean()
    values = torch.stack((vs, vd), dim=-1).float()
    critic = 0.5 * (values - target).square().sum(1).mean()
    entropy = ent.float().mean()
    (pg + critic - entropy_weight * entropy).backward()
    return pg.detach(), critic.detach(), entropy.detach(), ((ratio - 1) - delta).detach().sum()


class TrainingGraph:
    """Bounded captures for full minibatches. Tails and new shapes run eagerly."""

    def __init__(self, policy: torch.nn.Module, batch: int) -> None:
        self.policy = policy
        self.batch = batch
        self._captures: dict[tuple[int, bool, float, float | None], _Capture | None] = {}

    def run(
        self,
        obs: dict[str, torch.Tensor],
        values: TensorBatch,
        bf16: bool,
        entropy_weight: float,
        *,
        max_norm: float | None = None,
    ) -> TensorBatch:
        width = obs["encoder_indices"].size(1) if "encoder_indices" in obs else 0
        key = (width, bf16, entropy_weight, max_norm)
        eligible = len(values[0]) == self.batch and width <= 128
        if not eligible or key not in self._captures:
            # Warm each configuration before capture. Never use a graph for a
            # partial batch or bind a new configuration to an existing graph.
            if eligible and len(self._captures) < 2:
                self._captures[key] = None
            outputs = backward(self.policy, obs, *values, bf16, entropy_weight)
            if max_norm is not None:
                torch.nn.utils.clip_grad_norm_(
                    self.policy.parameters(), max_norm, error_if_nonfinite=True
                )
            return outputs
        capture = self._captures[key]
        if capture is None:
            capture = _Capture(self.policy, obs, values, bf16, entropy_weight, max_norm)
            self._captures[key] = capture
        else:
            capture.copy_inputs(obs, values)
        return capture.replay()


class _Capture:
    def __init__(
        self,
        policy: torch.nn.Module,
        obs: dict[str, torch.Tensor],
        values: TensorBatch,
        bf16: bool,
        entropy_weight: float,
        max_norm: float | None,
    ) -> None:
        self.policy = policy
        self.params = tuple(policy.parameters())
        self.finite: torch.Tensor | None = None
        with torch.cuda.device(values[0].device):
            self.obs = {k: v.contiguous().clone() for k, v in obs.items()}
            self.inputs = [v.clone() for v in values]
            self.graph = torch.cuda.CUDAGraph()
            # PyTorch's default capture stream can belong to a different GPU.
            stream = torch.cuda.Stream(device=values[0].device)  # type: ignore[no-untyped-call]
            with torch.cuda.graph(self.graph, stream=stream):
                a, old, adv, target = self.inputs
                self.outputs = backward(
                    self.policy, self.obs, a, old, adv, target, bf16, entropy_weight
                )
                if max_norm is not None:
                    # The eager error check would force a host read during capture.
                    # Keep the norm check in the graph and inspect it before AdamW.
                    norm = torch.nn.utils.clip_grad_norm_(self.params, max_norm)
                    self.finite = torch.isfinite(norm)
            self.grads = [p.grad for p in self.params]

    def copy_inputs(self, obs: dict[str, torch.Tensor], values: TensorBatch) -> None:
        for name, dest in self.obs.items():
            dest.copy_(obs[name])
        for dest, src in zip(self.inputs, values, strict=True):
            dest.copy_(src)

    def replay(self) -> TensorBatch:
        # Eager tails and optimizer.zero_grad(set_to_none=True) detach these references.
        # The captured backward writes into its own fixed-address gradient buffers.
        for param, grad in zip(self.params, self.grads, strict=True):
            param.grad = grad
        self.graph.replay()
        if self.finite is not None and not self.finite.item():
            raise RuntimeError("The total norm of the captured gradients is non-finite")
        return self.outputs
