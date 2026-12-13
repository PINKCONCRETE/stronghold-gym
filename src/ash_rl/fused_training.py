"""BF16 operations for dense, fixed-size PPO graphs. No inference buffer reuse."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, cast

import torch

from ash_rl.fused_inference import _kernels, _matrix, _validate_model
from ash_rl.models import FlashEntityBlock

if TYPE_CHECKING:
    from ash_rl.tactical_model import StrongholdTacticalPolicy


def enable_fused_training(policy: StrongholdTacticalPolicy) -> None:
    """Validate and compile before the first capture, when CUDA work can still be allocated."""
    device = _validate_model(policy, torch.bfloat16)
    if policy.grad_checkpointing or policy._fused_stack is not None:
        raise ValueError("Use a trainable dense model without gradient checkpointing")
    if not hasattr(torch.ops.aten, "_fused_rms_norm_backward"):
        raise RuntimeError("Fused BF16 training needs PyTorch's fused RMSNorm backward")
    _kernels(device, True)
    policy._fused_training = True


def _vectors(kernel: str, *args: torch.Tensor, fp32: tuple[int, ...] = ()) -> None:
    # Vector loads require four aligned, contiguous elements per thread.
    ref = args[0]
    n = ref.numel()
    if n % 4 or torch.cuda.current_device() != ref.device.index:
        raise ValueError("Unexpected vector width or device for BF16 training")
    for index, value in enumerate(args):
        _matrix(value, torch.float32 if index in fp32 else torch.bfloat16, ref.device)
        if value.shape != ref.shape:
            raise ValueError("Mismatched BF16 graph tensors")
    _kernels(ref.device, True)[kernel](
        grid=((n + 1023) // 1024, 1, 1), block=(256, 1, 1), args=[*args, n]
    )


class _GatedProduct(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(gate)
        _vectors("silu_mul", gate, up, out)
        ctx.save_for_backward(gate, up)
        return out

    @staticmethod
    def backward(ctx: Any, grad: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        gate, up = ctx.saved_tensors
        dg, du = torch.empty_like(gate), torch.empty_like(up)
        _vectors("silu_mul_backward", gate, up, grad.contiguous(), dg, du)
        return dg, du


class _ResidualNorm(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any, x: torch.Tensor, update: torch.Tensor, weight: torch.Tensor, eps: float
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        device = x.device
        _matrix(x, torch.float32, device)
        _matrix(update, torch.bfloat16, device)
        _matrix(weight, torch.float32, device)
        if (
            x.shape != update.shape
            or x.shape[-1:] != (192,)
            or weight.shape != (192,)
            or torch.cuda.current_device() != device.index
        ):
            raise ValueError("Expected 192-wide CUDA residuals and RMSNorm")
        state = torch.empty_like(x)
        out = torch.empty_like(update)
        inverse = x.new_empty((*x.shape[:-1], 1))
        rows = x.numel() // 192
        _kernels(device, True)["training_norm"](
            grid=((rows + 3) // 4, 1, 1),
            block=(128, 1, 1),
            args=[x, update, weight, state, out, rows, eps, inverse],
        )
        ctx.save_for_backward(state, inverse, weight)
        ctx.set_materialize_grads(False)
        # Share the normalized input between gate and up. Keep their gradients
        # separate until after the cast to FP32, as in the two autocast linears.
        return state, out, out.view_as(out)

    @staticmethod
    def backward(
        ctx: Any, skip: torch.Tensor | None, grad: torch.Tensor, other: torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, None]:
        x, inverse, weight = ctx.saved_tensors
        if other is None:
            combined = grad.float()
        else:
            combined = torch.empty_like(x)
            _vectors("merge_grads", grad, other, combined, fp32=(2,))
        dx, dw = torch.ops.aten._fused_rms_norm_backward(
            combined, x, [192], inverse, weight, [True, True]
        )
        if skip is None:
            return dx, dx.bfloat16(), dw, None
        state, update = torch.empty_like(x), torch.empty_like(grad)
        _vectors("residual_grads", dx, skip, state, update, fp32=(0, 1, 2))
        return state, update, dw, None


def training_blocks(
    blocks: torch.nn.ModuleList, x: torch.Tensor, mask: torch.Tensor | None
) -> torch.Tensor:
    """Run only during graph capture. Warmup and partial batches use the normal model."""
    layers = cast(Sequence[FlashEntityBlock], blocks)
    h = layers[0].norm1(x)
    for i, layer in enumerate(layers):
        projected = layer.attend(h, mask)
        norm = layer.norm2
        x, gate, up = _ResidualNorm.apply(x, projected, norm.weight, norm.eps)  # type: ignore[no-untyped-call]
        ffn = layer.ffn
        assert ffn is not None
        activation = _GatedProduct.apply(ffn.gate_proj(gate), ffn.up_proj(up))  # type: ignore[no-untyped-call]
        update = ffn.down_proj(activation)
        if i + 1 < len(layers):
            norm = layers[i + 1].norm1
            x, h, _ = _ResidualNorm.apply(x, update, norm.weight, norm.eps)  # type: ignore[no-untyped-call]
        else:
            x = x + update
    return x
