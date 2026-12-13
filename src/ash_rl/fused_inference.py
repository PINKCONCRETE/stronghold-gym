"""Optional FP16/BF16 inference graph implementation for the dense 192-wide actor."""

from __future__ import annotations

import platform
import subprocess
import sys
from collections.abc import Sequence
from copy import deepcopy
from functools import lru_cache
from importlib import import_module
from pathlib import Path
from typing import Any, cast

import torch
from torch import nn

from ash_rl._nvrtc import kernel_source
from ash_rl.models import FlashEntityBlock, RMSNorm, SwiGLUFeedForward
from ash_rl.tactical_model import StrongholdTacticalPolicy


@lru_cache(maxsize=8)
def _kernels(device: torch.device, bf16: bool) -> dict[str, Any]:
    names: tuple[str, ...] = ("first_norm", "add_norm", "last_norm", "silu_mul", "gather_tokens")
    if bf16:
        names += ("training_norm", "merge_grads", "residual_grads", "silu_mul_backward")
    compile_kernel = getattr(torch.cuda, "_compile_kernel", None)
    if compile_kernel is None or torch.version.hip:
        raise RuntimeError("CUDA fusion requires torch.cuda._compile_kernel and NVIDIA NVRTC")
    if bf16 and torch.cuda.get_device_capability(device)[0] < 8:
        raise ValueError("Fused BF16 requires SM 80 or newer")
    with torch.cuda.device(device):
        if platform.system() == "Windows":
            # In-process NVRTC can raise STATUS_INVALID_HANDLE when the host
            # redirects file descriptors. Compile once outside the CUDA worker,
            # then load all entry points into its current device context.
            major, minor = torch.cuda.get_device_capability(device)
            result = subprocess.run(
                [
                    sys.executable,
                    "-I",
                    str(Path(__file__).with_name("_nvrtc.py")),
                    f"{major}{minor}",
                    *(["bf16"] if bf16 else []),
                ],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                timeout=120,
            )
            if result.returncode or not result.stdout.startswith(b"\x7fELF"):
                raise RuntimeError(
                    f"NVRTC compilation failed: {result.stderr.decode(errors='replace')}"
                )
            load = import_module("torch.cuda._utils")._cuda_load_module
            kernels = load(result.stdout, list(names))
            return {name: kernels[name] for name in names}
        source = kernel_source(bf16)
        try:
            return {name: compile_kernel(source, name) for name in names}
        except OSError as exc:
            raise RuntimeError(
                "NVRTC initialization failed. Check CUDA_HOME or disable fused inference."
            ) from exc


def _matrix(tensor: torch.Tensor, dtype: torch.dtype, device: torch.device) -> None:
    # The kernels receive untyped pointers. Check the storage contract once
    # during warmup and capture. Replay uses the same CUDA Graph allocations.
    if (
        tensor.device != device
        or tensor.dtype != dtype
        or not tensor.is_contiguous()
        or tensor.data_ptr() % (4 * tensor.element_size())
        or not 0 < tensor.numel() < 2**31
    ):
        raise ValueError("Unexpected dtype, device, size or alignment for CUDA fusion")


class _FusedStack:
    """A view of a frozen actor. Leave registered module names intact for weight refreshes."""

    def __init__(
        self, layers: nn.ModuleList, final_norm: RMSNorm, device: torch.device, dtype: torch.dtype
    ):
        self.dtype = dtype
        self.layers = layers
        self.device = device
        self.final_norm = final_norm
        self._ops = _kernels(device, dtype == torch.bfloat16)

    def _rows(self, state: torch.Tensor, norm: RMSNorm, update: torch.Tensor | None = None) -> int:
        _matrix(state, torch.float32, self.device)
        _matrix(norm.weight, torch.float32, self.device)
        if state.shape[-1:] != (192,) or norm.weight.shape != (192,):
            raise ValueError("Expected a 192-wide residual and RMSNorm")
        if update is not None:
            _matrix(update, self.dtype, self.device)
            if update.shape != state.shape:
                raise ValueError("Expected equally shaped residual and update")
        return state.numel() // 192

    def gather_tokens(
        self,
        projections: list[torch.Tensor],
        indices: torch.Tensor,
        types: torch.Tensor,
        tile_pos: torch.Tensor,
    ) -> torch.Tensor:
        """Combine type, position and projected rows directly into the compact FP32 residual."""
        if (
            self.layers.training
            or self.final_norm.training
            or torch.is_grad_enabled()
            or torch.cuda.current_device() != self.device.index
        ):
            raise RuntimeError("Fused kernels require inference on the actor's CUDA device")
        if (
            indices.ndim != 2
            or indices.device != self.device
            or indices.dtype != torch.int64
            or len(projections) not in (7, 8)
            or types.shape != (8, 192)
            or tile_pos.shape != (1, 36, 192)
        ):
            raise ValueError("Unexpected layout for fused token gathering")
        _matrix(types, torch.float32, self.device)
        _matrix(tile_pos, torch.float32, self.device)
        batch, width = indices.shape
        nchoices = 64 if len(projections) == 8 else 0
        if not 0 < batch <= 65535 or not 0 < width <= 174:
            raise ValueError("Unexpected compact batch dimensions")
        # Draft and preparation graphs can share an index buffer of the
        # larger width. Preserve this row stride instead of copying each slice.
        if indices.stride(1) != 1 or indices.stride(0) > (2**31 - width) // batch:
            indices = indices.clone(memory_format=torch.contiguous_format)
        layout = (1, 36, 26, 5, 23, nchoices, 3, 16)
        tensors = list(projections)
        if not nchoices:
            tensors.insert(5, tensors[4])  # Never read on the choice-free path.
        for tensor, size in zip(tensors, layout, strict=True):
            if size and tensor.shape != (batch, size, 192):
                raise ValueError("Unexpected projected token shape")
            _matrix(tensor, self.dtype, self.device)
        state = types.new_empty((batch, width, 192))
        self._ops["gather_tokens"](
            grid=((width + 7) // 8, batch, 1),
            block=(128, 1, 1),
            args=[*tensors, types, tile_pos, indices, state, width, indices.stride(0), nchoices],
        )
        return state

    def first_norm(self, state: torch.Tensor, norm: RMSNorm) -> torch.Tensor:
        rows = self._rows(state, norm)
        normalized = torch.empty_like(state, dtype=self.dtype)
        self._ops["first_norm"](
            grid=((rows + 3) // 4, 1, 1),
            block=(128, 1, 1),
            args=[state, norm.weight, normalized, rows, float(norm.eps)],
        )
        return normalized

    def add_norm(
        self, state: torch.Tensor, update: torch.Tensor, norm: RMSNorm, *, reuse: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor]:
        rows = self._rows(state, norm, update)
        residual = state if reuse else torch.empty_like(state)
        normalized = update if reuse else torch.empty_like(update)
        self._ops["add_norm"](
            grid=((rows + 3) // 4, 1, 1),
            block=(128, 1, 1),
            args=[state, update, norm.weight, residual, normalized, rows, float(norm.eps)],
        )
        return residual, normalized

    def last_norm(self, state: torch.Tensor, update: torch.Tensor) -> torch.Tensor:
        norm = self.final_norm
        rows = self._rows(state, norm, update)
        normalized = torch.empty_like(state)
        self._ops["last_norm"](
            grid=((rows + 3) // 4, 1, 1),
            block=(128, 1, 1),
            args=[state, update, norm.weight, normalized, rows, float(norm.eps)],
        )
        return normalized

    def silu_mul(
        self, gate: torch.Tensor, up: torch.Tensor, *, reuse_up: bool = False
    ) -> torch.Tensor:
        _matrix(gate, self.dtype, self.device)
        _matrix(up, self.dtype, self.device)
        if gate.shape != up.shape:
            raise ValueError("Expected equally shaped SwiGLU projections")
        out = up if reuse_up else torch.empty_like(gate)
        n = out.numel()
        self._ops["silu_mul"](
            grid=((n + 1023) // 1024, 1, 1), block=(256, 1, 1), args=[gate, up, out, n]
        )
        return out

    def forward(
        self, state: torch.Tensor, mask: torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if (
            self.layers.training
            or self.final_norm.training
            or torch.is_grad_enabled()
            or torch.cuda.current_device() != self.device.index
        ):
            raise RuntimeError("Fused kernels require inference on the actor's CUDA device")
        layers = cast(Sequence[FlashEntityBlock], self.layers)
        h = self.first_norm(state, layers[0].norm1)
        for i, block in enumerate(layers):
            projected = block.attend(h, mask)
            # The first residual belongs to the caller. Later residuals and
            # projections are private temporaries, consumed on this stream.
            state, h = self.add_norm(state, projected, block.norm2, reuse=i > 0)
            del projected
            ffn = block.ffn
            assert ffn is not None
            # Preserve each GEMM's shape. A wider projection can change the sampled action.
            update = ffn.down_proj(self.silu_mul(ffn.gate_proj(h), ffn.up_proj(h), reuse_up=True))
            if i + 1 < len(layers):
                state, h = self.add_norm(state, update, layers[i + 1].norm1, reuse=True)
            else:
                state = self.last_norm(state, update)
            del update
        return state, state.new_zeros((), dtype=torch.float32)


def _validate_model(actor: StrongholdTacticalPolicy, dtype: torch.dtype) -> torch.device:
    device = next(actor.parameters()).device
    if (
        device.type != "cuda"
        or (actor.training and dtype == torch.float16)
        or actor.d_model != 192
        or actor.num_experts > 1
        or not isinstance(actor.final_norm, RMSNorm)
        or not actor.blocks
        or any(p.device != device or p.dtype != torch.float32 for p in actor.parameters())
        or any(
            not isinstance(block, FlashEntityBlock)
            or not isinstance(block.ffn, SwiGLUFeedForward)
            or not isinstance(block.norm1, RMSNorm)
            or not isinstance(block.norm2, RMSNorm)
            for block in actor.blocks
        )
    ):
        raise ValueError(
            "Fusion needs a dense 192-wide FP32 actor on CUDA (evaluation mode for FP16)"
        )
    return device


def _frozen(actor: StrongholdTacticalPolicy, dtype: torch.dtype) -> StrongholdTacticalPolicy:
    """Copy the actor so capture cannot change the trainer's weights or module tree."""
    device = _validate_model(actor, dtype)
    model = deepcopy(actor).requires_grad_(False).eval()
    model._fused_training = False
    for layer in model.modules():
        if isinstance(layer, nn.Linear):
            layer.to(dtype=dtype)
    model._fused_stack = _FusedStack(model.blocks, model.final_norm, device, dtype)
    return model


def frozen_fp16(actor: StrongholdTacticalPolicy) -> StrongholdTacticalPolicy:
    return _frozen(actor, torch.float16)


def frozen_bf16(actor: StrongholdTacticalPolicy) -> StrongholdTacticalPolicy:
    """Build a refreshable inference copy of the FP32 learner."""
    return _frozen(actor, torch.bfloat16)
