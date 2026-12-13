"""One row gather per wire section, using the field layout of the frozen decoder."""

import numpy as np
import torch
from numpy.typing import NDArray

from ash_core.tactical_schema import unpack_tactical_binary_batch


class RolloutCache:
    def __init__(
        self, raw: NDArray[np.uint8], device: torch.device, minibatch_capacity: int = 0
    ) -> None:
        fields = unpack_tactical_binary_batch(raw, device)
        # The decoder returns views of exactly three contiguous (rows, columns)
        # tensors. Keep those allocations alive without a second rollout-sized copy.
        self.slabs: dict[torch.dtype, torch.Tensor] = {}
        self.layout = []
        for name, view in fields.items():
            storage = view.untyped_storage()
            width = storage.nbytes() // (view.element_size() * len(raw))
            if view.dtype not in self.slabs:
                self.slabs[view.dtype] = view.as_strided((len(raw), width), (width, 1), 0)
            base = self.slabs[view.dtype]
            if storage.data_ptr() != base.data_ptr() or (len(raw) > 1 and width != view.stride(0)):
                raise ValueError("Tactical decoder changed its rollout storage layout")
            self.layout.append(
                (
                    name,
                    view.dtype,
                    view.shape[1:],
                    (width, *view.stride()[1:]),
                    view.storage_offset(),
                )
            )
        self.capacity = min(minibatch_capacity, len(raw))
        self.buffers = {
            kind: slab.new_empty((self.capacity, slab.size(1)))
            for kind, slab in self.slabs.items()
            if self.capacity
        }

    def gather(self, indices: torch.Tensor) -> dict[str, torch.Tensor]:
        # With preallocation these observations remain valid until the next gather.
        # PPO completes backward before reusing the buffers on the same stream.
        if self.buffers:
            if len(indices) > self.capacity:
                raise ValueError("Minibatch exceeds the allocated rollout gather capacity")
            blocks = {kind: buf[: len(indices)] for kind, buf in self.buffers.items()}
            for kind, slab in self.slabs.items():
                torch.index_select(slab, 0, indices, out=blocks[kind])
        else:
            blocks = {kind: slab.index_select(0, indices) for kind, slab in self.slabs.items()}
        return {
            name: blocks[kind].as_strided((len(indices), *shape), stride, offset)
            for name, kind, shape, stride, offset in self.layout
        }
