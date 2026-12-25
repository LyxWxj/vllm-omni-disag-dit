# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Worker-local block ownership and reusable K/V tensor views."""

from __future__ import annotations

from collections.abc import Sequence

import torch

from vllm_omni.diffusion.diffusion_kv.layout import DiffusionKVBlockLayout
from vllm_omni.diffusion.diffusion_kv.storage import DiffusionKVBlockStorage, allocate_layer_storage


class DiffusionKVBlockCache:
    """Plane-major worker storage. Each plane preserves independent layer allocations."""

    def __init__(self, layout: DiffusionKVBlockLayout) -> None:
        self.layout = layout
        self.planes: list[list[DiffusionKVBlockStorage]] = []
        self.key_pools: list[torch.Tensor] = []
        self.value_pools: list[torch.Tensor] = []
        self._flat: list[list[tuple[torch.Tensor, torch.Tensor]]] = []

    def allocate_storage(
        self,
        *,
        dtype: torch.dtype,
        device: torch.device,
        zero_block_ids: Sequence[int] = (),
    ) -> None:
        layout = self.layout
        planes = [
            allocate_layer_storage(
                num_blocks=layout.num_blocks,
                tokens_per_block=layout.tokens_per_block,
                num_layers=layout.num_layers,
                num_heads=layout.num_heads,
                head_dim=layout.head_dim,
                dtype=dtype,
                device=device,
                zero_block_ids=zero_block_ids,
            )
            for _ in range(layout.num_planes)
        ]
        # AR uses the first plane directly. All flat views are static before capture.
        flat = [[layer.slot_views() for layer in layers] for layers in planes]
        self.planes = planes
        self._flat = flat
        self.key_pools = [keys for keys, _ in flat[0]]
        self.value_pools = [values for _, values in flat[0]]

    def layer_storage(self, layer_idx: int, plane: int = 0) -> DiffusionKVBlockStorage:
        return self.planes[plane][layer_idx]

    def slot_views(self, layer_idx: int, plane: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
        return self._flat[plane][layer_idx]
