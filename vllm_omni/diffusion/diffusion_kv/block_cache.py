# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Worker-local block ownership and reusable K/V tensor views."""

from __future__ import annotations

from collections.abc import Sequence

import torch

from vllm_omni.diffusion.diffusion_kv.layout import DiffusionKVBlockLayout
from vllm_omni.diffusion.diffusion_kv.metadata import DiffusionKVMetadata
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


class DiffusionKVBlockBackend:
    """Own the model's layer/plane storage, including during standalone execution."""

    def __init__(self) -> None:
        self.block_cache: DiffusionKVBlockCache | None = None

    def initialize_block_cache(
        self, layout: DiffusionKVBlockLayout, *, dtype: torch.dtype, device: torch.device | None
    ) -> None:
        if self.block_cache is not None:
            raise RuntimeError("Diffusion KV block cache is already initialized")
        cache = DiffusionKVBlockCache(layout)
        if device is not None:
            cache.allocate_storage(dtype=dtype, device=device, zero_block_ids=(0,))
        self.block_cache = cache
        self._last_generation = 0

    def layer_storage(self, layer: int | str, plane: int = 0) -> DiffusionKVBlockStorage:
        if self.block_cache is None or not isinstance(layer, int):
            raise ValueError("Streaming KV requires a local layer index and initialized storage")
        return self.block_cache.layer_storage(layer, plane)

    def install_block_tables(
        self, metadata: dict[str, DiffusionKVMetadata], *, num_blocks: int, block_size: int
    ) -> dict[str, tuple[int, ...]]:
        """Validate a complete dispatch before advancing its replay watermark."""
        tables = {}
        for rid, item in metadata.items():
            if rid != item.request_id or len(item.sequences) != 1 or len(item.sequences[0].block_ids) != 1:
                raise ValueError("Invalid Scheduler KV metadata")
            if item.allocation_generation <= self._last_generation:
                raise ValueError("Stale Scheduler KV allocation generation")
            seq = item.sequences[0]
            ids = tuple(seq.block_ids[0])
            if any(type(i) is not int or not 0 < i < num_blocks for i in ids) or len(set(ids)) != len(ids):
                raise ValueError("Invalid Scheduler KV page IDs")
            if seq.seq_len != len(ids) * block_size:
                raise ValueError("Invalid Scheduler KV table length")
            tables[rid] = ids
        self._last_generation = max(item.allocation_generation for item in metadata.values())
        return tables

    def release_block_cache(self) -> None:
        self.block_cache = None
