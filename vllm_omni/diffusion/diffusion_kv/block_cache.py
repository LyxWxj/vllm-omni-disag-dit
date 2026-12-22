# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Worker-local block ownership and reusable K/V tensor views."""

from __future__ import annotations

from collections.abc import Sequence
from typing import cast

import torch

from vllm_omni.diffusion.diffusion_kv.manager import DiffusionKVCacheManager
from vllm_omni.diffusion.diffusion_kv.policy import BlockOwner, BlockTable, VersionKey
from vllm_omni.diffusion.diffusion_kv.storage import DiffusionKVBlockStorage, allocate_layer_storage


class DiffusionKVBlockCache:
    """Bind a manager's block tables to worker-local, layer-local storage.

    Allocation changes ownership inside the existing pools. Tensor allocation
    and zero-copy slot views are prepared once, outside model execution.
    """

    def __init__(self, manager: DiffusionKVCacheManager) -> None:
        self.manager = manager
        self.layers: list[DiffusionKVBlockStorage] = []
        self.key_pools: list[torch.Tensor] = []
        self.value_pools: list[torch.Tensor] = []

    def allocate_storage(
        self,
        *,
        num_blocks: int,
        tokens_per_block: int,
        num_layers: int,
        num_heads: int,
        head_dim: int,
        dtype: torch.dtype,
        device: torch.device,
        zero_block_ids: Sequence[int] = (),
    ) -> None:
        layers = allocate_layer_storage(
            num_blocks=num_blocks,
            tokens_per_block=tokens_per_block,
            num_layers=num_layers,
            num_heads=num_heads,
            head_dim=head_dim,
            dtype=dtype,
            device=device,
            zero_block_ids=zero_block_ids,
        )
        flat = [layer.slot_views() for layer in layers]
        self.layers = layers
        self.key_pools = [keys for keys, _ in flat]
        self.value_pools = [values for _, values in flat]

    def allocate(self, owner: BlockOwner, num_tokens: int) -> bool:
        return self.manager.allocate(owner, num_tokens)

    def block_ids(self, owner: BlockOwner) -> BlockTable:
        return self.manager.block_ids(owner)

    def owner_layer(self, owner: VersionKey) -> int:
        """Return the local storage layer for a version owner."""
        if not isinstance(owner, tuple):
            raise TypeError("owner_layer is only defined for version-slot owners")
        return self.manager.slot_policy.local_layer(owner)

    def owner_span(
        self,
        owner: BlockOwner,
        num_blocks: int,
        *,
        layer_idx: int | None = None,
        group_idx: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Borrow an owner's contiguous physical blocks without a copy.

        Version-slot owners derive their layer from the slot policy. Native
        sequence owners must provide the layer explicitly because one request
        can have a block table for every cache group.
        """
        if num_blocks < 0:
            raise ValueError(f"num_blocks must be non-negative, got {num_blocks}")
        table = self.block_ids(owner)
        if not 0 <= group_idx < len(table):
            raise IndexError(f"block table group {group_idx} is outside [0, {len(table)})")
        blocks = table[group_idx]
        if num_blocks > len(blocks):
            raise IndexError(f"owner has {len(blocks)} blocks, requested {num_blocks}")
        if num_blocks == 0:
            if layer_idx is None:
                layer_idx = self.owner_layer(cast(VersionKey, owner))
            storage = self.layer_storage(layer_idx)
            return storage.keys[:0], storage.values[:0]
        if layer_idx is None:
            layer_idx = self.owner_layer(cast(VersionKey, owner))
        first = blocks[0]
        expected = list(range(first, first + num_blocks))
        if blocks[:num_blocks] != expected:
            raise ValueError("owner block table is not a contiguous physical span")
        return self.block_span(layer_idx, first, num_blocks)

    def copy_into(
        self,
        owner: BlockOwner,
        keys: torch.Tensor,
        values: torch.Tensor,
        *,
        layer_idx: int | None = None,
    ) -> None:
        """Copy a K/V block payload into an owner's physical span."""
        if keys.ndim < 1 or values.ndim < 1 or keys.shape[0] != values.shape[0]:
            raise ValueError("K/V payloads must have the same non-empty block axis")
        target_keys, target_values = self.owner_span(owner, keys.shape[0], layer_idx=layer_idx)
        target_keys.copy_(keys)
        target_values.copy_(values)

    def release(self, owner: BlockOwner) -> None:
        self.manager.release(owner)

    def layer_storage(self, layer_idx: int) -> DiffusionKVBlockStorage:
        return self.layers[layer_idx]

    def block_span(self, layer_idx: int, start_block: int, num_blocks: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Borrow a contiguous physical block range without gathering or copying."""
        storage = self.layer_storage(layer_idx)
        end = start_block + num_blocks
        if start_block < 0 or num_blocks < 0 or end > storage.keys.shape[0]:
            raise IndexError(f"KV block span [{start_block}, {end}) exceeds pool capacity {storage.keys.shape[0]}")
        return storage.keys[start_block:end], storage.values[start_block:end]
