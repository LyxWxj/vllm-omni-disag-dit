# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

from typing import Protocol, TypeAlias

from vllm_omni.diffusion.diffusion_kv.lifecycle import KVCacheLifecycle


class DiffusionKVSequence(Protocol):
    request_id: str

    @property
    def num_computed_tokens(self) -> int: ...


DiffusionKVHistory: TypeAlias = KVCacheLifecycle[str]
VersionKey: TypeAlias = tuple[str, int, int, int]  # owner, chunk, denoise step, transformer layer
BlockOwner: TypeAlias = DiffusionKVSequence | VersionKey
BlockTable: TypeAlias = tuple[list[int], ...]


class DiffusionKVSlotPolicy:
    """A version owns one contiguous block range in its local layer."""

    def __init__(
        self, *, capacity: int, num_layers: int, blocks_per_slot: int, block_size: int, layer_offset: int = 0
    ) -> None:
        if min(capacity, num_layers, blocks_per_slot, block_size) <= 0:
            raise ValueError("KV slot capacity, layer count and block dimensions must be positive")
        self.capacity = capacity
        self.blocks_per_slot = blocks_per_slot
        self.tokens_per_slot = blocks_per_slot * block_size
        self.layer_offset = layer_offset
        self.free = [list(range(capacity - 1, -1, -1)) for _ in range(num_layers)]
        self.keys: dict[VersionKey, int] = {}

    def local_layer(self, key: VersionKey) -> int:
        """Map remote versions into the same layer-local pool as their receivers."""
        layer = key[3] - self.layer_offset
        return layer if 0 <= layer < len(self.free) else key[3] % len(self.free)

    def allocate(self, key: VersionKey, num_tokens: int) -> bool:
        if num_tokens > self.tokens_per_slot:
            raise ValueError(f"KV version needs {num_tokens} tokens, slot capacity is {self.tokens_per_slot}")
        if key in self.keys:
            return True
        free = self.free[self.local_layer(key)]
        if not free:
            return False
        self.keys[key] = free.pop()
        return True

    def release(self, key: VersionKey) -> None:
        slot = self.keys.pop(key, None)
        if slot is not None:
            self.free[self.local_layer(key)].append(slot)

    def block_ids(self, key: VersionKey) -> BlockTable:
        return (self.slot_blocks(self.keys[key]),)

    def slot_blocks(self, slot: int) -> list[int]:
        if not 0 <= slot < self.capacity:
            raise ValueError(f"Slot {slot} is outside [0, {self.capacity})")
        start = slot * self.blocks_per_slot
        return list(range(start, start + self.blocks_per_slot))
