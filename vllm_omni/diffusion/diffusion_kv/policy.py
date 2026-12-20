# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

from collections.abc import Hashable
from typing import Protocol, TypeAlias

from vllm_omni.diffusion.diffusion_kv.lifecycle import KVCacheLifecycle


class DiffusionKVSequence(Protocol):
    request_id: str

    @property
    def num_computed_tokens(self) -> int: ...

    @property
    def num_prompt_tokens(self) -> int: ...


DiffusionKVHistory: TypeAlias = KVCacheLifecycle[str]


class DiffusionKVSlotPolicy:
    def __init__(self, *, capacity: int, num_groups: int, blocks_per_slot: int) -> None:
        if capacity <= 0 or num_groups <= 0 or blocks_per_slot <= 0:
            raise ValueError("Slot capacity, group count and blocks_per_slot must be positive")
        self.capacity = capacity
        self.blocks_per_slot = blocks_per_slot
        self.free = [list(range(capacity - 1, -1, -1)) for _ in range(num_groups)]
        self.keys: dict[Hashable, int] = {}
        self._groups: dict[Hashable, int] = {}

    def allocate(self, key: Hashable, group: int) -> int:
        if not 0 <= group < len(self.free):
            raise ValueError(f"Slot group {group} is outside [0, {len(self.free)})")
        if key in self.keys:
            if self._groups[key] != group:
                raise ValueError("A resident KV slot cannot change its layer group")
            return self.keys[key]
        free = self.free[group]
        if not free:
            raise RuntimeError(f"KV slot pool exhausted on layer={group} (per-layer capacity={self.capacity})")
        slot = free.pop()
        self.keys[key] = slot
        self._groups[key] = group
        return slot

    def release(self, key: Hashable) -> None:
        slot = self.keys.pop(key, None)
        if slot is not None:
            self.free[self._groups.pop(key)].append(slot)

    def block_ids(self, slot: int) -> list[int]:
        if not 0 <= slot < self.capacity:
            raise ValueError(f"Slot {slot} is outside [0, {self.capacity})")
        start = slot * self.blocks_per_slot
        return list(range(start, start + self.blocks_per_slot))
