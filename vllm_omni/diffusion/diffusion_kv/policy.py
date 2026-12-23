# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

from typing import Protocol, TypeAlias, cast

from vllm.v1.core.kv_cache_manager import KVCacheBlocks, KVCacheManager
from vllm.v1.request import Request

from vllm_omni.core.sched.utils import free_kv_blocks_in_physical_order
from vllm_omni.diffusion.diffusion_kv.lifecycle import KVCacheLifecycle
from vllm_omni.diffusion.diffusion_kv.request import DiffusionKVRequest


class DiffusionKVSequence(Protocol):
    request_id: str

    @property
    def num_computed_tokens(self) -> int: ...


DiffusionKVHistory: TypeAlias = KVCacheLifecycle[str]
VersionKey: TypeAlias = tuple[str, int, int, int]  # owner, chunk, denoise step, transformer layer
BlockOwner: TypeAlias = DiffusionKVSequence | VersionKey
BlockTable: TypeAlias = tuple[list[int], ...]


class DiffusionKVAllocationPolicy(Protocol):
    """Own the allocation primitives used by the shared cache manager."""

    supports_request_reservations: bool

    def bind(self, cache: KVCacheManager) -> None: ...

    def register_sequence(self, sequence: DiffusionKVSequence) -> None: ...

    def validate_owner(self, owner: BlockOwner, sequences: dict[str, DiffusionKVSequence]) -> None: ...

    def allocate(
        self,
        owner: BlockOwner,
        num_tokens: int,
        *,
        prefix: tuple[KVCacheBlocks, int] | None = None,
    ) -> bool: ...

    def block_ids(self, owner: BlockOwner) -> BlockTable: ...

    def release(self, owner: BlockOwner) -> str | None: ...

    def owner_layer(self, owner: BlockOwner) -> int: ...

    def close(self) -> None: ...


class NativeSequenceKVPolicy:
    """Use vLLM's sequence allocator for diffusion request and stream owners."""

    supports_request_reservations = True

    def __init__(self) -> None:
        self._cache: KVCacheManager | None = None

    def bind(self, cache: KVCacheManager) -> None:
        if self._cache is not None and self._cache is not cache:
            raise RuntimeError("Native sequence KV policy is already bound to another cache")
        self._cache = cache

    def _require_cache(self) -> KVCacheManager:
        if self._cache is None:
            raise RuntimeError("Native sequence KV policy is not bound to a cache")
        return self._cache

    def register_sequence(self, sequence: DiffusionKVSequence) -> None:
        del sequence

    def validate_owner(self, owner: BlockOwner, sequences: dict[str, DiffusionKVSequence]) -> None:
        if isinstance(owner, tuple):
            raise TypeError("Native sequence allocation does not accept version-slot owners")
        if sequences.get(owner.request_id) is not owner:
            raise RuntimeError(f"Diffusion KV request {owner.request_id!r} has no matching active adapter")

    def allocate(
        self,
        owner: BlockOwner,
        num_tokens: int,
        *,
        prefix: tuple[KVCacheBlocks, int] | None = None,
    ) -> bool:
        if isinstance(owner, tuple):
            raise TypeError("Native sequence allocation does not accept version-slot owners")
        computed_blocks, cached_tokens = prefix if prefix is not None else (None, 0)
        cache = self._require_cache()
        cache.max_model_len = max(cache.max_model_len, owner.num_computed_tokens + num_tokens)
        blocks = cache.allocate_slots(
            cast(Request, owner),
            num_new_tokens=num_tokens,
            num_new_computed_tokens=cached_tokens,
            new_computed_blocks=computed_blocks,
            delay_cache_blocks=prefix is not None,
            full_sequence_must_fit=prefix is not None,
        )
        return blocks is not None

    def block_ids(self, owner: BlockOwner) -> BlockTable:
        if isinstance(owner, tuple):
            raise TypeError("Native sequence allocation does not accept version-slot owners")
        return self._require_cache().get_block_ids(owner.request_id)

    def release(self, owner: BlockOwner) -> str:
        if isinstance(owner, tuple):
            raise TypeError("Native sequence allocation does not accept version-slot owners")
        if isinstance(owner, DiffusionKVRequest):
            free_kv_blocks_in_physical_order(self._require_cache(), cast(Request, owner))
            owner.num_computed_tokens = 0
            owner.shared_prefix_boundary = 0
        else:
            self._require_cache().free(cast(Request, owner))
        return owner.request_id

    def owner_layer(self, owner: BlockOwner) -> int:
        del owner
        raise TypeError("Native sequence blocks do not have a version-slot owner layer")

    def close(self) -> None:
        return


class DiffusionKVSlotPolicy:
    """A version owns one contiguous block range in its local layer."""

    supports_request_reservations = False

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
        self.granted_starts: dict[VersionKey, int] | None = None
        self._cache: KVCacheManager | None = None

    def bind(self, cache: KVCacheManager) -> None:
        if self._cache is not None and self._cache is not cache:
            raise RuntimeError("Diffusion KV slot policy is already bound to another cache")
        self._cache = cache

    def _require_cache(self) -> KVCacheManager:
        if self._cache is None:
            raise RuntimeError("Diffusion KV slot policy is not bound to a cache")
        return self._cache

    def register_sequence(self, sequence: DiffusionKVSequence) -> None:
        del sequence
        raise RuntimeError("This diffusion KV manager uses version slots")

    def validate_owner(self, owner: BlockOwner, sequences: dict[str, DiffusionKVSequence]) -> None:
        del sequences
        if not isinstance(owner, tuple):
            raise TypeError("Version-slot allocation requires a version-slot owner")

    def allocate(
        self,
        owner: BlockOwner,
        num_tokens: int,
        *,
        prefix: tuple[KVCacheBlocks, int] | None = None,
    ) -> bool:
        if not isinstance(owner, tuple):
            raise TypeError("Version-slot allocation requires a version-slot owner")
        if prefix is not None:
            raise ValueError("Prefix hits require native sequence blocks")
        if num_tokens > self.tokens_per_slot:
            raise ValueError(f"KV version needs {num_tokens} tokens, slot capacity is {self.tokens_per_slot}")
        if self.granted_starts is not None:
            if owner not in self.granted_starts:
                raise RuntimeError(f"Missing Scheduler KV grant for version {owner!r}")
            self.install(owner, self.granted_starts[owner])
            return True
        if owner in self.keys:
            return True
        free = self.free[self.local_layer(owner)]
        if not free:
            return False
        self.keys[owner] = free.pop()
        return True

    def local_layer(self, key: VersionKey) -> int:
        """Map remote versions into the same layer-local pool as their receivers."""
        layer = key[3] - self.layer_offset
        return layer if 0 <= layer < len(self.free) else key[3] % len(self.free)

    def install(self, key: VersionKey, first_block: int) -> None:
        """Bind a specific already-reserved slot, including a retained version."""
        slot, offset = divmod(first_block, self.blocks_per_slot)
        if offset or not 0 <= slot < self.capacity:
            raise ValueError(f"Invalid version slot start {first_block}")
        if self.keys.get(key) == slot:
            return
        free = self.free[self.local_layer(key)]
        if key in self.keys or slot not in free:
            raise RuntimeError(f"Conflicting KV grant for version {key!r} at slot {slot}")
        free.remove(slot)
        self.keys[key] = slot

    def slot_blocks(self, slot: int) -> list[int]:
        if not 0 <= slot < self.capacity:
            raise ValueError(f"Slot {slot} is outside [0, {self.capacity})")
        start = slot * self.blocks_per_slot
        return list(range(start, start + self.blocks_per_slot))

    def block_ids(self, owner: BlockOwner) -> BlockTable:
        if not isinstance(owner, tuple):
            raise TypeError("Version-slot allocation requires a version-slot owner")
        blocks = (self.slot_blocks(self.keys[owner]),)
        num_blocks = self._require_cache().kv_cache_config.num_blocks
        if any(block_id >= num_blocks for group in blocks for block_id in group):
            raise RuntimeError("Version-slot block IDs exceed the configured KV cache pool")
        return blocks

    def release(self, owner: BlockOwner) -> None:
        if not isinstance(owner, tuple):
            raise TypeError("Version-slot allocation requires a version-slot owner")
        slot = self.keys.pop(owner, None)
        if slot is not None:
            self.free[self.local_layer(owner)].append(slot)

    def owner_layer(self, owner: BlockOwner) -> int:
        if not isinstance(owner, tuple):
            raise TypeError("Version-slot allocation requires a version-slot owner")
        return self.local_layer(owner)

    def close(self) -> None:
        for key in tuple(self.keys):
            self.release(key)
