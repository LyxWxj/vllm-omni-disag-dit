# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Protocol, TypeAlias, cast

from vllm.v1.core.kv_cache_manager import KVCacheBlocks, KVCacheManager
from vllm.v1.core.kv_cache_utils import KVCacheBlock
from vllm.v1.request import Request

from vllm_omni.core.sched.utils import free_kv_blocks_in_physical_order
from vllm_omni.diffusion.diffusion_kv.lifecycle import KVCacheLifecycle
from vllm_omni.diffusion.diffusion_kv.request import DiffusionKVRequest


class DiffusionKVSequence(Protocol):
    request_id: str

    @property
    def num_computed_tokens(self) -> int: ...


DiffusionKVHistory: TypeAlias = KVCacheLifecycle[str]
BlockTable: TypeAlias = tuple[list[int], ...]


class NativeSequenceKVPolicy:
    """Sequence primitives shared by request, window, segment and ring policies."""

    def allocate(
        self,
        cache: KVCacheManager,
        owner: DiffusionKVSequence,
        num_tokens: int,
        *,
        prefix: tuple[KVCacheBlocks, int] | None = None,
    ) -> bool:
        computed_blocks, cached_tokens = prefix if prefix is not None else (None, 0)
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

    def block_ids(self, cache: KVCacheManager, owner: DiffusionKVSequence) -> BlockTable:
        return cache.get_block_ids(owner.request_id)

    def retain_blocks(self, cache: KVCacheManager, blocks: Sequence[KVCacheBlock]) -> None:
        cache.block_pool.touch(blocks)

    def release_blocks(self, cache: KVCacheManager, blocks: Iterable[KVCacheBlock]) -> None:
        cache.block_pool.free_blocks(blocks)

    def release(self, cache: KVCacheManager, owner: DiffusionKVSequence) -> None:
        if isinstance(owner, DiffusionKVRequest):
            free_kv_blocks_in_physical_order(cache, cast(Request, owner))
            owner.num_computed_tokens = 0
            owner.shared_prefix_boundary = 0
        else:
            cache.free(cast(Request, owner))
