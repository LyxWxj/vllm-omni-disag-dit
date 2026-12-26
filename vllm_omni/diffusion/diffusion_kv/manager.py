# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable, Iterable, Iterator, Sequence
from contextlib import contextmanager
from typing import TypeVar, cast

from vllm.utils.hashing import get_hash_fn_by_name
from vllm.v1.core.kv_cache_manager import KVCacheBlocks, KVCacheManager
from vllm.v1.core.kv_cache_utils import KVCacheBlock
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.request import Request

from vllm_omni.diffusion.diffusion_kv.metadata import (
    DiffusionKVMetadata,
    DiffusionKVSequenceMetadata,
)
from vllm_omni.diffusion.diffusion_kv.policy import (
    BlockTable,
    DiffusionKVHistory,
    DiffusionKVSequence,
    NativeSequenceKVPolicy,
)
from vllm_omni.diffusion.diffusion_kv.request import DiffusionKVRequest

HistoryT = TypeVar("HistoryT", bound=DiffusionKVHistory)


class DiffusionKVAdmissionError(ValueError):
    """A request-specific KV admission failure safe to return to the caller."""


class _SequenceRegistry:
    """Reject duplicate activation and stale handles on either side of a dispatch."""

    def __init__(self) -> None:
        self.sequences: dict[str, DiffusionKVSequence] = {}

    def register_sequence(self, sequence: DiffusionKVSequence) -> None:
        if sequence.request_id in self.sequences:
            raise ValueError(f"Diffusion KV request ID {sequence.request_id!r} is already active")
        self.sequences[sequence.request_id] = sequence

    def require_current_sequence(self, sequence: DiffusionKVSequence) -> None:
        """Validate an adapter against the manager's active sequence registry."""
        if self.sequences.get(sequence.request_id) is not sequence:
            raise RuntimeError(f"Diffusion KV request {sequence.request_id!r} has no matching active adapter")


class DiffusionKVSequenceState(_SequenceRegistry):
    """Scheduler-owned native sequence tables."""

    def __init__(self, native_manager: KVCacheManager, allocation_policy: NativeSequenceKVPolicy | None = None) -> None:
        self.native_manager = native_manager
        self._allocation_policy = allocation_policy or NativeSequenceKVPolicy()
        super().__init__()

    def allocate(
        self,
        owner: DiffusionKVSequence,
        num_tokens: int,
        *,
        prefix: tuple[KVCacheBlocks, int] | None = None,
    ) -> bool:
        """Reserve a writable span. False signals temporary pool pressure."""
        if num_tokens <= 0:
            raise ValueError(f"num_tokens must be positive, got {num_tokens}")
        self.require_current_sequence(owner)
        return self._allocation_policy.allocate(self.native_manager, owner, num_tokens, prefix=prefix)

    def block_ids(self, owner: DiffusionKVSequence) -> BlockTable:
        """Return the owner's physical block IDs, grouped in attention order."""
        self.require_current_sequence(owner)
        return self._allocation_policy.block_ids(self.native_manager, owner)

    def _blocks_from_ids(self, block_ids: Iterable[int]) -> list[KVCacheBlock]:
        blocks = self.native_manager.block_pool.blocks
        return [blocks[i] for i in block_ids]

    def retain_blocks(self, block_ids: Sequence[int]) -> None:
        """Keep one reference per page beyond the current reservation."""
        self._allocation_policy.retain_blocks(self.native_manager, self._blocks_from_ids(block_ids))

    def release_blocks(self, block_ids: Iterable[int]) -> None:
        self._allocation_policy.release_blocks(self.native_manager, self._blocks_from_ids(block_ids))

    def release(self, owner: DiffusionKVSequence) -> None:
        self.require_current_sequence(owner)
        self._allocation_policy.release(self.native_manager, owner)
        del self.sequences[owner.request_id]

    def close(self) -> None:
        for sequence in tuple(self.sequences.values()):
            self.release(sequence)


class DiffusionKVWorkerState(_SequenceRegistry):
    """Logical views over the Scheduler's pages, scoped to a single Worker.

    Integers in a table remain live until their window, segment or ring
    retires. During a dispatch the only writable slots are those in its
    ordered page lists. Standalone execution and warmup use the full layout.
    """

    def __init__(self, config: KVCacheConfig) -> None:
        super().__init__()
        (group,) = config.kv_cache_groups
        self.block_size = group.block_size
        self.num_blocks = config.num_blocks
        self.histories: OrderedDict[str, DiffusionKVHistory] = OrderedDict()
        self.active_histories: dict[str, DiffusionKVHistory] = {}
        self._tables: dict[str, list[int]] = {}
        self._live: set[int] = set()
        self._pages: tuple[int, ...] | dict[str, tuple[int, ...]] | None = None
        self._cursors: dict[str, int] = {}

    @contextmanager
    def bind_pages(self, pages: tuple[int, ...] | dict[str, tuple[int, ...]]) -> Iterator[None]:
        if self._pages is not None:
            raise RuntimeError("Overlapping Scheduler KV dispatches")
        self._pages = pages
        self._cursors.clear()
        try:
            yield
        finally:
            self._pages = None
            self._cursors.clear()

    def get_num_free_blocks(self) -> int:
        return self.num_blocks - 1 - len(self._live)

    def register_sequence(self, sequence: DiffusionKVSequence) -> None:
        super().register_sequence(sequence)
        self._tables[sequence.request_id] = []

    def allocate(self, owner: DiffusionKVSequence, num_tokens: int) -> bool:
        if num_tokens <= 0:
            raise ValueError(f"num_tokens must be positive, got {num_tokens}")
        table = self.block_ids(owner)[0]
        count = -(-(owner.num_computed_tokens + num_tokens) // self.block_size) - len(table)
        if count <= 0:
            return True
        key = ""
        pages: Sequence[int]
        if isinstance(self._pages, dict):
            key = owner.request_id
            if key not in self._pages:
                raise RuntimeError(f"Missing Scheduler KV reservation for {key!r}")
            pages = self._pages[key]
        elif self._pages is None:
            pages = range(1, self.num_blocks)
        else:
            pages = self._pages
        cursor = self._cursors.get(key, 0)
        selected = []
        for offset in range(len(pages)):
            index = (cursor + offset) % len(pages)
            page = pages[index]
            if page in self._live:
                continue
            selected.append(page)
            if len(selected) == count:
                self._cursors[key] = (index + 1) % len(pages)
                self._live.update(selected)
                table.extend(selected)
                return True
        if self._pages is not None:
            raise RuntimeError(f"Scheduler KV reservation exhausted for {owner.request_id!r}, need {count} pages")
        return False

    def block_ids(self, owner: DiffusionKVSequence) -> BlockTable:
        self.require_current_sequence(owner)
        return (self._tables[owner.request_id],)

    def retire_range(self, owner: DiffusionKVSequence, start: int, end: int) -> None:
        table = self.block_ids(owner)[0]
        end = min(end, len(table))
        if end > start:
            self._live.difference_update(table[start:end])
            table[start:end] = [0] * (end - start)

    def release(self, owner: DiffusionKVSequence) -> None:
        self.require_current_sequence(owner)
        self._live.difference_update(self._tables.pop(owner.request_id))
        del self.sequences[owner.request_id]

    def get_or_create_history(
        self,
        owner: str,
        create: Callable[[], HistoryT],
        *,
        capacity: int | None = None,
        evict: Callable[[str], None] | None = None,
    ) -> HistoryT:
        if not owner:
            raise ValueError(f"Invalid diffusion KV history owner {owner!r}")
        if capacity is not None and capacity <= 0:
            raise ValueError("Diffusion KV history capacity must be positive")
        history = self.histories.get(owner)
        if history is None:
            while capacity is not None and len(self.histories) >= capacity:
                oldest = next(iter(self.histories))
                if oldest in self.active_histories:
                    raise RuntimeError("Cannot evict an active diffusion KV history")
                (evict or self.release_history)(oldest)
                if oldest in self.histories:
                    raise RuntimeError("Diffusion KV eviction did not release its history")
            history = create()
            self.histories[owner] = history
        self.histories.move_to_end(owner)
        return cast(HistoryT, history)

    def activate_history(self, owner: str, history: DiffusionKVHistory) -> None:
        if not owner:
            raise ValueError(f"Invalid diffusion KV history owner {owner!r}")
        if owner in self.active_histories:
            raise RuntimeError(f"Noisy KV owner {owner!r} already has an active request")
        self.histories[owner] = history
        self.active_histories[owner] = history

    def deactivate_history(self, owner: str, history: DiffusionKVHistory) -> None:
        active = self.active_histories.get(owner)
        if active is not None and active is not history:
            raise RuntimeError(f"Noisy KV owner {owner!r} is active in another state")
        self.active_histories.pop(owner, None)

    def forget_history(self, owner: str, history: DiffusionKVHistory) -> None:
        self.deactivate_history(owner, history)
        self.histories.pop(owner, None)

    def finish_request(self, owner: str) -> None:
        history = self.histories.get(owner)
        if history is not None:
            history.finish_request(owner)

    def release_history(self, owner: str) -> None:
        history = self.histories.get(owner)
        if history is None:
            return
        if owner in self.active_histories:
            history.finish_request(owner)
        history.release_history(owner)
        self.forget_history(owner, history)

    def close(self) -> None:
        for owner in tuple(self.histories):
            self.release_history(owner)
        for sequence in tuple(self.sequences.values()):
            self.release(sequence)


class DiffusionKVCacheManager(DiffusionKVSequenceState):
    """Scheduler-owned block reservations and atomic CFG admission."""

    def __init__(
        self,
        kv_cache_config: KVCacheConfig,
        *,
        allocation_policy: NativeSequenceKVPolicy | None = None,
        max_model_len: int | None = None,
        scheduler_block_size: int | None = None,
        hash_block_size: int | None = None,
        max_in_flight_tokens: int | None = None,
        enable_prefix_caching: bool = False,
        prefix_caching_hash_algo: str = "sha256",
    ) -> None:
        self._requests: dict[str, tuple[tuple[DiffusionKVRequest, ...], DiffusionKVMetadata]] = {}
        self._next_allocation_generation = 1
        self.enable_prefix_caching = enable_prefix_caching
        if max_model_len is None or scheduler_block_size is None or hash_block_size is None:
            raise ValueError("Diffusion KV requires max_model_len, scheduler_block_size and hash_block_size")
        if max_model_len <= 0:
            raise ValueError(f"max_model_len must be positive, got {max_model_len}")
        if kv_cache_config.num_blocks <= 0 or not kv_cache_config.kv_cache_groups:
            raise ValueError("Diffusion KVCacheConfig must contain a positive block pool and at least one group")
        if scheduler_block_size <= 0 or hash_block_size <= 0:
            raise ValueError("scheduler_block_size and hash_block_size must be positive")
        if max_in_flight_tokens is not None and max_in_flight_tokens <= 0:
            raise ValueError(f"max_in_flight_tokens must be positive when provided, got {max_in_flight_tokens}")
        self._hash_function = get_hash_fn_by_name(prefix_caching_hash_algo)
        native = KVCacheManager(
            kv_cache_config=kv_cache_config,
            max_model_len=max_model_len,
            scheduler_block_size=scheduler_block_size,
            hash_block_size=hash_block_size,
            max_in_flight_tokens=max_in_flight_tokens,
            enable_caching=enable_prefix_caching,
        )
        super().__init__(native, allocation_policy)
        self.max_model_len = max_model_len
        self.hash_block_size = hash_block_size
        self._empty_pool_num_free_blocks = self.native_manager.block_pool.get_num_free_blocks()

    def finish_request(self, owner: str) -> None:
        if self.has_request(owner):
            self.publish_request(owner)

    def release_history(self, owner: str) -> None:
        self.free_request(owner)

    def _prepare_block_hashes(self, requests: Sequence[DiffusionKVRequest]) -> None:
        if not self.enable_prefix_caching:
            return
        for request in requests:
            request.build_block_hashes(self.hash_block_size, self._hash_function)

    def _clip_computed_blocks(
        self,
        blocks: KVCacheBlocks,
        *,
        hit_len: int,
        cached_prefix_len: int,
    ) -> KVCacheBlocks:
        if cached_prefix_len == hit_len:
            return blocks
        clipped_groups: list[list[KVCacheBlock]] = []
        for group_blocks, cache_group in zip(
            blocks.blocks,
            self.native_manager.kv_cache_config.kv_cache_groups,
            strict=True,
        ):
            block_size = int(cache_group.block_size)
            if cached_prefix_len % block_size:
                raise RuntimeError(
                    "Diffusion prefix hit is not aligned to a native cache group: "
                    f"cached_prefix_len={cached_prefix_len}, block_size={block_size}"
                )
            keep_blocks = cached_prefix_len // block_size
            if keep_blocks > len(group_blocks):
                raise RuntimeError(
                    "Native prefix lookup returned too few blocks for the common CFG boundary: "
                    f"required={keep_blocks}, returned={len(group_blocks)}"
                )
            clipped_groups.append(list(group_blocks[:keep_blocks]))
        return self.native_manager.create_kv_cache_blocks(tuple(clipped_groups))

    @staticmethod
    def _unique_blocks(block_sets: Sequence[KVCacheBlocks]) -> list[KVCacheBlock]:
        unique: dict[int, KVCacheBlock] = {}
        for blocks in block_sets:
            for group in blocks.blocks:
                for block in group:
                    if not block.is_null:
                        unique[id(block)] = block
        return list(unique.values())

    def _get_empty_pool_required_blocks(
        self,
        requests: Sequence[DiffusionKVRequest],
        computed_blocks: Sequence[KVCacheBlocks],
        cached_prefix_len: int,
    ) -> int:
        """Return the minimum physical capacity for one public request.

        Cached CFG rows may point to the same physical blocks. Count those hit
        blocks once, then ask the native coordinator how many additional blocks
        each row needs for its suffix. This gives an admission bound that still
        works for warm requests and does not over-count shared prefix pages.
        """

        coordinator = self.native_manager.coordinator
        unique_hit_blocks = len(self._unique_blocks(computed_blocks))
        suffix_blocks = 0
        for request, hit in zip(requests, computed_blocks, strict=True):
            native_required = coordinator.get_num_blocks_to_allocate(
                request_id=request.request_id,
                num_tokens=request.num_tokens,
                new_computed_blocks=hit.blocks,
                num_encoder_tokens=0,
                total_computed_tokens=cached_prefix_len,
                num_local_computed_tokens=cached_prefix_len,
                num_tokens_main_model=request.num_tokens,
                apply_admission_cap=True,
            )
            evictable_hits = sum(block.ref_cnt == 0 and not block.is_null for group in hit.blocks for block in group)
            suffix_blocks += max(native_required - evictable_hits, 0)
        # ``get_num_blocks_to_allocate`` includes evictable hit pages because
        # the live free-capacity check must first remove them from the free
        # queue. They are already part of the pool's physical capacity, so do
        # not count them a second time in this empty-pool bound.
        return unique_hit_blocks + suffix_blocks

    def next_allocation_generation(self) -> int:
        """Order new allocations and executions that reuse an entire resident table."""
        generation = self._next_allocation_generation
        self._next_allocation_generation += 1
        return generation

    def has_request(self, public_request_id: str) -> bool:
        return public_request_id in self._requests

    def reserve_request(
        self,
        public_request_id: str,
        kv_requests: Sequence[DiffusionKVRequest],
    ) -> DiffusionKVMetadata | None:
        """Reserve all CFG sequences or roll back the complete public request."""

        native = self.native_manager
        if not public_request_id:
            raise ValueError("public_request_id must be non-empty")
        if public_request_id in self._requests:
            raise ValueError(f"Diffusion KV request {public_request_id!r} is already allocated")
        requests = tuple(kv_requests)
        if not requests:
            raise ValueError("Diffusion KV allocation requires at least one sequence")

        sequence_ids = [request.sequence_id for request in requests]
        internal_ids = [request.request_id for request in requests]
        expected_sequence_ids = list(range(len(requests)))
        if sequence_ids != expected_sequence_ids:
            raise ValueError(
                "Diffusion KV requests must be ordered by contiguous sequence_id values: "
                f"expected={expected_sequence_ids}, got={sequence_ids}"
            )
        if len(internal_ids) != len(set(internal_ids)):
            raise ValueError(f"Diffusion KV internal request IDs must be unique, got {internal_ids}")
        conflicts = self.sequences.keys() & internal_ids
        if conflicts:
            raise ValueError(f"Diffusion KV internal request IDs are already allocated: {sorted(conflicts)}")
        for request in requests:
            if request.kv_contexts:
                raise DiffusionKVAdmissionError("independent DiffusionKVContext allocation is not implemented yet")
            if request.seq_len > self.max_model_len:
                raise DiffusionKVAdmissionError(
                    f"Diffusion KV sequence {request.request_id!r} exceeds max_model_len: "
                    f"seq_len={request.seq_len}, max_model_len={self.max_model_len}"
                )

        self._prepare_block_hashes(requests)
        hit_results = [native.get_computed_blocks(cast(Request, request)) for request in requests]
        cached_prefix_len = min(result[1] for result in hit_results)
        computed_blocks = [
            self._clip_computed_blocks(
                result[0],
                hit_len=result[1],
                cached_prefix_len=cached_prefix_len,
            )
            for result in hit_results
        ]
        required_blocks = self._get_empty_pool_required_blocks(
            requests,
            computed_blocks,
            cached_prefix_len,
        )
        if required_blocks > self._empty_pool_num_free_blocks:
            raise DiffusionKVAdmissionError(
                f"Diffusion KV request {public_request_id!r} cannot fit even when the block pool is empty: "
                f"required_blocks={required_blocks}, available_blocks={self._empty_pool_num_free_blocks}; "
                "increase KV cache capacity or reduce the request sequence count/length"
            )

        sequence_metadata: list[DiffusionKVSequenceMetadata] = []
        pinned_blocks = self._unique_blocks(computed_blocks)
        if pinned_blocks:
            # All CFG lookups happen before allocation so they can share one
            # execution boundary. Pin every distinct hit until each native
            # allocation has taken its own reference; otherwise an earlier
            # branch's miss allocation could evict a later branch's hit.
            self._allocation_policy.retain_blocks(native, pinned_blocks)
        try:
            for request, hit, blocks in zip(requests, hit_results, computed_blocks, strict=True):
                self.register_sequence(request)
                request.shared_prefix_boundary = hit[2]
                if not self.allocate(request, request.seq_len - cached_prefix_len, prefix=(blocks, cached_prefix_len)):
                    return None
                request.num_computed_tokens = cached_prefix_len
                sequence_metadata.append(
                    DiffusionKVSequenceMetadata(
                        sequence_id=request.sequence_id,
                        prefix_len=request.prefix_len,
                        target_len=request.target_len,
                        seq_len=request.seq_len,
                        block_ids=self.block_ids(request),
                        cached_prefix_len=cached_prefix_len,
                    )
                )
            metadata = DiffusionKVMetadata(
                request_id=public_request_id,
                allocation_generation=self.next_allocation_generation(),
                sequences=tuple(sequence_metadata),
            )
            self._requests[public_request_id] = (requests, metadata)
            return metadata
        finally:
            if public_request_id not in self._requests:
                for request in reversed(requests):
                    if self.sequences.get(request.request_id) is request:
                        self.release(request)
            if pinned_blocks:
                self._allocation_policy.release_blocks(native, reversed(pinned_blocks))

    def publish_request(self, public_request_id: str) -> None:
        """Publish successfully materialized, block-aligned stable prefixes."""

        if not self.enable_prefix_caching:
            return
        try:
            requests, _ = self._requests[public_request_id]
        except KeyError as exc:
            raise KeyError(f"Diffusion KV request {public_request_id!r} is not allocated") from exc
        for request in requests:
            publishable_prefix_len = min(
                request.prefix_len // self.hash_block_size * self.hash_block_size,
                len(request.block_hashes) * self.hash_block_size,
            )
            if publishable_prefix_len > 0:
                self.native_manager.cache_blocks(cast(Request, request), publishable_prefix_len)

    def get_metadata(self, public_request_id: str) -> DiffusionKVMetadata:
        try:
            return self._requests[public_request_id][1]
        except KeyError as exc:
            raise KeyError(f"Diffusion KV request {public_request_id!r} is not allocated") from exc

    def free_request(self, public_request_id: str) -> None:
        allocation = self._requests.pop(public_request_id, None)
        if allocation is not None:
            for request in reversed(allocation[0]):
                self.release(request)

    def close(self) -> None:
        for public_request_id in tuple(self._requests):
            self.free_request(public_request_id)
        super().close()
