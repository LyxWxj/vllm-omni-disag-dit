# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Scheduler-owned history references for rank-local streaming diffusion KV."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Protocol

from vllm_omni.diffusion.diffusion_kv.manager import DiffusionKVAdmissionError, DiffusionKVCacheManager
from vllm_omni.diffusion.diffusion_kv.metadata import (
    DiffusionKVCommit,
    DiffusionKVMetadata,
    DiffusionKVSequenceMetadata,
)
from vllm_omni.diffusion.diffusion_kv.request import DiffusionKVRequest

if TYPE_CHECKING:
    from vllm.v1.kv_cache_interface import KVCacheConfig

    from vllm_omni.diffusion.sched.interface import DiffusionSchedulerOutput
    from vllm_omni.diffusion.worker.utils import BaseRunnerOutput


@dataclass(frozen=True)
class DiffusionKVRequirement:
    request_id: str
    owner_id: str
    num_blocks: int
    reuse: bool = False
    temporary: bool = False
    victim: str | None = None


class StreamingKVPolicy(Protocol):
    def requirements(
        self, output: DiffusionSchedulerOutput, history: OrderedDict[str, tuple[int, ...]]
    ) -> list[DiffusionKVRequirement]: ...


@dataclass(frozen=True)
class StreamingKVConfig:
    config: KVCacheConfig
    policy: StreamingKVPolicy
    max_batch_size: int = 1
    dp_rank: int | None = None


class StreamingKVPool:
    """One physical pool. Each retained page has one long-lived native reference."""

    def __init__(self, spec: StreamingKVConfig):
        self.spec = spec
        config = spec.config
        if len(config.kv_cache_groups) != 1:
            raise ValueError("Streaming diffusion KV requires one block group per Worker")
        size = config.kv_cache_groups[0].block_size
        self.manager = DiffusionKVCacheManager(
            config, max_model_len=config.num_blocks * size, scheduler_block_size=size, hash_block_size=size
        )
        self.history: OrderedDict[str, tuple[int, ...]] = OrderedDict()
        self.pending: dict[str, DiffusionKVRequirement] = {}
        self.cancelled: set[str] = set()
        # Keep an immutable record independent of mutable Worker metadata,
        # including when the executor shares the Scheduler's address space.
        self.reservations: dict[str, tuple[int, frozenset[int]]] = {}

    def release(self, owner: str) -> None:
        pages = self.history.pop(owner, ())
        pool = self.manager.native_manager.block_pool
        if pages:
            pool.free_blocks([pool.blocks[i] for i in pages])

    def _reserve(self, target: DiffusionKVRequirement) -> DiffusionKVMetadata:
        manager = self.manager
        rid = target.request_id
        retained = self.history.get(target.victim or target.owner_id, ())
        reusable = retained[: target.num_blocks] if target.reuse else ()
        count = target.num_blocks - len(reusable)
        pages = list(reusable)
        if count:
            length = count * manager.hash_block_size
            sequence = DiffusionKVRequest(rid, sequence_id=0, prefix_len=0, target_len=length, seq_len=length)
            allocation = manager.reserve_request(rid, (sequence,))
            if allocation is None:
                raise DiffusionKVAdmissionError(f"Insufficient KV pages for {rid!r}")
            pages = allocation.sequences[0].block_ids[0] + pages
            generation = allocation.allocation_generation
        else:
            generation = manager.next_allocation_generation()
        length = len(pages) * manager.hash_block_size
        return DiffusionKVMetadata(
            rid,
            generation,
            (DiffusionKVSequenceMetadata(0, 0, length, length, (pages,)),),
            owner_id=target.owner_id,
            retained_block_ids=retained,
            retiring_owner=target.victim,
        )

    def reserve(self, output: DiffusionSchedulerOutput) -> dict[str, DiffusionKVMetadata]:
        if self.pending:
            raise RuntimeError("Previous streaming KV execution has not retired")
        if self.spec.dp_rank is not None and len(output.scheduled_new_reqs) > 1:
            items = output.scheduled_new_reqs
            output = replace(output, scheduled_new_reqs=[items[self.spec.dp_rank % len(items)]])
        targets = self.spec.policy.requirements(output, self.history)
        if [t.request_id for t in targets] != output.scheduled_request_ids:
            raise DiffusionKVAdmissionError("Missing streaming KV requirements for scheduled requests")
        if len({t.owner_id for t in targets}) != len(targets):
            raise DiffusionKVAdmissionError("Duplicate KV owner in streaming diffusion batch")
        self.pending = {t.request_id: t for t in targets}
        temporary = [t for t in targets if t.temporary]
        if len(temporary) <= self.spec.max_batch_size:
            return {t.request_id: self._reserve(t) for t in targets}
        # Serial Cell admission can reuse the same bounded temporary span.
        tables = {t.request_id: self._reserve(t) for t in targets if not t.temporary}
        sizes = sorted((t.num_blocks for t in temporary), reverse=True)
        shared = self._reserve(replace(temporary[0], num_blocks=sum(sizes[: self.spec.max_batch_size])))
        for t in temporary:
            tables[t.request_id] = replace(shared, request_id=t.request_id, owner_id=t.owner_id)
        return tables

    def rollback(self) -> None:
        for rid in self.pending:
            self.manager.free_request(rid)
        self.pending.clear()
        self.cancelled.clear()
        self.reservations.clear()

    def validate(self, metadata: DiffusionKVMetadata, commit: DiffusionKVCommit) -> None:
        target = self.pending[metadata.request_id]
        pages = commit.block_ids
        generation, allowed = self.reservations[metadata.request_id]
        if (
            commit.request_id != target.request_id
            or commit.owner_id != target.owner_id
            or commit.allocation_generation != generation
            or commit.allocation_generation != metadata.allocation_generation
            or any(type(page) is not int for page in pages)
            or len(set(pages)) != len(pages)
            or not allowed.issuperset(pages)
            or (target.temporary and (pages or commit.keep_owner))
        ):
            raise RuntimeError("Invalid streaming KV commit")

    def commit(self, commit: DiffusionKVCommit) -> None:
        target = self.pending[commit.request_id]
        if not commit.admitted:
            return
        if commit.request_id in self.cancelled:
            self.release(target.victim or target.owner_id)
            return
        pool = self.manager.native_manager.block_pool
        owner = target.owner_id
        old = self.history.get(target.victim or owner, ())
        if old == commit.block_ids and target.victim is None and owner in self.history and (old or commit.keep_owner):
            self.history.move_to_end(owner)
            return
        if commit.block_ids:
            pool.touch([pool.blocks[i] for i in commit.block_ids])
        self.release(target.victim or owner)
        if commit.block_ids or commit.keep_owner:
            self.history[owner] = commit.block_ids

    def trim(self, owner: str, retained: tuple[int, ...]) -> None:
        old = self.history.get(owner, ())
        if len(set(retained)) != len(retained) or not set(old).issuperset(retained):
            raise RuntimeError("Invalid retained streaming KV pages after undo")
        pool = self.manager.native_manager.block_pool
        released = set(old).difference(retained)
        if released:
            pool.free_blocks([pool.blocks[i] for i in released])
        if owner in self.history:
            self.history[owner] = retained

    def close(self) -> None:
        self.rollback()
        for owner in tuple(self.history):
            self.release(owner)
        self.manager.close()


class StreamingKVAllocation:
    """Coordinate rank-local native managers as a single admission transaction."""

    def __init__(self, specs: Sequence[StreamingKVConfig]):
        self.pools = [StreamingKVPool(spec) for spec in specs]

    def schedule(self, output: DiffusionSchedulerOutput) -> None:
        if not output.scheduled_request_ids:
            return
        if any(pool.pending for pool in self.pools):
            raise RuntimeError("Previous streaming KV execution has not retired")
        try:
            output.kv_metadata_by_rank = tuple(pool.reserve(output) for pool in self.pools)
            for pool, tables in zip(self.pools, output.kv_metadata_by_rank, strict=True):
                pool.reservations = {
                    rid: (
                        item.allocation_generation,
                        frozenset(item.sequences[0].block_ids[0]).union(item.retained_block_ids),
                    )
                    for rid, item in tables.items()
                }
        except Exception:
            for pool in self.pools:
                pool.rollback()
            raise

    def update(self, output: DiffusionSchedulerOutput, results: BaseRunnerOutput) -> None:
        if not output.kv_metadata_by_rank:
            return
        updates = []
        for rank, (pool, tables) in enumerate(zip(self.pools, output.kv_metadata_by_rank, strict=True)):
            if tables.keys() != pool.pending.keys():
                raise RuntimeError("Mismatched streaming KV dispatch")
            for rid, metadata in tables.items():
                entry = results.get_request_output(rid)
                commits = getattr(results, "kv_commits", ()) or (entry.kv_commits if entry is not None else ())
                if not commits and entry is not None and entry.result is not None:
                    commits = entry.result.kv_commits
                if len(commits) != len(self.pools) or rid not in commits[rank]:
                    # Lost replies cannot establish that Worker transport retired.
                    # Quarantine the outstanding pages until explicit cleanup.
                    raise RuntimeError(f"Missing streaming KV commit for {rid!r}")
                if metadata.request_id != rid:
                    raise RuntimeError("Mismatched streaming KV dispatch")
                commit = commits[rank][rid]
                pool.validate(metadata, commit)
                updates.append((pool, commit))
        for pool, commit in updates:
            pool.commit(commit)
        for pool in self.pools:
            pool.rollback()

    def cancel(self, rid: str) -> None:
        for pool in self.pools:
            target = pool.pending.get(rid)
            if target is not None and target.owner_id == rid:
                pool.cancelled.add(rid)
            elif target is None:
                pool.release(rid)

    def release(self, owner: str) -> None:
        for pool in self.pools:
            pool.release(owner)

    def close(self) -> None:
        for pool in self.pools:
            pool.close()
