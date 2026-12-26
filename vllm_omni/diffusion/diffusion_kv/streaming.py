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
    undo: bool = False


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
    undo_blocks: int = 0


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
        if pages:
            self.manager.release_blocks(pages)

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

    def requirements(self, output: DiffusionSchedulerOutput) -> list[DiffusionKVRequirement]:
        if self.spec.dp_rank is not None and len(output.scheduled_new_reqs) > 1:
            items = output.scheduled_new_reqs
            output = replace(output, scheduled_new_reqs=[items[self.spec.dp_rank % len(items)]])
        targets = self.spec.policy.requirements(output, self.history)
        if [t.request_id for t in targets] != output.scheduled_request_ids:
            raise DiffusionKVAdmissionError("Missing streaming KV requirements for scheduled requests")
        if len({t.owner_id for t in targets}) != len(targets):
            raise DiffusionKVAdmissionError("Duplicate KV owner in streaming diffusion batch")
        return targets

    def reserve(self, targets: list[DiffusionKVRequirement]) -> dict[str, DiffusionKVMetadata]:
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

    def validate(self, rid: str, commit: DiffusionKVCommit) -> None:
        target = self.pending[rid]
        pages = commit.block_ids
        generation, allowed = self.reservations[rid]
        if (
            commit.request_id != target.request_id
            or commit.owner_id != target.owner_id
            or commit.allocation_generation != generation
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
        owner = target.owner_id
        if not commit.block_ids and not (commit.keep_owner or target.undo):
            self.release(target.victim or owner)
            return
        if target.victim is not None or self.history.get(owner) != commit.block_ids:
            # Keep reused pages live while transferring the old references.
            self.manager.retain_blocks(commit.block_ids)
            old = self.history.pop(target.victim, ()) if target.victim is not None else self.history.get(owner, ())
            self.manager.release_blocks(old)
            self.history[owner] = commit.block_ids
        if not target.undo:
            self.history.move_to_end(owner)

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
        if output.scheduled_request_ids:
            output.kv_metadata_by_rank = self._reserve([pool.requirements(output) for pool in self.pools])

    def reserve_undo(self, owner: str) -> tuple[dict[str, DiffusionKVMetadata], ...]:
        """Stage archived segments without overwriting the current history."""
        requirements = []
        for pool in self.pools:
            count = pool.spec.undo_blocks if owner in pool.history else 0
            requirements.append([DiffusionKVRequirement(owner, owner, count, undo=True)])
        return self._reserve(requirements)

    def _reserve(self, requirements: list[list[DiffusionKVRequirement]]) -> tuple[dict[str, DiffusionKVMetadata], ...]:
        if any(pool.pending for pool in self.pools):
            raise RuntimeError("Previous streaming KV execution has not retired")
        try:
            by_rank = tuple(pool.reserve(targets) for pool, targets in zip(self.pools, requirements, strict=True))
            for pool, tables in zip(self.pools, by_rank, strict=True):
                pool.reservations = {
                    rid: (
                        item.allocation_generation,
                        frozenset(item.sequences[0].block_ids[0]).union(item.retained_block_ids),
                    )
                    for rid, item in tables.items()
                }
            return by_rank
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
                commit = commits[rank][rid]
                if metadata.request_id != rid or metadata.allocation_generation != commit.allocation_generation:
                    raise RuntimeError("Invalid streaming KV commit")
                pool.validate(rid, commit)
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

    def undo(self, owner: str, replies: Sequence[object]) -> None:
        """Validate the entire undo before retiring any rank's history."""
        if len(replies) != len(self.pools):
            raise RuntimeError("Missing rank-local KV undo confirmation")
        updates = []
        frames = set()
        for pool, reply in zip(self.pools, replies, strict=True):
            target = pool.pending.get(owner)
            if target is None or not target.undo:
                raise RuntimeError("Missing streaming KV undo reservation")
            if not isinstance(reply, dict) or "frame_start" not in reply:
                raise RuntimeError("Missing rank-local KV undo confirmation")
            frame = reply["frame_start"]
            if frame is not None and (type(frame) is not int or frame < 0):
                raise RuntimeError("Invalid streaming KV undo frame boundary")
            frames.add(frame)
            if frame is None:
                continue
            commit = reply.get("kv_commit")
            if not isinstance(commit, DiffusionKVCommit) or not commit.admitted:
                raise RuntimeError("Missing rank-local KV undo commit")
            pool.validate(owner, commit)
            updates.append((pool, reply, commit))
        if len(frames) != 1:
            raise RuntimeError("Streaming KV ranks disagree on the undo frame boundary")
        for pool, reply, commit in updates:
            pool.commit(commit)
            reply.pop("kv_commit", None)
        for pool in self.pools:
            pool.rollback()

    def release(self, owner: str) -> None:
        for pool in self.pools:
            # A confirmed close/reset also retires an unconfirmed undo RPC.
            target = pool.pending.get(owner)
            if target is not None and target.undo:
                pool.rollback()
            pool.release(owner)

    def close(self) -> None:
        for pool in self.pools:
            pool.close()
