# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Noisy PP attention and transport over shared, chunk-sized sequence blocks."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, ClassVar, cast

import torch
import torch.distributed as dist

from vllm_omni.diffusion.diffusion_kv.block_cache import DiffusionKVBlockCache
from vllm_omni.diffusion.diffusion_kv.layout import DiffusionKVBlockLayout
from vllm_omni.diffusion.distributed.noisy_pipeline_parallel.noisy_pp_plan import (
    PRIOR_HANDOFF_SLOT,
    Cell,
    CellPlan,
    CellSchedule,
    Inflight,
    Ordering,
    RequestKVTransfer,
    union_transfers,
    union_wait_ready,
)
from vllm_omni.experimental.ar_diffusion.kv_cache.lifecycle import KVBackend, KVCacheLifecycle
from vllm_omni.experimental.ar_diffusion.kv_cache.manager import ARDiffusionRequestAdapter, build_diffusion_kv_manager
from vllm_omni.experimental.ar_diffusion.kv_cache.paged import ChunkWindowSpec
from vllm_omni.experimental.ar_diffusion.kv_cache.paged_attention import (
    ARDiffusionPagedLayerInputs,
    _layer_idx_tensor,
)


@dataclass(frozen=True)
class ARDiffusionNoisyKVSpec:
    num_layers: int
    num_kv_heads: int
    head_size: int
    block_size: int
    max_chunk_tokens: int
    max_history_chunks: int
    num_planes: int = 1

    def __post_init__(self) -> None:
        if self.max_history_chunks < 0:
            raise ValueError("max_history_chunks must be non-negative")
        for name in (
            "num_layers",
            "num_kv_heads",
            "head_size",
            "block_size",
            "max_chunk_tokens",
            "num_planes",
        ):
            value = getattr(self, name)
            if value <= 0:
                raise ValueError(f"{name} must be positive, got {value}")
        if self.max_chunk_tokens % self.block_size != 0:
            raise ValueError("max_chunk_tokens must be a multiple of block_size")


@dataclass
class NoisyLayerContext:
    is_ar_diffusion_paged_context: ClassVar[bool] = True
    layer_idx: int
    key_pool: torch.Tensor
    value_pool: torch.Tensor
    block_size: int
    video_slots: torch.Tensor
    block_table: torch.Tensor
    query_start_loc: torch.Tensor
    seq_lens: torch.Tensor
    max_query_len: int
    max_seq_len: int
    seq_len: int
    # Cached paged-attn view (avoids realloc on the hot path).
    _inputs: ARDiffusionPagedLayerInputs | None = None
    _empty_action_slots: ClassVar[dict[tuple[str, int | None], torch.Tensor]] = {}

    def _action_slots(self) -> torch.Tensor:
        dev = self.video_slots.device
        key = (dev.type, dev.index)
        buf = NoisyLayerContext._empty_action_slots.get(key)
        if buf is None or buf.device != dev:
            buf = self.video_slots.new_empty(0, dtype=torch.long)
            NoisyLayerContext._empty_action_slots[key] = buf
        return buf

    def to_layer_inputs(self) -> ARDiffusionPagedLayerInputs:
        if self._inputs is not None:
            return self._inputs
        self._inputs = ARDiffusionPagedLayerInputs(
            layer_idx=_layer_idx_tensor(self.layer_idx),
            key_pool=self.key_pool,
            value_pool=self.value_pool,
            block_size=self.block_size,
            seq_len=self.seq_len,
            video_slots=self.video_slots,
            action_slots=self._action_slots(),
            block_table=self.block_table,
            query_start_loc=self.query_start_loc,
            seq_lens=self.seq_lens,
            max_query_len=self.max_query_len,
            max_seq_len=self.max_seq_len,
        )
        return self._inputs


def _wait_handles(handles: list[Any]) -> None:
    # A coalesced batch may share one work list across multiple receives.
    # Retire successful waits once, keeping unfinished work for cleanup retry.
    while handles:
        handles[-1].wait()
        handles.pop()


def _pg_for_tensor(pp_group: Any, tensor: torch.Tensor) -> Any:
    return pp_group.cpu_group if tensor.is_cpu else pp_group.device_group


def _global_rank(pp_group: Any, group_rank: int) -> int:
    return int(pp_group.ranks[group_rank])


class NoisyKVTransport:
    def __init__(self, cache: NoisyKVCache) -> None:
        self.cache = cache
        self._pending_recv: dict[tuple[str, Cell], tuple[list[Any], int]] = {}
        self._send_handles: list[Any] = []
        self.bytes_sent = 0
        self.bytes_received = 0

    def exchange(
        self,
        transfers: tuple[RequestKVTransfer, ...],
        *,
        rank: int,
        pp_group: Any | None,
    ) -> None:
        """Post P2P on chunk views after this tick's attention has read history."""
        if pp_group is None or getattr(pp_group, "world_size", 1) <= 1:
            return
        self.wait_sends()
        ops: list[dist.P2POp] = []
        receives = []
        sends = []
        for xfer in transfers:
            if rank not in (xfer.src, xfer.dst):
                continue
            key = (xfer.req, xfer.version)
            views = self.cache.chunk_views(*key)
            nbytes = sum(t.numel() * t.element_size() for t in views)
            if xfer.src == rank:
                op, peer = dist.isend, xfer.dst
                sends.append(len(ops))
                self.bytes_sent += nbytes
            else:
                op, peer = dist.irecv, xfer.src
                receives.append((key, len(ops), nbytes))
            for tensor in views:
                ops.append(dist.P2POp(op, tensor, _global_rank(pp_group, peer), _pg_for_tensor(pp_group, tensor)))

        works = list(dist.batch_isend_irecv(ops)) if ops else []
        # Gloo returns one work per op. NCCL can coalesce the entire batch.
        coalesced = len(works) != len(ops)
        for key, index, nbytes in receives:
            self._pending_recv[key] = (works if coalesced else works[index : index + 2], nbytes)
        if sends:
            self._send_handles = works if coalesced else [work for index in sends for work in works[index : index + 2]]

    def wait_sends(self) -> None:
        _wait_handles(self._send_handles)

    def await_ready(self, wanted: frozenset[tuple[str, Cell]]) -> int:
        for key in wanted.intersection(self._pending_recv):
            handles, nbytes = self._pending_recv[key]
            _wait_handles(handles)
            self.cache.publish_sink(*key)
            self.bytes_received += nbytes
            del self._pending_recv[key]
        return len(self._pending_recv)

    def drain(self, owner: str | None = None) -> None:
        self.wait_sends()
        self.await_ready(frozenset(key for key in self._pending_recv if owner is None or key[0] == owner))


@dataclass(frozen=True)
class NoisyKVPolicy:
    """Resolve Cell dependencies into a fixed ring shared across all local layers."""

    schedule: CellSchedule
    chunk_tokens: int
    block_ids: tuple[int, ...]

    @staticmethod
    def required_blocks(schedule: CellSchedule) -> int:
        return schedule.kv_history_chunks + 1 + int(schedule.same_step_has_sink)

    def is_sink(self, cell: Cell) -> bool:
        return self.schedule.same_step_has_sink and cell[:2] == (0, self.schedule.num_denoise_steps)

    def block_id(self, cell: Cell) -> int:
        if self.is_sink(cell):
            return self.block_ids[-1]
        return self.block_ids[cell[0] % (self.schedule.kv_history_chunks + 1)]

    def plane(self, cell: Cell, num_planes: int) -> int:
        if self.schedule.ordering is Ordering.SAME_STEP and not self.is_sink(cell):
            return cell[1] % num_planes
        return 0


class NoisyKVSequence(ARDiffusionRequestAdapter):
    policy: NoisyKVPolicy


class NoisyKVCache:
    def __init__(
        self,
        spec: ARDiffusionNoisyKVSpec,
        *,
        dtype: torch.dtype,
        device: torch.device,
        max_batch_size: int,
        gpu_memory_fraction: float = 1.0,
        available_bytes: int | None = None,
        layer_offset: int = 0,
    ) -> None:
        if not 0.0 < gpu_memory_fraction <= 1.0:
            raise ValueError(f"gpu_memory_fraction must be in (0, 1], got {gpu_memory_fraction}")
        self.spec = spec
        self.max_batch_size = max(1, max_batch_size)
        self.layer_offset = layer_offset
        self.device = torch.device(device)
        # One write, H history chunks and room for an optional fixed clean sink.
        # vLLM reserves one additional null block for the entire rank.
        self.capacity = self.max_batch_size * (spec.max_history_chunks + 2)
        layout = DiffusionKVBlockLayout(
            num_planes=spec.num_planes,
            num_layers=spec.num_layers,
            num_blocks=self.capacity + 1,
            tokens_per_block=spec.max_chunk_tokens,
            num_heads=spec.num_kv_heads,
            head_dim=spec.head_size,
        )
        self.reserved_bytes = layout.nbytes(dtype.itemsize)
        if available_bytes is not None and self.reserved_bytes > (budget := int(available_bytes * gpu_memory_fraction)):
            raise RuntimeError(f"NoisyKV budget too small: budget={budget} required_bytes={self.reserved_bytes}")
        # A native block spans one complete chunk. Only the attention view
        # subdivides it into smaller pages, even after a fragmented grant.
        window = spec.max_history_chunks + 2
        cache_spec = ChunkWindowSpec(
            block_size=spec.max_chunk_tokens,
            chunk_size=spec.max_chunk_tokens,
            window_chunks=window,
            sliding_window=window * spec.max_chunk_tokens,
            num_kv_heads=spec.num_kv_heads,
            head_size=spec.head_size,
            dtype=dtype,
        )
        layer_names = [f"noisy_layer_{i}" for i in range(spec.num_layers)]
        self.cache_manager = build_diffusion_kv_manager(
            cache_spec, layer_names, layout.num_blocks, cache_spec.sliding_window
        )
        self.blocks = DiffusionKVBlockCache(layout)
        self.blocks.allocate_storage(dtype=dtype, device=self.device, zero_block_ids=(0,))
        self.transport = NoisyKVTransport(self)

    def policy(self, req: str) -> NoisyKVPolicy:
        return cast(NoisyKVSequence, self.cache_manager.sequences[req]).policy

    def local_layer(self, cell: Cell) -> int:
        layer = cell[2] - self.layer_offset
        if not 0 <= layer < self.spec.num_layers:
            raise ValueError(f"Cell {cell} is outside the local KV layer range")
        return layer

    def chunk_views(self, req: str, cell: Cell) -> tuple[torch.Tensor, torch.Tensor]:
        policy = self.policy(req)
        layer = self.blocks.layer_storage(self.local_layer(cell), policy.plane(cell, self.spec.num_planes))
        block = policy.block_id(cell)
        return layer.keys[block, : policy.chunk_tokens], layer.values[block, : policy.chunk_tokens]

    def publish_sink(self, req: str, cell: Cell) -> None:
        """Make the fixed clean sink visible in every local step's attention view."""
        if self.spec.num_planes == 1 or not self.policy(req).is_sink(cell):
            return
        block = self.policy(req).block_id(cell)
        keys, values = self.chunk_views(req, cell)
        for plane in range(1, self.spec.num_planes):
            layer = self.blocks.layer_storage(self.local_layer(cell), plane)
            layer.keys[block, : len(keys)].copy_(keys)
            layer.values[block, : len(values)].copy_(values)

    def release_session(self, session_id: str) -> None:
        self.cache_manager.release_history(session_id)


class NoisyKVState(KVBackend[tuple[str, Cell], list[NoisyLayerContext]], KVCacheLifecycle[str]):
    """Per-invocation attention views over session-owned block tables."""

    def __init__(self, cache: NoisyKVCache) -> None:
        self.cache = cache
        self._plans: dict[str, CellPlan] = {}
        self._persistent: set[str] = set()
        self._prepared_tasks: set[tuple[str, Cell]] = set()
        self._inflight: tuple[Inflight, ...] = ()
        self._rank = 0
        self._pp_group: Any | None = None
        self._write_slots_cache: dict[tuple[int, int], torch.Tensor] = {}
        self._query_start_cache: dict[int, torch.Tensor] = {}
        self._block_table_dev: torch.Tensor | None = None
        self._block_table_cpu: torch.Tensor | None = None
        self._block_table_h2d_event: Any | None = None
        self._seq_lens_dev: torch.Tensor | None = None
        self._prepare_buf_width: int = -1

    @property
    def bytes_sent(self) -> int:
        return self.cache.transport.bytes_sent

    @property
    def bytes_received(self) -> int:
        return self.cache.transport.bytes_received

    def bind_rank(self, rank: int, pp_group: Any | None) -> None:
        if self._plans and rank != self._rank:
            raise RuntimeError("Cannot change Noisy KV rank while requests are active")
        self._rank = rank
        self._pp_group = pp_group

    def wait_sends(self) -> None:
        self.cache.transport.wait_sends()

    def begin_request(self, req: str, plan: CellPlan, *, chunk_tokens: int, persist: bool = False) -> None:
        spec = self.cache.spec
        schedule = plan.schedule
        if not 0 < chunk_tokens <= spec.max_chunk_tokens or chunk_tokens % spec.block_size:
            raise ValueError("chunk_tokens must fit max_chunk_tokens and be a positive multiple of block_size")
        if not 0 <= self._rank < plan.world:
            raise ValueError(f"rank {self._rank} out of range for world {plan.world}")
        if schedule.kv_history_chunks > spec.max_history_chunks:
            raise ValueError("Noisy KV history exceeds max_history_chunks")
        manager = self.cache.cache_manager
        if not req or req in manager.active_histories:
            raise RuntimeError(f"Noisy KV owner {req!r} is empty or already has an active request")
        if persist and schedule.ordering is Ordering.SAME_STEP and not schedule.same_step_has_sink:
            raise ValueError("Persistent Same-Step requires a clean sink")
        if req in manager.sequences:
            previous = self.cache.policy(req)
            if (
                previous.schedule.structural_key() != schedule.structural_key()
                or previous.chunk_tokens != chunk_tokens
                or previous.schedule.same_step_has_sink != schedule.same_step_has_sink
            ):
                raise ValueError(f"session {req!r} schedule structural_key mismatch")
            if previous.schedule.chunk_end != schedule.chunk_base:
                raise ValueError(f"session {req!r} expected chunk_base={previous.schedule.chunk_end}")
            table = previous.block_ids
            sequence = cast(NoisyKVSequence, manager.sequences[req])
        else:
            if schedule.chunk_base and (schedule.kv_history_chunks or schedule.same_step_has_sink):
                raise ValueError(f"session {req!r} missing history for chunk_base={schedule.chunk_base}")
            count = NoisyKVPolicy.required_blocks(schedule)
            tokens = count * spec.max_chunk_tokens
            sequence = NoisyKVSequence(req, chunk_size=tokens)
            manager.register_sequence(sequence)
            try:
                if not manager.allocate(sequence, tokens):
                    raise RuntimeError(f"Noisy KV pool exhausted for {req!r}, need {count} blocks")
                table = tuple(manager.block_ids(sequence)[0])
            except Exception:
                manager.release(sequence)
                raise
        sequence.policy = NoisyKVPolicy(schedule, chunk_tokens, table)
        manager.activate_history(req, self)
        self._plans[req] = plan
        if persist:
            self._persistent.add(req)

    def chunk_tokens(self, req: str) -> int:
        return self.cache.policy(req).chunk_tokens

    def set_inflight(self, inflight: Sequence[Inflight]) -> None:
        self._inflight = tuple(inflight)

    def finish_request(self, owner: str) -> None:
        if owner not in self._plans:
            return
        if owner in self._persistent:
            self.cache.transport.drain(owner)
            self.cache.cache_manager.deactivate_history(owner, self)
            self._persistent.remove(owner)
            self._plans.pop(owner)
            self._prepared_tasks = {task for task in self._prepared_tasks if task[0] != owner}
        else:
            self.end_request(owner)

    def release_history(self, owner: str) -> None:
        if owner in self.cache.cache_manager.active_histories:
            raise RuntimeError("Finish the Noisy KV request before releasing its history")
        self.end_request(owner)

    def end_request(self, req: str) -> None:
        """Drop an ephemeral or failed request after all its P2P operations retire."""
        manager = self.cache.cache_manager
        if manager.histories.get(req, self) is not self:
            raise RuntimeError(f"Noisy KV owner {req!r} is active in another state")
        if req in manager.sequences:
            self.cache.transport.drain(req)
            manager.release(manager.sequences[req])
        manager.forget_history(req, self)
        self._plans.pop(req, None)
        self._persistent.discard(req)
        self._prepared_tasks = {task for task in self._prepared_tasks if task[0] != req}

    def reset_all(self) -> None:
        manager = self.cache.cache_manager
        if any(state is not self for state in manager.active_histories.values()):
            raise RuntimeError("Cannot reset a Noisy KV cache with requests active in another state")
        for req in tuple(manager.histories):
            self.cache.release_session(req)
        self._inflight = ()
        self._clear_prepare_caches()

    def _clear_prepare_caches(self) -> None:
        self._write_slots_cache.clear()
        self._query_start_cache.clear()
        self._block_table_dev = None
        self._block_table_cpu = None
        self._block_table_h2d_event = None
        self._seq_lens_dev = None
        self._prepare_buf_width = -1

    def _ensure_prepare_bufs(self, width: int, device: torch.device) -> None:
        if (
            self._block_table_dev is not None
            and self._prepare_buf_width == width
            and self._block_table_dev.device == device
        ):
            return
        pin = device.type == "cuda"
        self._block_table_cpu = torch.zeros(1, width, dtype=torch.int32, pin_memory=pin)
        self._block_table_dev = torch.zeros(1, width, dtype=torch.int32, device=device)
        self._seq_lens_dev = torch.zeros(1, dtype=torch.int32, device=device)
        self._prepare_buf_width = width
        self._block_table_h2d_event = None
        self._write_slots_cache.clear()
        self._query_start_cache.clear()

    def _wait_block_table_h2d(self) -> None:
        """Keep pinned ``_block_table_cpu`` live until the prior async H2D finishes."""
        event = self._block_table_h2d_event
        if event is not None:
            event.synchronize()

    def _record_block_table_h2d(self, device: torch.device) -> None:
        if device.type != "cuda":
            self._block_table_h2d_event = None
            return
        if self._block_table_h2d_event is None:
            self._block_table_h2d_event = torch.cuda.Event()
        self._block_table_h2d_event.record()

    def _cached_query_start(self, chunk_tokens: int, device: torch.device) -> torch.Tensor:
        hit = self._query_start_cache.get(chunk_tokens)
        if hit is not None and hit.device == device:
            return hit
        qsl = torch.tensor([0, chunk_tokens], dtype=torch.int32, device=device)
        self._query_start_cache[chunk_tokens] = qsl
        return qsl

    def _cached_write_slots(self, start_block: int, chunk_tokens: int, device: torch.device) -> torch.Tensor:
        """Contiguous token slots starting at one physical block."""
        key = (start_block, chunk_tokens)
        hit = self._write_slots_cache.get(key)
        if hit is not None and hit.device == device:
            return hit
        base = start_block * self.cache.spec.block_size
        slots = torch.arange(chunk_tokens, dtype=torch.long, device=device) + base
        self._write_slots_cache[key] = slots
        return slots

    def prepare(self, tasks: Sequence[tuple[str, Cell]]) -> list[list[NoisyLayerContext]]:
        """Prepare one read/write layer view for each owned cell task."""
        if len(set(tasks)) != len(tasks):
            raise ValueError("Noisy KV prepare tasks must be unique")
        for req, task in tasks:
            plan = self._plans.get(req)
            if plan is None:
                raise ValueError(f"Noisy KV owner {req!r} has no active request")
            if not plan.owns(task, self._rank):
                raise ValueError(f"Noisy KV task {task} is not scheduled locally for owner {req!r}")
        spec = self.cache.spec
        pool = self.cache.blocks
        h = spec.max_history_chunks
        sink = int(any(plan.schedule.same_step_has_sink for plan in self._plans.values()))
        width = (h + 1 + sink) * (spec.max_chunk_tokens // spec.block_size)
        max_seq_len = (h + 1 + sink) * spec.max_chunk_tokens
        max_query_len = self.cache.max_batch_size * spec.max_chunk_tokens
        batch: list[list[NoisyLayerContext]] = []
        device = self.cache.device
        self._ensure_prepare_bufs(width, device)
        assert self._block_table_cpu is not None and self._block_table_dev is not None
        assert self._seq_lens_dev is not None
        share_bufs = len(tasks) <= 1
        for req, task in tasks:
            policy = self.cache.policy(req)
            chunk_tokens = policy.chunk_tokens
            srcs = self._plans[req].sources(task, self._rank)
            blocks: list[int] = []
            for src in srcs:
                blocks.extend(pool.layout.attention_pages(policy.block_id(src.version), spec.block_size, chunk_tokens))
            write_blocks = pool.layout.attention_pages(policy.block_id(task), spec.block_size, chunk_tokens)
            blocks.extend(write_blocks)
            if len(blocks) > width:
                raise RuntimeError(f"block_table width {width} too small for {len(blocks)} blocks")
            # Do not overwrite pinned CPU source while a prior non_blocking H2D is in flight.
            self._wait_block_table_h2d()
            self._block_table_cpu[0, : len(blocks)] = torch.as_tensor(blocks, dtype=torch.int32)
            if len(blocks) < width:
                self._block_table_cpu[0, len(blocks) :].zero_()
            seq_len = (len(srcs) + 1) * chunk_tokens
            self._block_table_dev.copy_(self._block_table_cpu, non_blocking=device.type == "cuda")
            self._record_block_table_h2d(device)
            self._seq_lens_dev.fill_(seq_len)
            query_start_loc = self._cached_query_start(chunk_tokens, device)
            block_table = self._block_table_dev if share_bufs else self._block_table_dev.clone()
            seq_lens = self._seq_lens_dev if share_bufs else self._seq_lens_dev.clone()
            video_slots = self._cached_write_slots(write_blocks[0], chunk_tokens, device)
            local_layer = self.cache.local_layer(task)
            key_pool, value_pool = pool.slot_views(local_layer, policy.plane(task, spec.num_planes))
            batch.append(
                [
                    NoisyLayerContext(
                        layer_idx=local_layer,
                        key_pool=key_pool,
                        value_pool=value_pool,
                        block_size=spec.block_size,
                        video_slots=video_slots,
                        block_table=block_table,
                        query_start_loc=query_start_loc,
                        seq_lens=seq_lens,
                        max_query_len=max_query_len,
                        max_seq_len=max_seq_len,
                        seq_len=seq_len,
                    )
                ]
            )
        self._prepared_tasks.update((req, task) for req, task in tasks)
        return batch

    def publish(self, tasks: Sequence[tuple[str, Cell]]) -> None:
        """Confirm writes for tasks prepared by this invocation."""
        if len(set(tasks)) != len(tasks):
            raise ValueError("Noisy KV publish tasks must be unique")
        for req, task in tasks:
            if (req, task) not in self._prepared_tasks:
                raise RuntimeError(f"Noisy KV task {task} was not prepared for owner {req!r}")
        for req, task in tasks:
            self.cache.publish_sink(req, task)
        self._prepared_tasks.difference_update((req, task) for req, task in tasks)

    def exchange(self, slot: int) -> None:
        self.cache.transport.exchange(union_transfers(self._inflight, slot), rank=self._rank, pp_group=self._pp_group)

    def exchange_and_await_prior_handoffs(self, global_slot: int) -> None:
        """Exchange prior-history KV for requests whose first cell is ``global_slot``.

        Must run before ``prepare`` of that first cell: the normal per-slot
        ``exchange`` happens after forward, which is too late for continuation
        history that is only resident on the owner rank.
        """
        starting = tuple(item for item in self._inflight if item.t0 == global_slot)
        if not starting:
            return
        transfers = union_transfers(starting, global_slot + PRIOR_HANDOFF_SLOT)
        if transfers:
            self.cache.transport.exchange(transfers, rank=self._rank, pp_group=self._pp_group)
            self.wait_sends()
            self.cache.transport.await_ready(frozenset((x.req, x.version) for x in transfers if x.dst == self._rank))

    def await_ready(self, slot: int) -> int:
        return self.cache.transport.await_ready(union_wait_ready(self._inflight, slot, self._rank))

    def await_task_sources(self, tasks: tuple[tuple[str, Cell], ...]) -> int:
        """Wait remote history KV before attention reads it (first or later consume)."""
        wanted: set[tuple[str, Cell]] = set()
        for req, task in tasks:
            plan = self._plans.get(req)
            if plan is None:
                continue
            for src in plan.sources(task, self._rank):
                if src.owner != self._rank:
                    wanted.add((req, src.version))
        return self.cache.transport.await_ready(frozenset(wanted))

    def drain(self) -> None:
        self.cache.transport.drain()
