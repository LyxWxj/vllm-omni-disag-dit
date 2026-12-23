# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Scheduler-side admission for a serialized AR model invocation."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from vllm.logger import init_logger

from vllm_omni.diffusion.diffusion_kv.manager import DiffusionKVAdmissionError, DiffusionKVCacheManager
from vllm_omni.diffusion.diffusion_kv.policy import DiffusionKVSlotPolicy, VersionKey
from vllm_omni.diffusion.diffusion_kv.reservation import DiffusionKVBlockGrant
from vllm_omni.diffusion.distributed.noisy_pipeline_parallel.noisy_pp_plan import (
    PRIOR_HANDOFF_SLOT,
    Cell,
    CellPlan,
    CellSchedule,
    Inflight,
    Ordering,
    build_cell_plan,
    can_admit,
    expected_prior_cells,
)
from vllm_omni.diffusion.request import OmniDiffusionRequest
from vllm_omni.diffusion.sched.interface import DiffusionSchedulerOutput, NewRequestData
from vllm_omni.experimental.ar_diffusion.kv_cache.noisy import clean_history_cells
from vllm_omni.experimental.ar_diffusion.kv_cache.paged import visible_window_blocks
from vllm_omni.experimental.ar_diffusion.tick_protocol import AR_DIFFUSION_TICK_KEY
from vllm_omni.inputs.data import OmniDiffusionSamplingParams

if TYPE_CHECKING:
    from vllm.v1.kv_cache_interface import KVCacheConfig

    from vllm_omni.diffusion.executor.abstract import DiffusionExecutor
    from vllm_omni.diffusion.worker.utils import BaseRunnerOutput
    from vllm_omni.experimental.ar_diffusion.capability import ARDiffusionSegmentedKVSpec
    from vllm_omni.experimental.ar_diffusion.request_binding import KVRequestBinding

logger = init_logger(__name__)


@dataclass(frozen=True)
class KVResidency:
    """Rank-local physical ownership after all writes and releases retire."""

    pages: frozenset[int] = frozenset()
    versions: dict[VersionKey, int] = field(default_factory=dict)


@dataclass(frozen=True)
class WindowDemand:
    tokens_per_frame: int
    frames: int
    branches: int
    recyclable: tuple[int, ...]
    segmented: ARDiffusionSegmentedKVSpec | None = None
    sink_frames: int = 0
    window_frames: int = 0

    def peak_blocks(self, block_size: int) -> int:
        if self.segmented is not None:
            per_branch = self.segmented.retained_blocks(block_size) + self.segmented.pending_blocks(block_size)
        else:
            per_branch = -(-(self.tokens_per_frame * self.frames) // block_size)
            if self.window_frames:
                per_branch += visible_window_blocks(
                    chunk_size=self.tokens_per_frame,
                    block_size=block_size,
                    sink_tokens=self.sink_frames * self.tokens_per_frame,
                    window_tokens=self.window_frames * self.tokens_per_frame,
                )
        return self.branches * per_branch


@dataclass(frozen=True)
class CellDemand:
    pp_rank: int
    layer_offset: int
    num_layers: int
    chunk_tokens: int
    schedules: tuple[tuple[KVRequestBinding, CellSchedule], ...]
    deferred_eviction: bool = False
    max_batch_size: int = 1


@dataclass(frozen=True)
class KVExecutionRequest:
    config: KVCacheConfig
    resident: KVResidency
    demand: WindowDemand | CellDemand
    owners: tuple[str, ...] = ()

    @property
    def geometry(self) -> tuple:
        if isinstance(self.demand, CellDemand):
            return self.config, self.demand.layer_offset, self.demand.num_layers, self.demand.chunk_tokens
        return (self.config,)


@dataclass(frozen=True)
class KVExecutionResult:
    rank: int
    generation: int
    resident: KVResidency
    successful: bool


class _RankPool:
    """One Scheduler allocation policy for one rank's physical pool."""

    def __init__(self, request: KVExecutionRequest):
        config = request.config
        self.geometry = request.geometry
        self.block_size = int(config.kv_cache_groups[0].block_size)
        self.slots = None
        demand = request.demand
        if isinstance(demand, CellDemand):
            width = demand.chunk_tokens // self.block_size
            self.slots = DiffusionKVSlotPolicy(
                capacity=config.num_blocks // width,
                num_layers=demand.num_layers,
                blocks_per_slot=width,
                block_size=self.block_size,
                layer_offset=demand.layer_offset,
            )
        self.manager = DiffusionKVCacheManager(
            config,
            allocation_policy=self.slots,
            max_model_len=config.num_blocks * self.block_size,
            scheduler_block_size=self.block_size,
            hash_block_size=self.block_size,
        )
        self.held: set[int] = set()

    def reconcile(self, resident: KVResidency) -> None:
        """Also account for close/reset/undo RPCs between scheduler waves."""
        if self.slots is not None:
            for key in tuple(self.slots.keys):
                if self.slots.keys[key] * self.slots.blocks_per_slot != resident.versions.get(key):
                    self.manager.release(key)
            for key, start in resident.versions.items():
                self.slots.install(key, start)
            return
        pool = self.manager.native_manager.block_pool
        pool.free_blocks(pool.blocks[i] for i in self.held - resident.pages)
        pool.touch([pool.blocks[i] for i in resident.pages - self.held])
        self.held = set(resident.pages)

    def reserve_pages(self, demand: WindowDemand) -> tuple[int, ...]:
        pool = self.manager.native_manager.block_pool
        if not self.held.issuperset(demand.recyclable) or len(set(demand.recyclable)) != len(demand.recyclable):
            raise ValueError("Invalid recyclable AR KV pages")
        count = max(0, demand.peak_blocks(self.block_size) - len(demand.recyclable))
        if count > pool.get_num_free_blocks():
            raise DiffusionKVAdmissionError(f"AR KV wave needs {count} new pages, have {pool.get_num_free_blocks()}")
        new_ids = tuple(block.block_id for block in pool.get_new_blocks(count))
        self.held.update(new_ids)
        return new_ids + demand.recyclable

    def reserve_versions(self, demand: CellDemand, plans: dict[CellSchedule, CellPlan]) -> dict[VersionKey, int]:
        """Simulate Cell admission, writes, receives and eviction in tick order."""
        assert self.slots is not None
        if demand.max_batch_size < 1:
            raise ValueError("Noisy KV max_batch_size must be positive")

        prepared = []
        for binding, schedule in demand.schedules:
            if schedule not in plans:
                plans[schedule] = build_cell_plan(schedule, prior_history=expected_prior_cells(schedule))
            plan = plans[schedule]
            keep = clean_history_cells(schedule, num_blocks=schedule.num_blocks) if binding.persist else set()
            prepared.append((binding, plan, keep))

        # Lifecycle reset is batch-wide on the Worker, before any request starts.
        for binding, _, _ in prepared:
            if binding.reset:
                for key in tuple(self.slots.keys):
                    if key[0] == binding.owner:
                        self.manager.release(key)

        starts: dict[VersionKey, int] = {}
        pending = list(prepared)
        inflight: list[Inflight] = []
        retained = {binding.owner: keep for binding, _, keep in prepared}
        tick = 0
        while pending or inflight:
            # ARDiffusionCellContext.admit_pending admits an ordered prefix and
            # leaves the first blocked item, and every later item, for next tick.
            while pending:
                binding, plan, _ = pending[0]
                if inflight and (
                    plan.schedule.ordering is Ordering.SAME_STEP
                    or any(item.plan.schedule.ordering is Ordering.SAME_STEP for item in inflight)
                ):
                    break
                if not can_admit(tuple(inflight), tick, plan, max_batch_size=demand.max_batch_size):
                    break
                inflight.append(Inflight(binding.owner, tick, plan))
                pending.pop(0)

            active = tuple(inflight)
            for item in active:
                local_tick = tick - item.t0
                events: list[Cell] = []
                if local_tick == 0:
                    events.extend(x.version for x in item.plan.transfers(PRIOR_HANDOFF_SLOT) if x.dst == demand.pp_rank)
                task = item.plan.task(local_tick, demand.pp_rank)
                if task is not None:
                    events.append(task)
                events.extend(x.version for x in item.plan.transfers(local_tick) if x.dst == demand.pp_rank)
                for cell in dict.fromkeys(events):
                    key = (item.req, *cell)
                    if not self.manager.allocate(key, demand.chunk_tokens):
                        raise DiffusionKVAdmissionError(f"Noisy KV pool exhausted for {key!r}")
                    starts[key] = self.manager.block_ids(key)[0][0]

            finished: list[Inflight] = []
            for item in active:
                local_tick = tick - item.t0
                if local_tick + 1 == item.plan.num_slots:
                    finished.append(item)
                    for key in tuple(self.slots.keys):
                        if key[0] == item.req and (key[1], key[2], key[3]) not in retained[item.req]:
                            self.manager.release(key)

            # Synchronous sends retire this tick. The comm-stream path retires
            # the preceding tick after current-tick allocations have completed.
            expired_at = tick - int(demand.deferred_eviction)
            for item in active:
                if item in finished:
                    continue
                local_expired_at = expired_at - item.t0
                keep = retained[item.req]
                for cell, last in item.plan.last_use(demand.pp_rank).items():
                    key = (item.req, *cell)
                    if last <= local_expired_at and cell not in keep:
                        self.manager.release(key)

            if active:
                completed = set(finished)
                inflight = [item for item in inflight if item not in completed]
            if pending and not inflight and not active:
                raise RuntimeError("Noisy KV grant planner made no progress")
            tick += 1

        return starts


class KVGrantScheduler:
    """Reserve atomically across ranks and retire a wave after every rank reports."""

    def __init__(self, world_size: int):
        self.world_size = world_size
        self.pools: list[_RankPool] = []
        self.pending: tuple[DiffusionKVBlockGrant, ...] = ()
        self._requests: tuple[KVExecutionRequest, ...] = ()
        self.generation = 0

    def _retire(self, executor: DiffusionExecutor) -> bool:
        reports = executor.collective_rpc(
            "get_kv_execution_results",
            args=(self.generation, tuple(req.owners for req in self._requests)),
            unique_reply_rank=0,
            exec_all_ranks=True,
        )
        return self.finish(reports)

    def execute(
        self,
        executor: DiffusionExecutor,
        execute_wave: Callable[[DiffusionSchedulerOutput], BaseRunnerOutput],
        output: DiffusionSchedulerOutput,
    ) -> BaseRunnerOutput:
        if self.pending:
            # Retry a lost completion reply before reusing its pages.
            self._retire(executor)
        requests = executor.collective_rpc(
            "get_kv_execution_requests", args=(self.probe(output),), unique_reply_rank=0, exec_all_ranks=True
        )
        self.reserve(output, requests)
        try:
            result = execute_wave(output)
        except Exception:
            try:
                self._retire(executor)
            except Exception:
                logger.exception("Could not retire KV grants after a failed execution")
            raise
        if not self._retire(executor):
            # Single-request executors serialize client errors in the output.
            for request_id in output.scheduled_request_ids:
                item = result.get_request_output(request_id)
                if item and item.result and (item.result.error or item.result.aborted):
                    return result
            raise RuntimeError("AR KV execution failed on a Worker rank")
        return result

    @staticmethod
    def probe(output: DiffusionSchedulerOutput) -> DiffusionSchedulerOutput:
        """Only send scheduling inputs on the demand RPC, omitting media and tensors."""
        new_requests = []
        for item in output.scheduled_new_reqs:
            req = item.req
            params = req.sampling_params
            extra = params.extra_args or {}
            if isinstance(extra, Mapping):
                extra = {
                    key: value
                    for key, value in extra.items()
                    if key == AR_DIFFUSION_TICK_KEY or isinstance(value, (str, bool, int, float, type(None)))
                }
            header = OmniDiffusionRequest(
                request_id=item.request_id,
                prompt="",
                use_step_execution=req.use_step_execution,
                sampling_params=OmniDiffusionSamplingParams(
                    seed=0, extra_args=extra, num_inference_steps=params.num_inference_steps
                ),
            )
            new_requests.append(NewRequestData(item.request_id, header))
        return DiffusionSchedulerOutput(
            output.step_id,
            new_requests,
            output.scheduled_cached_reqs,
            set(),
            output.num_running_reqs,
            output.num_waiting_reqs,
        )

    def reserve(self, output: DiffusionSchedulerOutput, requests: list[KVExecutionRequest]) -> None:
        if self.pending:
            raise RuntimeError("Previous KV grants are still in flight")
        if len(requests) != self.world_size:
            raise ValueError("Missing rank-local KV execution request")
        if not self.pools or any(
            pool.geometry != request.geometry for pool, request in zip(self.pools, requests, strict=True)
        ):
            self.close()
            self.pools = [_RankPool(request) for request in requests]
        self.generation += 1
        output.kv_block_grants = ()
        grants = []
        plans: dict[CellSchedule, CellPlan] = {}
        ids = tuple(output.scheduled_request_ids)
        try:
            for rank, (pool, request) in enumerate(zip(self.pools, requests, strict=True)):
                pool.reconcile(request.resident)
                demand = request.demand
                if isinstance(demand, WindowDemand):
                    grant = DiffusionKVBlockGrant(rank, self.generation, ids, block_ids=pool.reserve_pages(demand))
                else:
                    grant = DiffusionKVBlockGrant(
                        rank, self.generation, ids, version_starts=pool.reserve_versions(demand, plans)
                    )
                grants.append(grant)
        except Exception:
            for pool, request in zip(self.pools, requests, strict=True):
                pool.reconcile(request.resident)
            raise
        self.pending = output.kv_block_grants = tuple(grants)
        self._requests = tuple(requests)

    def finish(self, reports: list[KVExecutionResult]) -> bool:
        if not self.pending or len(reports) != self.world_size:
            raise RuntimeError("Incomplete KV grant acknowledgements")
        for grant, request, report in zip(self.pending, self._requests, reports, strict=True):
            prior = request.resident
            if (report.rank, report.generation) != (grant.rank, grant.generation):
                raise RuntimeError("Stale KV grant acknowledgement")
            if not (report.resident.pages - prior.pages).issubset(grant.block_ids):
                raise RuntimeError("Worker retained pages outside its KV grant")
            for key, start in report.resident.versions.items():
                if prior.versions.get(key) != start and grant.version_starts.get(key) != start:
                    raise RuntimeError("Worker retained a version outside its KV grant")
        for pool, report in zip(self.pools, reports, strict=True):
            pool.reconcile(report.resident)
        self.pending = ()
        self._requests = ()
        return all(report.successful for report in reports)

    def close(self) -> None:
        for pool in self.pools:
            pool.reconcile(KVResidency())
            pool.manager.close()
        self.pools.clear()
        self.pending = ()
        self._requests = ()
