# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Scheduler-side admission for a serialized AR model invocation."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING

from vllm.logger import init_logger

from vllm_omni.diffusion.diffusion_kv.manager import DiffusionKVAdmissionError, DiffusionKVCacheManager
from vllm_omni.diffusion.diffusion_kv.reservation import DiffusionKVBlockGrant
from vllm_omni.diffusion.request import OmniDiffusionRequest
from vllm_omni.diffusion.sched.interface import DiffusionSchedulerOutput, NewRequestData
from vllm_omni.experimental.ar_diffusion.kv_cache.paged import visible_window_blocks
from vllm_omni.experimental.ar_diffusion.tick_protocol import AR_DIFFUSION_TICK_KEY
from vllm_omni.inputs.data import OmniDiffusionSamplingParams

if TYPE_CHECKING:
    from vllm.v1.kv_cache_interface import KVCacheConfig

    from vllm_omni.diffusion.executor.abstract import DiffusionExecutor
    from vllm_omni.diffusion.worker.utils import BaseRunnerOutput
    from vllm_omni.experimental.ar_diffusion.capability import ARDiffusionSegmentedKVSpec

logger = init_logger(__name__)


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
class RingDemand:
    """Each native block covers one chunk across all layers and planes."""

    persistent: int
    temporary: tuple[int, ...]
    max_batch_size: int
    recyclable: tuple[int, ...] = ()

    def peak_blocks(self, block_size: int) -> int:
        # Temporary rings can be reused once their requests finish.
        return self.persistent + sum(sorted(self.temporary, reverse=True)[: self.max_batch_size])


@dataclass(frozen=True)
class KVExecutionRequest:
    config: KVCacheConfig
    resident: frozenset[int]
    demand: WindowDemand | RingDemand
    owners: tuple[str, ...] = ()


@dataclass(frozen=True)
class KVExecutionResult:
    rank: int
    generation: int
    resident: frozenset[int]
    successful: bool


class _RankPool:
    """One Scheduler allocation policy for one rank's physical pool."""

    def __init__(self, request: KVExecutionRequest):
        config = request.config
        self.config = config
        self.block_size = int(config.kv_cache_groups[0].block_size)
        self.manager = DiffusionKVCacheManager(
            config,
            max_model_len=config.num_blocks * self.block_size,
            scheduler_block_size=self.block_size,
            hash_block_size=self.block_size,
        )
        self.held: set[int] = set()

    def reconcile(self, resident: frozenset[int]) -> None:
        """Also account for close/reset/undo RPCs between scheduler waves."""
        pool = self.manager.native_manager.block_pool
        pool.free_blocks(pool.blocks[i] for i in self.held - resident)
        pool.touch([pool.blocks[i] for i in resident - self.held])
        self.held = set(resident)

    def reserve_pages(self, demand: WindowDemand | RingDemand) -> tuple[int, ...]:
        pool = self.manager.native_manager.block_pool
        if not self.held.issuperset(demand.recyclable) or len(set(demand.recyclable)) != len(demand.recyclable):
            raise ValueError("Invalid recyclable AR KV pages")
        count = max(0, demand.peak_blocks(self.block_size) - len(demand.recyclable))
        if count > pool.get_num_free_blocks():
            raise DiffusionKVAdmissionError(f"AR KV wave needs {count} new pages, have {pool.get_num_free_blocks()}")
        new_ids = tuple(block.block_id for block in pool.get_new_blocks(count))
        self.held.update(new_ids)
        return new_ids + demand.recyclable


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
            pool.config != request.config for pool, request in zip(self.pools, requests, strict=True)
        ):
            self.close()
            self.pools = [_RankPool(request) for request in requests]
        self.generation += 1
        output.kv_block_grants = ()
        grants = []
        ids = tuple(output.scheduled_request_ids)
        try:
            for rank, (pool, request) in enumerate(zip(self.pools, requests, strict=True)):
                pool.reconcile(request.resident)
                block_ids = pool.reserve_pages(request.demand)
                grants.append(DiffusionKVBlockGrant(rank, self.generation, ids, block_ids))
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
            if not (report.resident - prior).issubset(grant.block_ids):
                raise RuntimeError("Worker retained pages outside its KV grant")
        for pool, report in zip(self.pools, reports, strict=True):
            pool.reconcile(report.resident)
        self.pending = ()
        self._requests = ()
        return all(report.successful for report in reports)

    def close(self) -> None:
        for pool in self.pools:
            pool.reconcile(frozenset())
            pool.manager.close()
        self.pools.clear()
        self.pending = ()
        self._requests = ()
