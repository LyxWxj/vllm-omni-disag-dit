# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Convert rank-local execution needs into ordinary Scheduler KV reservations."""

from __future__ import annotations

from collections.abc import Mapping
from contextlib import ExitStack
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from vllm_omni.diffusion.diffusion_kv.manager import DiffusionKVAdmissionError, DiffusionKVCacheManager
from vllm_omni.diffusion.diffusion_kv.metadata import DiffusionKVMetadata, DiffusionKVSequenceMetadata
from vllm_omni.diffusion.diffusion_kv.request import DiffusionKVRequest
from vllm_omni.diffusion.request import OmniDiffusionRequest
from vllm_omni.diffusion.sched.interface import DiffusionSchedulerOutput, NewRequestData
from vllm_omni.experimental.ar_diffusion.tick_protocol import AR_DIFFUSION_TICK_KEY
from vllm_omni.inputs.data import OmniDiffusionSamplingParams

if TYPE_CHECKING:
    from vllm.v1.kv_cache_interface import KVCacheConfig


@dataclass(frozen=True)
class KVReservationTarget:
    request_id: str
    num_blocks: int
    # Already resident pages that this invocation may reuse after local retirement.
    reusable: tuple[int, ...] = ()
    temporary: bool = False


@dataclass(frozen=True)
class KVExecutionRequest:
    """One physical pool. Pipeline stages can have different local layouts."""

    config: KVCacheConfig
    resident: frozenset[int]
    targets: tuple[KVReservationTarget, ...]
    max_batch_size: int = 1

    @staticmethod
    def probe(output: DiffusionSchedulerOutput) -> DiffusionSchedulerOutput:
        """Send only request fields required to calculate the worker page demand."""
        requests = []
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
                    seed=0,
                    extra_args=extra,
                    num_inference_steps=params.num_inference_steps,
                ),
            )
            requests.append(NewRequestData(item.request_id, header))
        return DiffusionSchedulerOutput(
            output.step_id,
            requests,
            output.scheduled_cached_reqs,
            set(),
            output.num_running_reqs,
            output.num_waiting_reqs,
        )

    def reserve(self, manager: DiffusionKVCacheManager, stack: ExitStack) -> dict[str, DiffusionKVMetadata]:
        """Pin all live history before reserving writable spans for this wave."""
        stack.enter_context(manager.pin_resident_blocks(self.resident))
        metadata: dict[str, DiffusionKVMetadata] = {}
        temporary = [t for t in self.targets if t.temporary]
        share = len(temporary) > self.max_batch_size
        reusable: set[int] = set()
        for target in self.targets:
            if share and target.temporary:
                continue
            if (
                len(set(target.reusable)) != len(target.reusable)
                or not self.resident.issuperset(target.reusable)
                or not reusable.isdisjoint(target.reusable)
            ):
                raise ValueError("Invalid reusable KV pages")
            reusable.update(target.reusable)
            metadata[target.request_id] = self._reserve(manager, stack, target)

        if share:
            # Admission can interleave requests of different lengths. All ephemeral
            # members borrow from this one bounded span, protected by live refcounts.
            sizes = sorted((t.num_blocks for t in temporary), reverse=True)
            shared = self._reserve(manager, stack, replace(temporary[0], num_blocks=sum(sizes[: self.max_batch_size])))
            for target in temporary:
                metadata[target.request_id] = replace(shared, request_id=target.request_id)
        return metadata

    @staticmethod
    def _reserve(
        manager: DiffusionKVCacheManager, stack: ExitStack, target: KVReservationTarget
    ) -> DiffusionKVMetadata:
        request_id = target.request_id
        block_size = manager.hash_block_size
        retained = target.reusable[: target.num_blocks]
        tokens = (target.num_blocks - len(retained)) * block_size
        if tokens:
            sequence = DiffusionKVRequest(request_id, sequence_id=0, prefix_len=0, target_len=tokens, seq_len=tokens)
            metadata = manager.reserve_request(request_id, (sequence,))
            if metadata is None:
                raise DiffusionKVAdmissionError(f"Insufficient KV pages for {request_id!r}")
            stack.callback(manager.free_request, request_id)
            if not retained:
                return metadata
            generation = metadata.allocation_generation
            pages = metadata.sequences[0].block_ids[0] + list(retained)
        else:
            generation = manager.next_allocation_generation()
            pages = list(retained)
        length = len(pages) * block_size
        return DiffusionKVMetadata(
            request_id, generation, (DiffusionKVSequenceMetadata(0, 0, length, length, (pages,)),)
        )
