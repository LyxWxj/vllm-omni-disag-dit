# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Pure policy inputs discovered once at model initialization."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

from vllm_omni.diffusion.diffusion_kv.streaming import DiffusionKVRequirement
from vllm_omni.experimental.ar_diffusion.capability import ARDiffusionRequestRejectedError
from vllm_omni.experimental.ar_diffusion.kv_cache.noisy import NoisyKVPolicy
from vllm_omni.experimental.ar_diffusion.request_binding import kv_request_binding
from vllm_omni.experimental.ar_diffusion.tick_protocol import ARDiffusionTickRequest

if TYPE_CHECKING:
    from collections import OrderedDict

    from vllm_omni.diffusion.distributed.noisy_pipeline_parallel.noisy_pp_plan import CellSchedule
    from vllm_omni.diffusion.request import OmniDiffusionRequest
    from vllm_omni.diffusion.sched.interface import DiffusionSchedulerOutput


class CellPlanner(Protocol):
    def resolve(
        self, req: OmniDiffusionRequest, chunk_base: int, same_step_session: bool
    ) -> tuple[CellSchedule, dict, int]: ...


@dataclass(frozen=True)
class NoisyKVSchedule:
    planner: CellPlanner

    def requirements(
        self, output: DiffusionSchedulerOutput, history: OrderedDict[str, tuple[int, ...]]
    ) -> list[DiffusionKVRequirement]:
        targets = []
        for item in output.scheduled_new_reqs:
            binding = kv_request_binding(item.req)
            schedule, _, _ = self.planner.resolve(item.req, binding.chunk_base, binding.persist)
            table = history.get(binding.owner, ())
            count = len(table) if table and not binding.reset else NoisyKVPolicy.required_blocks(schedule)
            targets.append(
                DiffusionKVRequirement(
                    item.request_id, binding.owner, count, reuse=True, temporary=not binding.persist and not table
                )
            )
        return targets


def request_session(
    req: OmniDiffusionRequest,
) -> tuple[str, Mapping, ARDiffusionTickRequest | None]:
    extra = req.sampling_params.extra_args
    if extra is None:
        extra = {}
    if not isinstance(extra, Mapping):
        raise ARDiffusionRequestRejectedError(f"AR-Diffusion extra_args must be a mapping, got {type(extra).__name__}.")
    try:
        tick = ARDiffusionTickRequest.from_extra_args(extra)
    except ValueError as exc:
        raise ARDiffusionRequestRejectedError(str(exc)) from exc
    if tick is not None:
        return tick.session_id, extra, tick
    return str(extra.get("session_id") or "default"), extra, None


@dataclass(frozen=True)
class ARKVSchedule:
    """Model geometry only. Segment admission uses the declared pending upper bound."""

    regular_blocks: int
    first_blocks: int
    session_capacity: int
    rollout: bool
    step_execution: bool

    def requirements(
        self, output: DiffusionSchedulerOutput, history: OrderedDict[str, tuple[int, ...]]
    ) -> list[DiffusionKVRequirement]:
        (rid,) = output.scheduled_request_ids
        owner = rid
        reset = False
        first = bool(output.scheduled_new_reqs)
        if first:
            req = output.scheduled_new_reqs[0].req
            if not self.step_execution or not req.use_step_execution:
                try:
                    owner, extra, tick = request_session(req)
                except ARDiffusionRequestRejectedError:
                    # Preserve the runner's typed client error without evicting a session.
                    return [DiffusionKVRequirement(rid, rid, 0)]
                reset = tick.reset if tick is not None else bool(extra.get("reset"))
        victim = None
        if owner not in history and len(history) >= self.session_capacity:
            victim = next(iter(history))
        count = self.first_blocks if first else self.regular_blocks
        return [
            DiffusionKVRequirement(rid, owner, count, reuse=reset or self.rollout or victim is not None, victim=victim)
        ]
