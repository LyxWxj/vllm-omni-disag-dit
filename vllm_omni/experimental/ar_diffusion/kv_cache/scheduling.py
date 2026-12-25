# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Pure policy inputs discovered once at model initialization."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

from vllm_omni.diffusion.diffusion_kv.streaming import DiffusionKVRequirement
from vllm_omni.experimental.ar_diffusion.kv_cache.noisy import NoisyKVPolicy
from vllm_omni.experimental.ar_diffusion.request_binding import kv_request_binding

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
