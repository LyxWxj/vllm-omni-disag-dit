# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Physical block reservations shared by diffusion KV execution paths."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from vllm_omni.diffusion.diffusion_kv.policy import BlockOwner, VersionKey

if TYPE_CHECKING:
    from vllm_omni.diffusion.diffusion_kv.block_cache import DiffusionKVBlockCache


@dataclass(frozen=True)
class DiffusionKVBlockReservation:
    """One logical write's reserved physical block table."""

    allocation_id: str
    num_tokens: int
    unit_tokens: int
    units: int
    block_ids: tuple[tuple[int, ...], ...]
    local_layer: int | None = None


@dataclass(frozen=True)
class DiffusionKVBlockGrant:
    """One rank's writable pages for a serialized scheduler wave.

    Window and segment writers consume ordered page IDs. A version writer
    receives the first block of each contiguous layer-local slot.
    """

    rank: int
    generation: int
    request_ids: tuple[str, ...]
    block_ids: tuple[int, ...] = ()
    version_starts: dict[VersionKey, int] = field(default_factory=dict)


@dataclass(frozen=True)
class DiffusionKVExecutionPlan:
    """Physical tables used by one inner model forward."""

    plan_id: str
    generation: int
    reservations: tuple[DiffusionKVBlockReservation, ...]


class DiffusionKVReservationController:
    """Reserve blocks through the cache policy and snapshot their Worker mapping."""

    def __init__(self, blocks: DiffusionKVBlockCache) -> None:
        self.blocks = blocks

    def reserve(
        self,
        owner: BlockOwner,
        *,
        allocation_id: str,
        num_tokens: int,
        unit_tokens: int,
        units: int,
        local_layer: int | None = None,
    ) -> DiffusionKVBlockReservation | None:
        """Allocate one owner and return the exact physical table it received."""
        if not allocation_id:
            raise ValueError("Diffusion KV allocation_id must be non-empty")
        if min(num_tokens, unit_tokens, units) <= 0:
            raise ValueError("Diffusion KV reservation token and unit counts must be positive")
        if num_tokens != unit_tokens * units:
            raise ValueError(
                "Diffusion KV reservation size must match its fixed execution units: "
                f"num_tokens={num_tokens}, unit_tokens={unit_tokens}, units={units}"
            )
        if not self.blocks.allocate(owner, num_tokens):
            return None
        block_ids = tuple(tuple(int(block_id) for block_id in group) for group in self.blocks.block_ids(owner))
        if not block_ids or any(not group for group in block_ids):
            raise RuntimeError(f"Diffusion KV allocation {allocation_id!r} has no physical blocks")
        for group_ids, cache_group in zip(
            block_ids,
            self.blocks.manager.native_manager.kv_cache_config.kv_cache_groups,
            strict=True,
        ):
            required = (num_tokens + int(cache_group.block_size) - 1) // int(cache_group.block_size)
            if len(group_ids) < required:
                raise RuntimeError(
                    f"Diffusion KV allocation {allocation_id!r} has {len(group_ids)} blocks, needs {required}"
                )
        return DiffusionKVBlockReservation(
            allocation_id=allocation_id,
            num_tokens=num_tokens,
            unit_tokens=unit_tokens,
            units=units,
            block_ids=block_ids,
            local_layer=local_layer,
        )

    @staticmethod
    def execution_plan(
        plan_id: str,
        generation: int,
        reservations: tuple[DiffusionKVBlockReservation, ...],
    ) -> DiffusionKVExecutionPlan:
        if not plan_id:
            raise ValueError("Diffusion KV plan_id must be non-empty")
        if generation <= 0:
            raise ValueError("Diffusion KV execution-plan generation must be positive")
        allocation_ids = [reservation.allocation_id for reservation in reservations]
        if len(allocation_ids) != len(set(allocation_ids)):
            raise ValueError(f"Diffusion KV plan has duplicate allocation IDs: {allocation_ids}")
        return DiffusionKVExecutionPlan(plan_id, generation, reservations)
