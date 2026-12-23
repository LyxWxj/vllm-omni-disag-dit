# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Scheduler block grants shared by diffusion KV execution paths."""

from __future__ import annotations

from dataclasses import dataclass, field

from vllm_omni.diffusion.diffusion_kv.policy import VersionKey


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
