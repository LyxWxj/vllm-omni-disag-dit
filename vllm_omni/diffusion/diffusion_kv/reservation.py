# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Scheduler block grants shared by diffusion KV execution paths."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class DiffusionKVBlockGrant:
    """One rank's writable pages for a serialized scheduler wave."""

    rank: int
    generation: int
    request_ids: tuple[str, ...]
    block_ids: tuple[int, ...] = ()
