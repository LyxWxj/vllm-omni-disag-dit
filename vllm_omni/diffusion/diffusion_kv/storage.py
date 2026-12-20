# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Shared layer-local KV storage and zero-copy physical block views."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class DiffusionKVBlockStorage:
    """A layer's K/V pages with one canonical block-axis view.

    K and V pages have shape ``[blocks, tokens_per_block, heads, head_dim]``.
    Native caches can use a different physical stride order and keep only the
    canonical block view. Backend-specific slot writers derive any needed flat
    views from these page tensors and own their write-layout constraints.
    """

    keys: torch.Tensor
    values: torch.Tensor
    tokens_per_block: int
    native_cache: torch.Tensor | None = None

    def __post_init__(self) -> None:
        if self.keys.ndim != 4 or self.values.ndim != 4:
            raise ValueError("Diffusion K/V block views must each have four dimensions")
        if self.keys.shape != self.values.shape:
            raise ValueError(f"Diffusion K/V block view shapes differ: {self.keys.shape} != {self.values.shape}")
        if self.tokens_per_block <= 0 or self.keys.shape[1] != self.tokens_per_block:
            raise ValueError(
                "Diffusion K/V block view token axis does not match tokens_per_block: "
                f"shape={tuple(self.keys.shape)}, tokens_per_block={self.tokens_per_block}"
            )

    @classmethod
    def allocate(
        cls,
        *,
        num_blocks: int,
        tokens_per_block: int,
        num_heads: int,
        head_dim: int,
        dtype: torch.dtype,
        device: torch.device,
        zero_block_ids: Sequence[int] = (),
    ) -> DiffusionKVBlockStorage:
        """Allocate separate K/V pools and expose block-shaped zero-copy views."""
        if num_blocks <= 0 or tokens_per_block <= 0 or num_heads <= 0 or head_dim <= 0:
            raise ValueError(
                "Diffusion K/V storage dimensions must be positive: "
                f"num_blocks={num_blocks}, tokens_per_block={tokens_per_block}, "
                f"num_heads={num_heads}, head_dim={head_dim}"
            )
        block_shape = (num_blocks, tokens_per_block, num_heads, head_dim)
        keys = torch.empty(block_shape, dtype=dtype, device=device)
        values = torch.empty(block_shape, dtype=dtype, device=device)
        for block_id in zero_block_ids:
            if not 0 <= block_id < num_blocks:
                raise ValueError(f"Zero-initialized block ID {block_id} is outside [0, {num_blocks})")
            keys[block_id].zero_()
            values[block_id].zero_()
        return cls(
            keys=keys,
            values=values,
            tokens_per_block=tokens_per_block,
        )

    @classmethod
    def from_native_cache(
        cls,
        cache: torch.Tensor,
        *,
        tokens_per_block: int,
        num_heads: int | None = None,
        native_heads_first: bool | None = None,
    ) -> DiffusionKVBlockStorage:
        """Adopt packed CUDA or split-K/V native paged-cache layouts."""
        if tokens_per_block <= 0:
            raise ValueError(f"tokens_per_block must be positive, got {tokens_per_block}")
        if cache.ndim == 4:
            if cache.shape[-1] <= 0 or cache.shape[-1] % 2:
                raise ValueError(
                    f"Packed native diffusion KV cache last dimension must split evenly into K/V, got {cache.shape[-1]}"
                )
            if cache.shape[2] != tokens_per_block:
                raise ValueError(
                    f"Native diffusion KV token axis {cache.shape[2]} does not match "
                    f"tokens_per_block={tokens_per_block}"
                )
            if num_heads is not None and cache.shape[1] != num_heads:
                raise ValueError(f"Native diffusion KV head axis {cache.shape[1]} does not match num_heads={num_heads}")
            key_values = cache.transpose(1, 2).split(cache.shape[-1] // 2, dim=-1)
        elif cache.ndim == 5 and cache.shape[0] == 2:
            key_cache, value_cache = cache.unbind(0)
            heads_first_shape = cache.shape[3] == tokens_per_block and (
                num_heads is None or cache.shape[2] == num_heads
            )
            tokens_first_shape = cache.shape[2] == tokens_per_block and (
                num_heads is None or cache.shape[3] == num_heads
            )
            if native_heads_first is True and heads_first_shape:
                key_values = (key_cache.transpose(1, 2), value_cache.transpose(1, 2))
            elif native_heads_first is False and tokens_first_shape:
                key_values = (key_cache, value_cache)
            elif native_heads_first is None and heads_first_shape and not tokens_first_shape:
                key_values = (key_cache.transpose(1, 2), value_cache.transpose(1, 2))
            elif native_heads_first is None and tokens_first_shape and not heads_first_shape:
                key_values = (key_cache, value_cache)
            else:
                raise ValueError(
                    "Native diffusion KV cache does not match either [2, blocks, heads, tokens, dim] "
                    "or [2, blocks, tokens, heads, dim]: "
                    f"shape={tuple(cache.shape)}, tokens_per_block={tokens_per_block}, num_heads={num_heads}, "
                    f"native_heads_first={native_heads_first}"
                )
        else:
            raise ValueError(
                "Native diffusion KV cache must be a packed four-dimensional tensor or a split five-dimensional "
                f"K/V tensor, got shape={tuple(cache.shape)}"
            )
        return cls(
            keys=key_values[0],
            values=key_values[1],
            tokens_per_block=tokens_per_block,
            native_cache=cache,
        )

    @property
    def num_blocks(self) -> int:
        return self.keys.shape[0]

    @property
    def num_heads(self) -> int:
        return self.keys.shape[2]

    @property
    def head_dim(self) -> int:
        return self.keys.shape[3]

    def block_slice(self, start: int, stop: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Return a zero-copy K/V view over a half-open range of pages."""
        if not 0 <= start <= stop <= self.num_blocks:
            raise IndexError(f"KV block range [{start}, {stop}) exceeds pool capacity {self.num_blocks}")
        return self.keys[start:stop], self.values[start:stop]


def allocate_layer_storage(
    *,
    num_blocks: int,
    tokens_per_block: int,
    num_layers: int,
    num_heads: int,
    head_dim: int,
    dtype: torch.dtype,
    device: torch.device,
    zero_block_ids: Sequence[int] = (),
) -> list[DiffusionKVBlockStorage]:
    """Allocate independent, layer-local K/V block storage."""
    if num_layers <= 0:
        raise ValueError(f"num_layers must be positive, got {num_layers}")
    return [
        DiffusionKVBlockStorage.allocate(
            num_blocks=num_blocks,
            tokens_per_block=tokens_per_block,
            num_heads=num_heads,
            head_dim=head_dim,
            dtype=dtype,
            device=device,
            zero_block_ids=zero_block_ids,
        )
        for _ in range(num_layers)
    ]
