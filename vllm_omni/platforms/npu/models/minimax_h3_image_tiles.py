# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Batched assembly of the MiniMax H3 image VAE's decoded tiles."""

from collections.abc import Iterator, Sequence
from functools import lru_cache
from itertools import groupby

import torch

from vllm_omni.diffusion.models.minimax_h3.image_vae import _assemble_tiles


@lru_cache(maxsize=16)
def _blend_weights(extent: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    current = torch.arange(extent, device=device, dtype=torch.bfloat16) / extent
    return 1 - current, current


def _runs(values: Sequence[int]) -> Iterator[tuple[int, int, int]]:
    """Yield the half-open tile span and value of each equal-size run."""
    start = 0
    for value, run in groupby(values):
        end = start + sum(1 for _ in run)
        yield start, end, value
        start = end


def assemble_npu_tiles(
    rows: list[list[torch.Tensor]], y_overlap: Sequence[int], x_overlap: Sequence[int]
) -> torch.Tensor:
    first = rows[0][0]
    tile_h, tile_w = first.shape[-2:]
    tiles = [tile for row in rows for tile in row]
    if (
        first.dtype != torch.bfloat16
        or len(tiles) == 1
        or any(tile.shape != first.shape for tile in tiles)
        or any(not 0 < overlap < tile_h for overlap in y_overlap)
        or any(not 0 < overlap < tile_w for overlap in x_overlap)
    ):
        return _assemble_tiles(rows, y_overlap, x_overlap)

    original = torch.stack(tiles).view(len(rows), len(rows[0]), -1, tile_h, tile_w)
    # The horizontal blend must still read the unmodified tiles after the vertical pass.
    blended = original.clone()
    for start, end, extent in _runs(y_overlap):
        upper, current = _blend_weights(extent, first.device)
        dst = blended[start + 1 : end + 1, ..., :extent, :]
        product = original[start:end, ..., -extent:, :] * upper[:, None]
        dst.copy_(product.add_(dst * current[:, None]))
    for start, end, extent in _runs(x_overlap):
        left, current = _blend_weights(extent, first.device)
        # Match the reference at corners by reading the original left tile.
        dst = blended[:, start + 1 : end + 1, ..., :extent]
        product = original[:, start:end, ..., -extent:] * left
        dst.copy_(product.add_(dst * current))

    kept_h = [tile_h - overlap for overlap in y_overlap] + [tile_h]
    kept_w = [tile_w - overlap for overlap in x_overlap] + [tile_w]
    output = first.new_empty((blended.shape[2], sum(kept_h), sum(kept_w)))
    top = 0
    for first_row, last_row, rows_kept in _runs(kept_h):
        height = (last_row - first_row) * rows_kept
        left = 0
        for first_col, last_col, cols_kept in _runs(kept_w):
            width = (last_col - first_col) * cols_kept
            group = blended[first_row:last_row, first_col:last_col, :, :rows_kept, :cols_kept]
            block = group.permute(2, 0, 3, 1, 4).reshape(output.shape[0], height, width)
            output[:, top : top + height, left : left + width].copy_(block)
            left += width
        top += height
    return output.view(*first.shape[:-2], *output.shape[-2:])
