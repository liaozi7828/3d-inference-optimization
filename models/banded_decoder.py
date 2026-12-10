"""Two-level volume decoding: a coarse pass everywhere, a fine pass only in the shell.

The dense decoder evaluates the field at every point of a (R+1)^3 grid. At R=64 that
is 274,625 points and 68 engine calls, but Marching Cubes only needs the points next
to the sign change: `profiling/field_band.py` measured that shell at 13.6% of the
grid, so 86% of the decoders work never reaches a triangle.

This decoder keeps the same interface -- ``(latents, geo_decoder, ...) -> grid_logits``
of shape ``[B, R+1, R+1, R+1]`` -- and splits the work in two:

1. a coarse pass at half resolution (33^3 = 35,937 points, 9 chunks) gives the sign
   of the whole volume;
2. a fine pass evaluates only the points that could sit next to a coarse sign change
   (the shell), the rest is filled from the nearest coarse value.

The selection is conservative by construction: a fine point is evaluated when *any*
coarse cell it touches is a crossing cell (a cell whose 8 corners do not share one
sign), and crossing cells are dilated by one cell first. Points that coincide with a
coarse sample are exact by definition, but they are cheap and still evaluated when
their neighbour cells cross, so no interpolation ever straddles an unmeasured point.

Set ``band_cells=0`` to get the plain dense decoder back for an A/B comparison.
"""

import sys
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F


def _grid_points(bounds, resolution: int) -> tuple[torch.Tensor, tuple[int, int, int]]:
    """Query positions of a dense grid, in the same order upstream uses.

    Same arithmetic as ``generate_dense_grid_points`` but written out here: the
    upstream helper lives behind a stubbed ``hy3dgen.shapegen`` module that only
    exists after ``models.baseline.load_model`` ran, and importing it directly
    fails with ``ModuleNotFoundError: No module named 'hy3dgen'`` in any other
    entry point (this file is also used by the profiling scripts).
    """
    if isinstance(bounds, float):
        bounds = [-bounds, -bounds, -bounds, bounds, bounds, bounds]
    low, high = np.asarray(bounds[0:3], np.float32), np.asarray(bounds[3:6], np.float32)
    axes = [np.linspace(low[i], high[i], int(resolution) + 1, dtype=np.float32) for i in range(3)]
    xyz = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    return torch.from_numpy(xyz), (int(resolution) + 1,) * 3


def _crossing_cells(occupancy: torch.Tensor) -> torch.Tensor:
    """Coarse cells whose 8 corners do not all share one sign."""
    sign = (occupancy >= 0).to(torch.float32).unsqueeze(1)
    # stride 1, not 2: 33 coarse samples describe 32 cells, and pooling with stride 2
    # would return 16 windows and silently drop half the volume.
    high = F.max_pool3d(sign, 2, stride=1)
    low = -F.max_pool3d(-sign, 2, stride=1)
    return (high - low) > 0.5


def _touch_matrix(fine: int, coarse: int) -> torch.Tensor:
    """``A[i, c]`` is 1 when fine point i lies in or on coarse cell c."""
    matrix = torch.zeros(fine, coarse)
    for i in range(fine):
        if i % 2 == 1:                      # strictly inside one cell
            cells = [(i - 1) // 2]
        else:                               # on the corner shared by two cells
            cells = [i // 2 - 1, i // 2]
        for cell in cells:
            if 0 <= cell < coarse:
                matrix[i, cell] = 1.0
    return matrix


def _shell_mask(coarse_occupancy: torch.Tensor, band_cells: int) -> torch.Tensor:
    """Fine-grid mask of points that touch a crossing cell (dilated by band_cells)."""
    crossing = _crossing_cells(coarse_occupancy)
    cells = torch.nn.functional.max_pool3d(crossing.to(torch.float32), 3, stride=1, padding=1) > 0
    # Union over the batch: one mask for every sample keeps the chunk plan identical.
    cells = cells.any(dim=0)[0]             # [cz, cy, cx]
    # c coarse cells -> 2c+1 fine samples (not 2(c-1)+1: the last sample sits on the
    # outer face of the last cell and still has to be evaluated).
    fine_dims = tuple(2 * dim + 1 for dim in cells.shape)
    touch = _touch_matrix(fine_dims[0], cells.shape[0]).to(cells.device)
    touched = torch.tensordot(cells.to(torch.float32), touch, dims=([2], [1]))   # [cz, cy, i]
    touched = torch.tensordot(touched, touch, dims=([1], [1]))                   # [cz, i, j]
    touched = torch.tensordot(touched, touch, dims=([0], [1]))                   # [i, j, k]
    return touched > 0.5


class BandedVolumeDecoder:
    """Drop-in replacement for ``VanillaVolumeDecoder`` with a coarse pass first."""

    def __init__(self, base=None, *, band_cells: int = 1):
        self.base = base
        self.band_cells = band_cells
        self.last_stats: dict[str, Any] = {}

    def _chunks(self, xyz: torch.Tensor, mask: torch.Tensor | None, chunk: int,
                latents, geo_decoder, batch: int) -> list[torch.Tensor]:
        points = xyz if mask is None else xyz[mask]
        outputs = []
        for start in range(0, points.shape[0], chunk):
            piece = points[start:start + chunk].to(latents.device, latents.dtype)
            queries = piece.unsqueeze(0).expand(batch, -1, -1).contiguous()
            logits = geo_decoder(queries=queries, latents=latents)
            outputs.append(logits)
        return outputs

    @torch.no_grad()
    def __call__(self, latents, geo_decoder, bounds=1.01, num_chunks: int = 10000,
                 octree_resolution: int = None, enable_pbar: bool = True, **kwargs):
        if self.band_cells <= 0 or octree_resolution is None or octree_resolution < 8:
            # Nothing to gain (or the grid is too small to split): keep the exact path.
            return self.base(latents, geo_decoder, bounds=bounds, num_chunks=num_chunks,
                             octree_resolution=octree_resolution, enable_pbar=enable_pbar, **kwargs)

        batch = latents.shape[0]
        coarse_res = octree_resolution // 2
        fine_xyz, fine_dims = _grid_points(bounds, octree_resolution)
        coarse_xyz, coarse_dims = _grid_points(bounds, coarse_res)

        coarse_logits = torch.cat(
            self._chunks(coarse_xyz, None, num_chunks, latents, geo_decoder, batch), dim=1)
        coarse_grid = coarse_logits.view(batch, *coarse_dims)

        mask = _shell_mask(coarse_grid, self.band_cells)
        flat_mask = mask.reshape(-1).to(fine_xyz.device)
        selected = int(flat_mask.sum())
        fine_logits = torch.cat(
            self._chunks(fine_xyz, flat_mask, num_chunks, latents, geo_decoder, batch), dim=1)

        # Fill every unmeasured point from its nearest coarse sample: those points are
        # away from any crossing, so only the sign matters and it comes from the coarse
        # pass. Points on the shell overwrite the fill with the full-resolution value.
        steps = [torch.arange(dim) // 2 for dim in fine_dims]
        fill = coarse_grid[:, steps[0]][:, :, steps[1]][:, :, :, steps[2]]
        fill = fill.reshape(batch, -1, 1).clone()
        fill[:, flat_mask, :] = fine_logits

        self.last_stats = {
            "resolution": octree_resolution,
            "coarse_resolution": coarse_res,
            "fine_points": int(fine_xyz.shape[0]),
            "coarse_points": int(coarse_xyz.shape[0]),
            "selected_points": selected,
            "selected_share": selected / max(1, fine_xyz.shape[0]),
            "chunks": {
                "fine_full": -(-fine_xyz.shape[0] // num_chunks),
                "coarse": -(-coarse_xyz.shape[0] // num_chunks),
                "banded": -(-coarse_xyz.shape[0] // num_chunks) + -(-selected // num_chunks),
            },
        }
        print(f"[banded] {fine_dims[0]}^3: 全量 {-(-coarse_xyz.shape[0] // num_chunks) + -(-fine_xyz.shape[0] // num_chunks)} 块"
              f" -> 粗 { -(-coarse_xyz.shape[0] // num_chunks)} 块 + 壳 {selected:,} 点 "
              f"({100 * self.last_stats['selected_share']:.1f}%) {-(-selected // num_chunks)} 块",
              file=sys.stderr)
        return fill.view(batch, *fine_dims).float()


def install(pipe, *, band_cells: int = 1):
    """Replace the dense volume decoder with the two-level one, keeping the original."""
    original = pipe.vae.volume_decoder
    decoder = BandedVolumeDecoder(original, band_cells=band_cells)
    pipe.vae.volume_decoder = decoder
    return decoder
