"""How much of the field-sampling stage is actually near the surface?

The field decoder evaluates every query point of a dense grid: at resolution 64 that
is 65^3 = 274,625 points, split into 68 chunks. But Marching Cubes only ever needs the
points next to the sign change -- one thin shell. Everything far inside or far outside
could be answered by its nearest coarse cell instead of by the decoder.

This script measures the size of that shell instead of guessing it: it captures the
dense grid logits from one normal run, marks every cell that touches a sign change
(dilated by one cell so Marching Cubes interpolations stay exact), and reports what a
two-level scheme would cost -- a coarse pass over the whole volume plus a fine pass
over the shell only.

The projection uses the per-chunk cost measured by `profiling/stage_split.py`, so it
is an estimate of decoding time, not of the whole field stage: surface extraction and
the coarse Marching Cubes pass stay in both schemes.
"""

import argparse
import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F

from inference.pipeline import Generator, Settings, load_image

ROOT = Path(__file__).resolve().parents[1]
CHUNK = 4096  # num_chunks the production path uses


def capture_grid(gen, image, settings):
    """Run one generation and hand back the dense grid logits."""
    vae = gen.pipe.vae
    original = vae.volume_decoder
    captured = {}

    def spy(*args, **kwargs):
        grid = original(*args, **kwargs)
        captured["grid"] = grid.detach().float().cpu()
        return grid

    vae.volume_decoder = spy
    try:
        gen.generate([image], [42], settings)
    finally:
        vae.volume_decoder = original
    if "grid" not in captured:
        raise RuntimeError("volume decoder was never called; the stage hook missed")
    return captured["grid"]


def shell_mask(grid):
    """Cells whose sign differs from a 6-neighbour, dilated by one cell.

    The dilation matters: Marching Cubes interpolates the crossing between a positive
    and a negative cell, so a cell one step away can still contribute a vertex.
    """
    positive = (grid >= 0).to(torch.float32).unsqueeze(1)
    crossing = torch.zeros_like(positive)
    for dim in (2, 3, 4):
        for shift in (1, -1):
            crossing = torch.maximum(crossing, (positive - positive.roll(shift, dim)).abs())
    # Max-pool with a 3^3 window grows the shell by one cell on every side.
    return F.max_pool3d(crossing, 3, stride=1, padding=1) > 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", default="baseline", choices=("baseline", "trt", "trtfull", "compile"))
    parser.add_argument("--output", type=Path, default=ROOT / "reports/evidence/field-band")
    parser.add_argument("--ms-per-chunk", type=float, default=None,
                        help="decoding cost of one 4096-query chunk; measured by stage_split.py")
    args = parser.parse_args()

    gen = Generator("fp16", args.variant)
    image = load_image(ROOT / "assets/reference.png")
    settings = Settings()
    gen.generate([image], [42], settings)  # warm-up
    grid = capture_grid(gen, image, settings)

    if grid.dim() != 4:
        raise ValueError(f"expected grid logits [batch, x, y, z], got {tuple(grid.shape)}")
    dims = grid.shape[-3:]
    cells = int(torch.tensor(dims).prod())
    shell = shell_mask(grid)
    shell_cells = int(shell.sum())

    thresholds = {}
    for threshold in (0.1, 0.25, 0.5, 1.0, 2.0):
        thresholds[str(threshold)] = float((grid.abs() < threshold).float().mean())

    # Two-level cost, in chunks of CHUNK queries:
    #   coarse pass at half the resolution in each axis, then the shell at full res.
    coarse_dims = tuple(max(2, (d - 1) // 2 + 1) for d in dims)
    coarse_cells = math.prod(coarse_dims)
    coarse_chunks = math.ceil(coarse_cells / CHUNK)
    full_chunks = math.ceil(cells / CHUNK)
    shell_chunks = math.ceil(shell_cells / CHUNK)
    two_level_chunks = coarse_chunks + shell_chunks

    result = {
        "variant": args.variant,
        "grid": list(dims),
        "cells": cells,
        "chunks_full": full_chunks,
        "shell": {
            "cells": shell_cells,
            "share": shell_cells / cells,
            "chunks": shell_chunks,
        },
        "coarse": {"grid": list(coarse_dims), "cells": coarse_cells, "chunks": coarse_chunks},
        "two_level": {
            "chunks": two_level_chunks,
            "chunk_ratio": two_level_chunks / full_chunks,
            "projected_speedup": full_chunks / two_level_chunks,
        },
        "absolute_logit_thresholds": thresholds,
        "ms_per_chunk": args.ms_per_chunk,
        "projected_ms": None if args.ms_per_chunk is None else {
            "full": full_chunks * args.ms_per_chunk,
            "two_level": two_level_chunks * args.ms_per_chunk,
        },
    }

    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "field_band.json").write_text(json.dumps(result, indent=2) + "\n")

    print(f"grid {dims} = {cells:,} cells, {full_chunks} chunks of {CHUNK}")
    print(f"shell near the surface: {shell_cells:,} cells = {100 * shell_cells / cells:.1f}% "
          f"-> {shell_chunks} chunks")
    print(f"coarse pass {coarse_dims} = {coarse_cells:,} cells -> {coarse_chunks} chunks")
    print(f"two-level total {two_level_chunks} chunks vs {full_chunks} full "
          f"= {100 * two_level_chunks / full_chunks:.1f}% of the decoding work "
          f"({full_chunks / two_level_chunks:.2f}x fewer)")
    if args.ms_per_chunk is not None:
        print(f"at {args.ms_per_chunk:.2f} ms/chunk: full {full_chunks * args.ms_per_chunk:.1f} ms "
              f"-> two-level {two_level_chunks * args.ms_per_chunk:.1f} ms")
    print(f"-> {args.output / 'field_band.json'}")


if __name__ == "__main__":
    main()
