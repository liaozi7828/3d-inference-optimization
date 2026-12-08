"""Export the actual Triton cubins and launch parameters for native Nsight ingestion."""

import argparse
import json
from pathlib import Path

import torch

from kernels.attention.online import _online_attention
from kernels.layernorm.adaln import _ada_layernorm
from kernels.sparse_ops.aggregate import _gather_mean


def export(out):
    out.mkdir(parents=True, exist_ok=True)

    def fp(*shape):
        return torch.zeros(shape, dtype=torch.float16, device="cuda")

    q, k, v, output = (fp(1, 16, 512, 64) for _ in range(4))
    x, s, b, y = fp(2, 512, 1024), fp(2, 1, 1024), fp(2, 1, 1024), fp(2, 512, 1024)
    f, i, g = fp(1024, 128), torch.zeros((512, 16), dtype=torch.int64, device="cuda"), fp(512, 128)
    cases = [
        ("attention", (16, 16, 1), (q, k, v, output),
         _online_attention[(16, 16)](q, k, v, output, 512, 512, 64, 64**-0.5 * 1.4426950408889634, 32, 64, num_warps=4)),
        ("adaln", (1024, 1, 1), (x, s, b, y),
         _ada_layernorm[(1024,)](x, s, b, y, 512, 1024, 1e-6, 1024, num_warps=4, enable_fp_fusion=False)),
        ("sparse", (512, 2, 1), (f, i, g), _gather_mean[(512, 2)](f, i, g, 128, 16, 1024, 64, 16)),
    ]
    workspace = {}
    for label, grid, buffers, kernel in cases:
        (out / f"{label}.cubin").write_bytes(kernel.asm["cubin"])
        metadata = kernel.metadata
        if getattr(metadata, "global_scratch_size", 0):
            raise ValueError(f"{label} has unsupported global scratch")
        workspace[label] = {"symbol": metadata.name, "grid": grid, "threads": metadata.num_warps * 32,
                            "shared_bytes": metadata.shared,
                            "buffers": [t.numel() * t.element_size() for t in buffers]}
    (out / "launch.json").write_text(json.dumps(workspace, indent=2))
    print(json.dumps(workspace, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    export(parser.parse_args().output)
