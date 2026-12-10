"""Check the banded decoder against the dense one on identical latents.

`profiling/band_ab.py` swaps the decoder but still runs the whole pipeline, and the
engine path is not bit-reproducible across runs (the DiT's own outputs move the
surface), so the two sides never see the same volume. This script removes that
variable: one generation captures the decoder input `features`, then that exact tensor
goes through both decoders in the same process, and the two meshes are compared with
`benchmarks.quality.quality`.

    bash run.sh trt profiling.band_check

Writes reports/evidence/kernel-vs-launch/band_check/{dense,banded}.glb and
.../band_check.json.
"""

import json
import sys
import time
from pathlib import Path

import torch

from benchmarks.quality import quality
from inference.pipeline import Generator, Settings, load_image
from models.baseline import ROOT
from models.banded_decoder import BandedVolumeDecoder

OUT = ROOT / "reports/evidence/kernel-vs-launch/band_check"


def decode(pipe, features, settings, export_to_trimesh, repeats: int = 3):
    # Single-shot timing is not usable on this machine: the first version measured each
    # decoder once and reported 197.6 ms against 202.2 ms (0.98x) for a change that
    # band_split proves is 2.26x, because one side ate a clock dip. Take the minimum of
    # several passes, with a sync on both ends, and report that.
    best = float("inf")
    mesh = None
    for _ in range(repeats):
        # The engine allocates its buffers inside InferenceMode during the first generate;
        # touching them outside it raises "Inplace update to inference tensor outside
        # InferenceMode is not allowed", so the manual pass runs in the same mode.
        torch.cuda.synchronize()
        started = time.perf_counter()
        with torch.inference_mode():
            meshes = export_to_trimesh(pipe.vae.latents2mesh(
                features, bounds=1.01, mc_level=0.0, num_chunks=settings.chunks,
                octree_resolution=settings.resolution, mc_algo=None, enable_pbar=False,
            ))
        torch.cuda.synchronize()
        best = min(best, (time.perf_counter() - started) * 1000)
        mesh = meshes[0]
    return mesh, best


def main():
    settings = Settings(steps=6, resolution=64, chunks=4096)
    generator = Generator("fp16", "trtfull")
    pipe = generator.pipe
    dense = pipe.vae.volume_decoder
    # Registered by load_model: the upstream package only exists as a stub module.
    from hy3dgen.shapegen.pipelines import export_to_trimesh

    captured = {}

    def capture(latents, geo_decoder, **kwargs):
        captured["features"] = latents
        return dense(latents, geo_decoder, **kwargs)

    pipe.vae.volume_decoder = capture
    generator.generate([load_image(ROOT / "assets/reference.png")], [42], settings)
    pipe.vae.volume_decoder = dense
    features = captured["features"]
    print(f"captured features {tuple(features.shape)} {features.dtype}")

    dense_mesh, dense_ms = decode(pipe, features, settings, export_to_trimesh)
    banded = BandedVolumeDecoder(dense, band_cells=1)
    pipe.vae.volume_decoder = banded
    banded_mesh, banded_ms = decode(pipe, features, settings, export_to_trimesh)
    banded_stats = dict(banded.last_stats)
    pipe.vae.volume_decoder = dense

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "dense.glb").write_bytes(dense_mesh.export(file_type="glb"))
    (OUT / "banded.glb").write_bytes(banded_mesh.export(file_type="glb"))
    report = {
        "features": list(features.shape),
        "dense_ms": round(dense_ms, 2),
        "banded_ms": round(banded_ms, 2),
        "speedup": round(dense_ms / banded_ms, 3),
        "dense": {"vertices": len(dense_mesh.vertices), "faces": len(dense_mesh.faces),
                  "watertight": bool(dense_mesh.is_watertight)},
        "banded": {"vertices": len(banded_mesh.vertices), "faces": len(banded_mesh.faces),
                   "watertight": bool(banded_mesh.is_watertight)},
        "quality_vs_dense": quality(OUT / "dense.glb", OUT / "banded.glb"),
        "stats": banded_stats,
        "gpu": torch.cuda.get_device_name(),
    }
    (OUT / "band_check.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"wrote {OUT}", file=sys.stderr)


if __name__ == "__main__":
    main()
