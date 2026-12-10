"""Geometry check for the field-decoder engine, against the PyTorch baseline.

One process per variant would be cleaner, but the GPU is 8 GB and the model is 1.9 GB,
so variants run sequentially in one process with an explicit teardown between them.
"""

import argparse
import gc
import json
from pathlib import Path

import torch

from benchmarks.quality import quality
from inference.pipeline import Generator, Settings, load_image

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/evidence/volume-engine"


def run(variant, image, seed, target):
    gen = Generator("fp16", variant)
    meshes, report = gen.generate([image], [seed], Settings(), inspect=True)
    meshes[0].export(target)
    stages = {name: round(stage["ms"], 2) for name, stage in report["stages"].items()}
    del meshes, gen
    gc.collect()
    torch.cuda.empty_cache()
    return {"wall_ms": report["wall_ms"], "stages": stages, "path": str(target)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, default=ROOT / "assets/reference.png")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--variants", nargs="+", default=["baseline", "trt", "trtvol"])
    args = parser.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    image = load_image(args.image)
    results = {}
    for variant in args.variants:
        target = OUT / f"{variant}-seed{args.seed}.glb"
        results[variant] = run(variant, image, args.seed, target)
        print(f"{variant:8s} {results[variant]['wall_ms']:8.2f} ms  "
              f"volume {results[variant]['stages'].get('field_and_marching_cubes', 0):7.2f} ms")

    reference = results["baseline"]["path"]
    metrics = {name: quality(reference, row["path"]) for name, row in results.items() if name != "baseline"}
    (OUT / "quality.json").write_text(json.dumps({"runs": results, "metrics": metrics}, indent=2),
                                      encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
