"""A/B the two volume decoders inside one process, which is the only honest way here.

Cross-run timing on this laptop drifts 20% to 35% (the same baseline command gave
1238.8 ms at 13:35 and 1667.2 ms at 14:30), so comparing a dense run against a banded
run from two processes measures the clocks more than the change. This script keeps one
`Generator` on `trtfull` -- same engines, same weights, same process -- and only swaps
`pipe.vae.volume_decoder` between the upstream dense decoder and `BandedVolumeDecoder`,
alternating the order so neither side always pays the cold step.

    bash run.sh trt profiling.band_ab --repeats 3

Writes reports/evidence/kernel-vs-launch/band_ab.json (same evidence folder as the
launch-cost measurement: both answer "where does the field stage go").
"""

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import torch

from inference.pipeline import Generator, Settings, load_image
from models.baseline import ROOT
from models.banded_decoder import BandedVolumeDecoder

OUT = ROOT / "reports/evidence/kernel-vs-launch/band_ab.json"


def stage_ms(report):
    return {name: payload["ms"] for name, payload in report["stages"].items()}


def run_once(generator, image, seed, settings):
    started = time.perf_counter()
    meshes, report = generator.generate([image], [seed], settings, inspect=True)
    wall = (time.perf_counter() - started) * 1000
    mesh = meshes[0]
    return {
        "wall_ms": round(wall, 2),
        "stages": stage_ms(report),
        "faces": int(len(mesh.faces)),
        "vertices": int(len(mesh.vertices)),
        "watertight": bool(mesh.is_watertight),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", type=Path, default=ROOT / "assets/reference.png")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=6)
    parser.add_argument("--resolution", type=int, default=64)
    parser.add_argument("--chunks", type=int, default=4096)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()

    image = load_image(args.image)
    settings = Settings(steps=args.steps, resolution=args.resolution, chunks=args.chunks)
    generator = Generator("fp16", "trtfull")
    pipe = generator.pipe
    dense = pipe.vae.volume_decoder

    # Warm both paths once: the first generate in a process is the cold one, and
    # counting it on one side only is exactly the trap run_bench documents.
    generator.generate([image], [args.seed], settings)
    pipe.vae.volume_decoder = BandedVolumeDecoder(dense, band_cells=1)
    generator.generate([image], [args.seed], settings)

    rows = {"dense": [], "banded": []}
    for round_index in range(args.repeats):
        order = ("dense", "banded") if round_index % 2 == 0 else ("banded", "dense")
        for name in order:
            pipe.vae.volume_decoder = dense if name == "dense" else BandedVolumeDecoder(dense, band_cells=1)
            rows[name].append(run_once(generator, image, args.seed, settings))

    def median_field(name):
        return statistics.median(row["stages"]["field_and_marching_cubes"] for row in rows[name])

    def median_wall(name):
        return statistics.median(row["wall_ms"] for row in rows[name])

    dense_field, band_field = median_field("dense"), median_field("banded")
    summary = {
        "field_dense_ms": round(dense_field, 2),
        "field_banded_ms": round(band_field, 2),
        "field_speedup": round(dense_field / band_field, 3) if band_field else None,
        "wall_dense_ms": round(median_wall("dense"), 2),
        "wall_banded_ms": round(median_wall("banded"), 2),
        "wall_speedup": round(median_wall("dense") / median_wall("banded"), 3) if median_wall("banded") else None,
        "faces": {name: sorted({row["faces"] for row in rows[name]}) for name in rows},
        "watertight": {name: sorted({row["watertight"] for row in rows[name]}) for name in rows},
        "runs": rows,
        "settings": vars(args) | {"image": str(args.image), "output": str(args.output)},
        "gpu": torch.cuda.get_device_name(),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(json.dumps({key: summary[key] for key in
                      ("field_dense_ms", "field_banded_ms", "field_speedup",
                       "wall_dense_ms", "wall_banded_ms", "wall_speedup")}, indent=2))
    print("faces", summary["faces"], "watertight", summary["watertight"])
    print(f"wrote {args.output}", file=sys.stderr)


if __name__ == "__main__":
    main()
