"""Generate paired meshes from multiple pinned source images and two fixed seeds."""

import argparse
import hashlib
import json
import time
from pathlib import Path

from benchmarks.quality import quality
from inference.pipeline import Generator, Settings, load_image, save_mesh


def cases():
    images = [Path("assets/reference.png"), *sorted(Path("assets/validation").glob("*.png"))]
    if len(images) < 4:
        raise FileNotFoundError("Expected four pinned validation images")
    return [(image, seed) for image in images for seed in (42, 123)]


def generate(args):
    args.output.mkdir(parents=True, exist_ok=True)
    generator = Generator(args.dtype, args.variant)
    cfg = Settings()
    generator.generate([load_image(cases()[0][0])], [42], cfg)
    rows = []
    for image, seed in cases():
        image_hash = hashlib.sha256(image.read_bytes()).hexdigest()
        decoded = load_image(image)
        stem = f"{image.stem}-{seed}"
        destination = args.output / f"{stem}.glb"
        started = time.perf_counter()
        try:
            meshes, record = generator.generate([decoded], [seed], cfg)
            mesh = save_mesh(meshes[0], destination)
            elapsed = round((time.perf_counter() - started) * 1000, 2)
            row = {"case": stem, "source": str(image), "image_sha256": image_hash, "seed": seed,
                   "e2e_ms": elapsed, "peak_allocated_mib": record["memory"]["peak_allocated_mib"], "mesh": mesh}
            if args.reference:
                ref = args.reference / destination.name
                row["geometry"] = quality(ref, destination)
                row["mesh_sha256_equal"] = hashlib.sha256(ref.read_bytes()).digest() == hashlib.sha256(destination.read_bytes()).digest()
        except ValueError as error:
            row = {"case": stem, "error": str(error)}
        rows.append(row)
        (args.output / "result.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
        print(json.dumps(row), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", default="baseline")
    parser.add_argument("--dtype", default="fp16")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reference", type=Path)
    generate(parser.parse_args())
