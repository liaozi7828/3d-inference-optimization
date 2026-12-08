"""Alternate original and cached-volume inference on the same loaded model."""

import argparse
import json
import time
from pathlib import Path

from inference.grid import ReusableGridDecoder
from inference.pipeline import Generator, Settings, load_image, save_mesh


def run(output, repeats):
    output.mkdir(parents=True, exist_ok=True)
    image = load_image(Path("assets/reference.png"))
    generator = Generator()
    original = generator.pipe.vae.volume_decoder
    variants = {"baseline": original, "kv": ReusableGridDecoder(cache_kv=True)}
    samples = []
    for chunks in (4096, 512):
        settings = Settings(chunks=chunks)
        for name, decoder in variants.items():
            generator.pipe.vae.volume_decoder = decoder
            generator.generate([image], [42], settings)
        for repeat in range(repeats):
            order = list(variants) if repeat % 2 == 0 else list(reversed(variants))
            for name in order:
                generator.pipe.vae.volume_decoder = variants[name]
                started = time.perf_counter()
                mesh, report = generator.generate([image], [42], settings, inspect=True)
                report["mesh"] = save_mesh(mesh[0], output / f"{chunks}-{name}.glb")
                report["e2e_ms"] = round((time.perf_counter() - started) * 1000, 2)
                report.update(arm=name, repeat=repeat)
                samples.append(report)
                print(chunks, name, report["e2e_ms"], report["stages"]["field_and_marching_cubes"]["ms"], flush=True)
        (output / "result.json").write_text(json.dumps(samples, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    run(args.output, args.repeats)
