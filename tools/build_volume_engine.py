"""Build (or rebuild) the field-decoder engine once, outside the measured window."""

import argparse
import time
from pathlib import Path

from inference.pipeline import Generator, Settings, load_image
from models.volume_engine import ENGINE_DIR

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rebuild", action="store_true")
    args = parser.parse_args()

    gen = Generator("fp16", "trtvol")
    engine = gen.pipe.vae.geo_decoder
    image = load_image(ROOT / "assets/reference.png")
    started = time.perf_counter()
    meshes, report = gen.generate([image], [42], Settings(), inspect=True)
    first_ms = round((time.perf_counter() - started) * 1000, 2)

    print(f"first generation {first_ms} ms（含构建时，不算进基准）")
    print(f"engine calls {engine.engine_calls} / {engine.calls}"
          f"（回退 {engine.calls - engine.engine_calls} 次）")
    print(f"build {engine.build_ms} ms")
    print(f"stages {report['stages']}")
    print(f"mesh verts {len(meshes[0].vertices)} faces {len(meshes[0].faces)}")
    print(f"cache {ENGINE_DIR}")
    for path in sorted(ENGINE_DIR.glob("*")):
        print(f"  {path.name} {path.stat().st_size / 2**20:.1f} MiB")


if __name__ == "__main__":
    main()
