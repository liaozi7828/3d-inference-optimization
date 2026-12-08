"""Build the DiT TensorRT engine once, outside any measured window.

The benchmark must not pay for the engine build, so this script does it here:
it runs one full generation with ``--variant trt``, which exports ONNX (if the
file is missing) and builds ``~/engine-cache/3d-dit/dit.fp16.engine``. After
this returns, ``bash run.sh benchmarks.inference_benchmark --variant trt`` only
deserialises the cached engine.

    python tools/build_engine.py            # reuse the cache when it exists
    python tools/build_engine.py --rebuild  # drop ONNX and engine, build again
"""

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from inference.pipeline import Generator, Settings, load_image  # noqa: E402
from models.baseline import ROOT as PROJECT  # noqa: E402
from models.engine import ENGINE_DIR  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rebuild", action="store_true")
    args = parser.parse_args()

    image = load_image(PROJECT / "assets/reference.png")
    generator = Generator("fp16", "trt")
    if args.rebuild:
        generator.denoiser.rebuild = True
    started = time.perf_counter()
    meshes, report = generator.generate([image], [42], Settings())
    total = round((time.perf_counter() - started) * 1000, 2)
    print(f"mesh vertices {len(meshes[0].vertices)} faces {len(meshes[0].faces)}")
    print(f"first generation with build {total} ms, wall {report['wall_ms']} ms")
    print(f"engine directory {ENGINE_DIR}")
    for item in sorted(ENGINE_DIR.glob("*")):
        print(f"  {item.name} {item.stat().st_size / 2**20:.1f} MiB")


if __name__ == "__main__":
    main()
