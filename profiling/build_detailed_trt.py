"""Rebuild Batch-1 TensorRT plans with detailed Engine Inspector metadata.

These plans go under runs/ and do not replace the service's tested plans.
"""

import argparse
import gc
import json
import time
from pathlib import Path

import tensorrt as trt

from models import trt_flags
from models.engine import _load_trt


ROOT = Path(__file__).resolve().parents[1]
SOURCES = {
    "dit-b1": (ROOT / ".engine-cache/3d-dit/dit.onnx", 2 << 30),
    "encoder-b1": (ROOT / ".engine-cache/3d-encoder/encoder-c3-h518-w518.onnx", 2 << 30),
    "field-b1": (ROOT / ".engine-cache/3d-volume/volume-q4096_b1.onnx", 1 << 30),
}


def build(name, source, workspace, destination, logger):
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    parser = trt.OnnxParser(network, logger)
    if not parser.parse_from_file(str(source)):
        raise RuntimeError(f"{name} ONNX parse failed: {parser.get_error(0)}")
    config = builder.create_builder_config()
    config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace)
    trt_flags.configure(config, trt)
    profile = builder.create_optimization_profile()
    for index in range(network.num_inputs):
        tensor = network.get_input(index)
        shape = tuple(tensor.shape)
        profile.set_shape(tensor.name, shape, shape, shape)
    config.add_optimization_profile(profile)

    started = time.perf_counter()
    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise RuntimeError(f"{name} TensorRT build failed")
    destination.write_bytes(serialized)
    return (time.perf_counter() - started) * 1000


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "runs/trt-detailed")
    parser.add_argument("--engines", default="dit-b1,encoder-b1,field-b1")
    args = parser.parse_args()
    args.output_dir = args.output_dir.resolve()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    trt = _load_trt()
    logger = trt.Logger(trt.Logger.WARNING)
    results = {}
    for name in (value.strip() for value in args.engines.split(",") if value.strip()):
        source, workspace = SOURCES[name]
        if not source.is_file():
            raise FileNotFoundError(source)
        target = args.output_dir / f"{name}-detailed.engine"
        print(f"building detailed metadata {name} from {source.name}", flush=True)
        build_ms = 0.0 if target.is_file() else build(name, source, workspace, target, logger)
        results[name] = {"source": str(source.relative_to(ROOT)), "plan": str(target.relative_to(ROOT)),
                         "build_ms": round(build_ms, 2), "plan_bytes": target.stat().st_size,
                         "profiling_verbosity": "DETAILED"}
        (args.output_dir / "build.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"built {name} in {build_ms / 1000:.1f}s", flush=True)
        gc.collect()
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
