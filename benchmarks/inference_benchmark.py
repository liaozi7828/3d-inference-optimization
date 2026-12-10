import argparse
from contextlib import nullcontext
import hashlib
import json
import time
from pathlib import Path

import torch

from inference.pipeline import Generator, Settings, load_image, save_mesh
from models.baseline import DEFAULTS, DTYPES, ROOT


def arguments():
    parser = argparse.ArgumentParser(description="Benchmark fixed-image 3D generation")
    parser.add_argument("--image", type=Path, default=ROOT / "assets/reference.png")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dtype", choices=DTYPES, default="fp16")
    parser.add_argument("--variant", choices=("baseline", "triton", "graph", "reuse", "kv", "int8", "fp8", "fp8-weight", "compile", "trt", "trtvol", "trtfull", "trtband"), default="baseline")
    parser.add_argument("--steps", type=int, default=DEFAULTS["steps"])
    parser.add_argument("--resolution", type=int, default=DEFAULTS["resolution"])
    parser.add_argument("--chunks", type=int, default=DEFAULTS["chunks"])
    parser.add_argument("--seed", type=int, default=DEFAULTS["seed"])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=1)
    return parser.parse_args()


def run(args, *, profile=False):
    args.output.mkdir(parents=True, exist_ok=True)
    image = load_image(args.image)
    settings = Settings(steps=args.steps, resolution=args.resolution, chunks=args.chunks)
    started = time.perf_counter()
    generator = Generator(args.dtype, args.variant)
    load_ms = round((time.perf_counter() - started) * 1000, 2)
    payload = {"load_ms": load_ms, "gpu": torch.cuda.get_device_name(), "torch": torch.__version__,
               "cuda": torch.version.cuda, "input_sha256": hashlib.sha256(args.image.read_bytes()).hexdigest(),
               "seed": args.seed, "samples": []}
    for _ in range(args.warmup):
        generator.generate([image], [args.seed], settings)
    for index in range(args.repeats):
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
                                    profile_memory=True, record_shapes=True) if profile else nullcontext() as prof:
            start = time.perf_counter()
            meshes, report = generator.generate([image], [args.seed], settings, inspect=True)
            report["mesh"] = save_mesh(meshes[0], args.output / f"mesh-{index}.glb")
            report["e2e_ms"] = round((time.perf_counter() - start) * 1000, 2)
        if prof:
            prof.export_chrome_trace(str(args.output / "trace.json"))
            (args.output / "ops.txt").write_text(prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=35))
        payload["samples"].append(report)
        (args.output / "result.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(index, report["e2e_ms"], report["memory"]["peak_allocated_mib"], report["mesh"])


if __name__ == "__main__":
    run(arguments())
