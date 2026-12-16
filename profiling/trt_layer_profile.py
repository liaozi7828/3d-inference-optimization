"""Collect TensorRT per-layer timings and engine-inspector metadata.

Unlike CUPTI-based GPU tracing, TensorRT's IProfiler times execution layers
through the engine execution context. The measurement is diagnostic and
separate from the service latency benchmark.
"""

import argparse
import gc
import json
import os
import statistics
import subprocess
import time
from collections import defaultdict
from pathlib import Path

import torch

from models.engine import _load_trt


ROOT = Path(__file__).resolve().parents[1]
ENGINE_ROOT = ROOT / ".engine-cache"
ALLOWED_GPU_PIDS = set()
DTYPES = {
    "FLOAT": torch.float32,
    "HALF": torch.float16,
    "BF16": torch.bfloat16,
    "INT8": torch.int8,
    "INT32": torch.int32,
    "BOOL": torch.bool,
}


class LayerProfiler:
    def __new__(cls, trt):
        class Profiler(trt.IProfiler):
            def __init__(self):
                super().__init__()
                self.records = []

            def report_layer_time(self, layer_name, ms):
                self.records.append((str(layer_name), float(ms)))

        return Profiler()


def variants():
    return {
        "dit-b1": ENGINE_ROOT / "3d-dit/dit.fp16.engine",
        "dit-b2": ENGINE_ROOT / "3d-dit/dit-4x512x64_4_4x1370x1536-float16.fp16.engine",
        "dit-b4": ENGINE_ROOT / "3d-dit/dit-8x512x64_8_8x1370x1536-float16.fp16.engine",
        "encoder-b1": ENGINE_ROOT / "3d-encoder/encoder-c3-h518-w518.fp16.engine",
        "encoder-b2": ENGINE_ROOT / "3d-encoder/b2-float16-c3-h518-w518/encoder-c3-h518-w518.fp16.engine",
        "encoder-b4": ENGINE_ROOT / "3d-encoder/b4-float16-c3-h518-w518/encoder-c3-h518-w518.fp16.engine",
        "field-b1": ENGINE_ROOT / "3d-volume/volume-q4096_b1.fp16.engine",
        "field-b2": ENGINE_ROOT / "3d-volume/volume-q4096_b2.fp16.engine",
        "field-b4": ENGINE_ROOT / "3d-volume/volume-q4096_b4.fp16.engine",
        "dit-b1-detailed": ROOT / "runs/trt-detailed/dit-b1-detailed.engine",
        "encoder-b1-detailed": ROOT / "runs/trt-detailed/encoder-b1-detailed.engine",
        "field-b1-detailed": ROOT / "runs/trt-detailed/field-b1-detailed.engine",
    }


def inspector_json(engine, context, trt):
    inspector = engine.create_engine_inspector()
    inspector.execution_context = context
    try:
        info = inspector.get_engine_information(trt.LayerInformationFormat.JSON)
        parsed = json.loads(info)
        return parsed
    except (AttributeError, RuntimeError, ValueError, json.JSONDecodeError):
        return {"raw": inspector.get_engine_information(trt.LayerInformationFormat.ONELINE)}


def layer_kind(name, layer_type):
    value = name.lower()
    if "mha" in value or "attention" in value or "attn" in value or layer_type == "Attention":
        return "Attention"
    if "gemm" in value or "matmul" in value or layer_type in {
        "gemm", "MatrixMultiply", "FullyConnected",
    }:
        return "GEMM / Linear"
    if "softmax" in value or layer_type == "SoftMax":
        return "Softmax"
    if "norm" in value or "mean" in value or layer_type in {"Normalization", "Reduce"}:
        return "Normalization / reduction"
    if "conv" in value or layer_type == "Convolution":
        return "Convolution"
    if "cast" in value or "reshape" in value or "tran" in value or "move" in value:
        return "Layout / cast"
    if layer_type:
        return layer_type
    return "Fused / generated"


def other_compute_pids():
    smi = "/usr/lib/wsl/lib/nvidia-smi"
    result = subprocess.run(
        [smi, "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
        check=True, capture_output=True, text=True, timeout=10,
    )
    return [int(value) for line in result.stdout.splitlines()
            if (value := line.strip()).isdigit() and int(value) != 1]


def profile_one(name, plan, args, trt):
    before_pids = set(other_compute_pids()) - ALLOWED_GPU_PIDS
    if before_pids:
        raise RuntimeError(f"GPU already used by other process(es): {sorted(before_pids)}")
    started = time.perf_counter()
    logger = trt.Logger(trt.Logger.WARNING)
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(plan.read_bytes())
    if engine is None:
        raise RuntimeError(f"Failed to deserialize {plan}")
    context = engine.create_execution_context()
    if context is None:
        raise RuntimeError(f"Failed to create context for {plan}")

    tensors = {}
    input_shapes = {}
    for index in range(engine.num_io_tensors):
        tensor_name = engine.get_tensor_name(index)
        shape = tuple(engine.get_tensor_shape(tensor_name))
        if -1 in shape:
            raise ValueError(f"Dynamic shape is unsupported in {plan.name}: {tensor_name} {shape}")
        dtype_name = str(engine.get_tensor_dtype(tensor_name)).split(".")[-1]
        if dtype_name not in DTYPES:
            raise ValueError(f"Unsupported engine dtype {dtype_name} for {tensor_name}")
        tensors[tensor_name] = torch.empty(shape, dtype=DTYPES[dtype_name], device="cuda")
        context.set_tensor_address(tensor_name, tensors[tensor_name].data_ptr())
        if engine.get_tensor_mode(tensor_name) == trt.TensorIOMode.INPUT:
            input_shapes[tensor_name] = {"shape": shape, "dtype": dtype_name}
            if dtype_name in ("HALF", "FLOAT", "BF16"):
                tensors[tensor_name].normal_(std=0.02)

    profiler = LayerProfiler(trt)
    context.profiler = profiler
    context.enqueue_emits_profile = False
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        for _ in range(args.warmup):
            if not context.execute_async_v3(stream.cuda_stream):
                raise RuntimeError(f"TensorRT enqueue failed for {plan}")
    stream.synchronize()

    repeats = []
    for _ in range(args.repeats):
        profiler.records.clear()
        with torch.cuda.stream(stream):
            if not context.execute_async_v3(stream.cuda_stream):
                raise RuntimeError(f"TensorRT enqueue failed for {plan}")
        stream.synchronize()
        context.report_to_profiler()
        repeats.append(list(profiler.records))

    by_name = defaultdict(list)
    for row in repeats:
        for layer_name, ms in row:
            by_name[layer_name].append(ms)
    details = inspector_json(engine, context, trt)
    detailed_layers = {}
    if isinstance(details, dict) and isinstance(details.get("Layers"), list):
        for item in details["Layers"]:
            if isinstance(item, dict) and item.get("Name"):
                detailed_layers[item["Name"]] = {
                    "layer_type": item.get("LayerType", ""),
                    "tactic": item.get("TacticName", ""),
                    "onnx_layers": [
                        value.removeprefix("[ONNX Layer: ").removesuffix("]")
                        for value in item.get("Metadata", "").split("\x1f")
                        if value.startswith("[ONNX Layer: ")
                    ],
                }
    layer_rows = [
        {"name": layer_name, "calls": len(values),
         "median_ms": statistics.median(values), "mean_ms": statistics.fmean(values),
         "p95_ms": sorted(values)[max(0, int(len(values) * 0.95) - 1)]}
        for layer_name, values in by_name.items()
    ]
    kind_totals = defaultdict(float)
    tactic_totals = defaultdict(float)
    for row in layer_rows:
        row.update(detailed_layers.get(row["name"], {}))
        row["kind"] = layer_kind(row["name"], row.get("layer_type", ""))
        kind_totals[row["kind"]] += row["median_ms"]
        if row.get("tactic"):
            tactic_totals[row["tactic"]] += row["median_ms"]
    layer_rows.sort(key=lambda row: row["median_ms"], reverse=True)
    total_ms = sum(row["median_ms"] for row in layer_rows)
    for row in layer_rows:
        row["share_of_layer_sum"] = row["median_ms"] / total_ms if total_ms else 0

    after_pids = set(other_compute_pids()) - ALLOWED_GPU_PIDS
    if after_pids:
        raise RuntimeError(f"GPU was shared during profile by process(es): {after_pids}")
    result = {
        "engine": name,
        "plan": str(plan.resolve().relative_to(ROOT)),
        "engine_bytes": plan.stat().st_size,
        "input_shapes": input_shapes,
        "warmup": args.warmup,
        "repeats": args.repeats,
        "profiler_report_count_per_repeat": [len(row) for row in repeats],
        "layer_sum_median_ms": total_ms,
        "layer_kinds": [
            {"kind": kind, "median_sum_ms": ms, "share": ms / total_ms if total_ms else 0}
            for kind, ms in sorted(kind_totals.items(), key=lambda item: item[1], reverse=True)
        ],
        "top_tactics": [
            {"tactic": tactic, "median_sum_ms": ms, "share": ms / total_ms if total_ms else 0}
            for tactic, ms in sorted(tactic_totals.items(), key=lambda item: item[1], reverse=True)[:20]
        ],
        "deserialize_ms": (time.perf_counter() - started) * 1000,
        "layers": layer_rows,
        "engine_inspector": details,
    }
    del tensors, profiler, context, engine, runtime, stream
    gc.collect()
    torch.cuda.empty_cache()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--engines", default="dit-b1,encoder-b1,field-b1,dit-b4,encoder-b4,field-b4")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=8)
    args = parser.parse_args()
    if args.warmup < 1 or args.repeats < 3:
        parser.error("Use at least one warm-up and three profiler repeats")
    args.output.parent.mkdir(parents=True, exist_ok=True)

    trt = _load_trt()
    torch.cuda.init()
    global ALLOWED_GPU_PIDS
    ALLOWED_GPU_PIDS = set(other_compute_pids())
    if len(ALLOWED_GPU_PIDS) > 1:
        raise SystemExit(f"Multiple GPU processes already present: {sorted(ALLOWED_GPU_PIDS)}")
    output = {"gpu": torch.cuda.get_device_name(), "torch": str(torch.__version__),
              "cuda": torch.version.cuda, "tensorrt": trt.__version__,
              "pid": os.getpid(), "nvml_compute_pids_at_start": sorted(ALLOWED_GPU_PIDS),
              "engines": {}, "failures": {}}
    paths = variants()
    for name in (item.strip() for item in args.engines.split(",") if item.strip()):
        plan = paths[name]
        if not plan.is_file():
            output["failures"][name] = f"Missing engine plan: {plan}"
            continue
        print(f"profiling {name}: {plan.stat().st_size / 2**20:.1f} MiB", flush=True)
        try:
            row = profile_one(name, plan, args, trt)
            output["engines"][name] = row
            path = args.output.with_name(f"{args.output.stem}-{name}.json")
            path.write_text(json.dumps(row, indent=2), encoding="utf-8")
            print(f"{name}: {len(row['layers'])} layers, summed median "
                  f"{row['layer_sum_median_ms']:.3f} ms", flush=True)
        except Exception as error:
            output["failures"][name] = f"{type(error).__name__}: {error}"
            print(f"{name}: {output['failures'][name]}", flush=True)
        args.output.write_text(json.dumps(output, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
