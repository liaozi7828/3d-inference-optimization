"""Compare hot TensorRT GEMM layer latencies against same-shape CUDA Graph cuBLAS.

The graph replay is an empirical software upper bound for the same dense
operation on this machine. It is not a hardware-counter roofline.
"""

import argparse
import json
import statistics
import time
from types import SimpleNamespace
from pathlib import Path

import torch

from models.engine import _load_trt
from profiling import trt_layer_profile

CASES = {
    "dit-single-linear2": (3764, 5120, 1024, 1.036),
    "dit-double-qkv": (1024, 1024, 3072, 0.114),
    "dit-cross-qkv": (1024, 1024, 1024, None),
}


def graph_case(m, k, n, bias, replays):
    left = torch.randn((m, k), device="cuda", dtype=torch.float16)
    right = torch.randn((k, n), device="cuda", dtype=torch.float16)
    offset = torch.randn((n,), device="cuda", dtype=torch.float16) if bias else None
    eager = lambda: torch.addmm(offset, left, right) if offset is not None else torch.mm(left, right)
    eager_output = eager()
    torch.cuda.synchronize()

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(5):
            eager()
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured_output = eager()
    graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(captured_output, eager_output, rtol=1e-3, atol=1e-3)

    eager_samples, graph_samples = [], []
    for repeat in range(replays):
        order = ("eager", "graph") if repeat % 2 == 0 else ("graph", "eager")
        for arm in order:
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            if arm == "eager":
                for _ in range(10):
                    eager()
            else:
                for _ in range(10):
                    graph.replay()
            end.record()
            end.synchronize()
            (eager_samples if arm == "eager" else graph_samples).append(start.elapsed_time(end) / 10)
    del graph, left, right, offset
    torch.cuda.empty_cache()
    return {
        "shape": {"m": m, "k": k, "n": n, "dtype": "float16", "bias_epilogue": bias},
        "eager_addmm_median_ms": statistics.median(eager_samples),
        "cudagraph_addmm_median_ms": statistics.median(graph_samples),
        "cudagraph_lower_bound_speedup_vs_engine": None,
        "effective_tflops_graph": (2 * m * n * k / statistics.median(graph_samples) / 1e9),
        "samples": {"eager_ms": eager_samples, "graph_ms": graph_samples},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--replays", type=int, default=7)
    args = parser.parse_args()
    output = {"gpu": torch.cuda.get_device_name(), "torch": str(torch.__version__),
              "cuda": torch.version.cuda, "tensorrt": None, "scopes": {}}
    trt = _load_trt()
    output["tensorrt"] = trt.__version__
    torch.cuda.init()
    trt_layer_profile.ALLOWED_GPU_PIDS = set(trt_layer_profile.other_compute_pids())
    profiler_args = SimpleNamespace(warmup=3, repeats=8)
    plan = Path("runs/trt-detailed/dit-b1-detailed.engine")
    for name, layer_pattern in (
        ("dit-single-linear2", "/single_blocks.4/linear2/MatMul"),
        ("dit-double-qkv", "/double_blocks.0/qkv/MatMul"),
    ):
        m, k, n, engine_ms = CASES[name]
        print(f"same-shape cuBLAS bound: {name} M={m} K={k} N={n}", flush=True)
        before = trt_layer_profile.profile_one(name + "-before", plan, profiler_args, trt)
        layer = next(row for row in before["layers"] if layer_pattern in row["name"])
        result = graph_case(m, k, n, True, args.replays)
        after = trt_layer_profile.profile_one(name + "-after", plan, profiler_args, trt)
        after_layer = next(row for row in after["layers"] if layer_pattern in row["name"])
        engine_ms = statistics.median((layer["median_ms"], after_layer["median_ms"]))
        result["engine_layer_name"] = layer["name"]
        result["engine_tactic"] = layer.get("tactic")
        result["engine_layer_before_ms"] = layer["median_ms"]
        result["engine_layer_after_ms"] = after_layer["median_ms"]
        result["engine_layer_paired_median_ms"] = engine_ms
        result["trt_speedup_vs_same_shape_cublas_graph"] = (
            result["cudagraph_addmm_median_ms"] / engine_ms
        )
        output["scopes"][name] = result
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(output, indent=2), encoding="utf-8")
        print(f"graph {result['cudagraph_addmm_median_ms']:.3f} ms, "
              f"effective {result['effective_tflops_graph']:.2f} TFLOP/s", flush=True)


if __name__ == "__main__":
    main()
