"""Isolate submission overhead on representative calls from a real mesh generation."""

import ctypes
import json
import statistics
import time
from collections import Counter, defaultdict
from pathlib import Path

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from models.optimized import StaticDenoiser
from profiling.kernel_vs_launch import measure_launch


class OperatorSpans(TorchDispatchMode):
    """Measure selected ATen ranges when CUPTI device activities are unavailable."""

    def __init__(self):
        self.counts = Counter()
        self.events = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        name = func._schema.name
        self.counts[name] += 1
        measured = any(part in name for part in ("mm", "linear", "attention", "softmax", "norm", "gelu"))
        if measured:
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
        result = func(*args, **(kwargs or {}))
        if measured:
            end.record()
            self.events.append((name, start, end))
        return result


def capture_calls(generator, image, settings):
    """Keep the first real call from each hotspot and the native full-stage breakdown."""
    vae = generator.pipe.vae
    denoiser = generator.denoiser
    volume, surface = vae.volume_decoder, vae.surface_extractor
    calls = {}
    split = {}

    def remember(name):
        def hook(module, args, kwargs):
            calls.setdefault(name, (module, args, kwargs))
        return hook

    def capture_dit(*args, **kwargs):
        calls.setdefault("DiT step", (denoiser, args, kwargs))
        return denoiser(*args, **kwargs)

    def timed(name, fn):
        def wrapper(*args, **kwargs):
            torch.cuda.synchronize()
            start = time.perf_counter()
            result = fn(*args, **kwargs)
            torch.cuda.synchronize()
            split[name] = (time.perf_counter() - start) * 1000
            return result
        return wrapper

    encoder = generator.pipe.conditioner.main_image_encoder.model
    hooks = [encoder.register_forward_pre_hook(remember("DINOv2 tower"), with_kwargs=True),
             vae.geo_decoder.register_forward_pre_hook(remember("field decoder chunk"), with_kwargs=True)]
    generator.denoiser = capture_dit
    vae.volume_decoder = timed("volume_decode", volume)
    vae.surface_extractor = timed("surface_extraction", surface)
    try:
        _, result = generator.generate([image], [42], settings, inspect=True)
    finally:
        generator.denoiser = denoiser
        vae.volume_decoder, vae.surface_extractor = volume, surface
        for hook in hooks:
            hook.remove()
    return calls, {"stages": result["stages"], "wall_ms": result["wall_ms"], "field_split_ms": split}


def compare_graph(call, repeats=6):
    # Capture shares the exact input objects with eager. No input-buffer copies
    # are charged, so this gives the best case for replaying this particular call.
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            call()
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = call()
    eager = call()
    if not isinstance(eager, torch.Tensor):
        eager, captured = eager.last_hidden_state, captured.last_hidden_state
    graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(captured, eager, rtol=0.002, atol=0.002)
    arms = {"eager": call, "replay": graph.replay}
    rows = []
    for index in range(repeats):
        row = {}
        order = tuple(arms) if index % 2 == 0 else tuple(reversed(arms))
        for name in order:
            start = time.perf_counter()
            for _ in range(3):
                arms[name]()
            torch.cuda.synchronize()
            row[name] = (time.perf_counter() - start) * 1000 / 3
        rows.append(row)
    return {"pairs_ms": rows, "eager_ms": statistics.median(row["eager"] for row in rows),
            "replay_ms": statistics.median(row["replay"] for row in rows),
            "paired_speedup": statistics.median(row["eager"] / row["replay"] for row in rows)}


def cupti_sample(call, trace_path):
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                           torch.profiler.ProfilerActivity.CUDA]) as prof:
        with torch.profiler.record_function("hotspot"):
            call()
            torch.cuda.synchronize()
    prof.export_chrome_trace(str(trace_path))
    events = json.loads(trace_path.read_text(encoding="utf-8"))["traceEvents"]
    kernels = [event for event in events if event.get("cat") == "kernel"]
    launches = [event for event in events if event.get("cat") in {"cuda_runtime", "cuda_driver"}
                and "Launch" in event["name"] and "dur" in event]
    ranges = sorted((event["ts"], event["ts"] + event["dur"]) for event in kernels)
    busy = 0
    last_end = float("-inf")
    for start, end in ranges:
        busy += max(0, end - max(start, last_end))
        last_end = max(last_end, end)
    duration = next(event["dur"] for event in events if event.get("name") == "hotspot")
    by_kernel = Counter()
    for event in kernels:
        by_kernel[event["name"]] += event["dur"]
    return {"kernels": len(kernels), "launch_calls": len(launches),
            "launch_api_ms": sum(event["dur"] for event in launches) / 1000,
            "kernel_busy_ms": busy / 1000, "profiled_wall_ms": duration / 1000,
            "top_kernels_total_us": by_kernel.most_common(10)}


def host_launch_sample(call):
    process = ctypes.CDLL(None)
    try:
        start = process.mesh_launch_probe_start
        stop = process.mesh_launch_probe_stop
    except AttributeError:
        return None
    start.argtypes, start.restype = [], None
    stop.argtypes, stop.restype = [ctypes.POINTER(ctypes.c_uint64)], None
    rows = []
    for _ in range(5):
        stats = (ctypes.c_uint64 * 2)()
        torch.cuda.synchronize()
        before = time.perf_counter()
        start()
        try:
            call()
        finally:
            stop(stats)
        torch.cuda.synchronize()
        rows.append({"calls": stats[0], "api_ms": stats[1] / 1_000_000,
                     "wall_ms": (time.perf_counter() - before) * 1000})
    return rows


@torch.inference_mode()
def profile_hot_stages(generator, image, settings, output: Path):
    calls, result = capture_calls(generator, image, settings)
    result.update(launch_proxy=measure_launch((1, 256), 2500), hotspots={})
    for name, (fn, args, kwargs) in calls.items():
        def call():
            return fn(*args, **kwargs)

        row = result["hotspots"][name] = {}
        try:
            row["graph"] = compare_graph(call)
        except (RuntimeError, AssertionError) as error:
            row["graph_error"] = str(error)
            if name == "DiT step":
                # The upstream timestep embedding constructs a CPU tensor.
                # Compare the existing capture-compatible math in both arms.
                denoiser = StaticDenoiser(generator.pipe.model)
                sample, timestep, condition = args

                def capture_ready():
                    return denoiser.forward(sample, timestep, condition["main"])

                try:
                    torch.testing.assert_close(capture_ready(), call(), rtol=.002, atol=.002)
                    row["graph"] = compare_graph(capture_ready)
                    row["graph"]["scope"] = "capture-compatible DiT forward in both arms"
                except (RuntimeError, AssertionError) as adapted_error:
                    row["adapted_graph_error"] = str(adapted_error)
        torch.cuda.empty_cache()
        try:
            row["cupti"] = cupti_sample(call, output / (name.replace(" ", "-") + ".json"))
        except (RuntimeError, StopIteration) as error:
            row["cupti_error"] = str(error)
        row["host_launch_probe"] = host_launch_sample(call)
        spans = OperatorSpans()
        with spans:
            call()
        torch.cuda.synchronize()
        ranges = defaultdict(list)
        for op, start, end in spans.events:
            ranges[op].append(start.elapsed_time(end))
        row["aten_calls"] = spans.counts.total()
        row["top_aten_spans"] = sorted(
            ({"op": op, "n": len(values), "ms": sum(values)} for op, values in ranges.items()),
            key=lambda item: -item["ms"],
        )
        print("profile", name, row.get("graph", {}).get("paired_speedup"),
              "CUDA kernels", row.get("cupti", {}).get("kernels", 0), flush=True)
    return result
