"""Capture selected ATen ranges with timestamps from the CUDA stream."""

import argparse
import json
import time
from collections import Counter
from pathlib import Path

import torch
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_leaves

from inference.pipeline import Generator, Settings, load_image


SELECTED = {"aten::linear", "aten::matmul", "aten::mm", "aten::addmm", "aten::bmm", "aten::conv2d",
            "aten::convolution", "aten::layer_norm", "aten::native_layer_norm", "aten::scaled_dot_product_attention",
            "aten::_native_multi_head_attention", "aten::_transformer_encoder_layer_fwd",
            "aten::to", "aten::_to_copy", "aten::copy_", "aten::_scaled_mm"}


class EventRecorder(TorchDispatchMode):
    def __init__(self):
        self.records = []
        self.observed = Counter()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        name = func._schema.name
        self.observed[name] += 1
        selected = name in SELECTED or name.startswith("aten::_scaled_dot_product")
        if not selected or not any(isinstance(value, torch.Tensor) and value.is_cuda
                                   for value in tree_leaves((args, kwargs))):
            return func(*args, **kwargs)
        begin = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        cpu = time.perf_counter_ns()
        stream = torch.cuda.current_stream()
        begin.record(stream)
        result = func(*args, **kwargs)
        end.record(stream)
        self.records.append((name, begin, end, cpu, time.perf_counter_ns(), stream.cuda_stream))
        return result


def run(args):
    args.output.mkdir(parents=True, exist_ok=True)
    model = Generator("fp16", args.variant)
    image = load_image(Path("assets/reference.png"))
    settings = Settings()
    model.generate([image], [42], settings)
    anchor = torch.cuda.Event(enable_timing=True)
    anchor.record()
    host_anchor = time.perf_counter_ns()
    recorder = EventRecorder()
    with recorder:
        _, result = model.generate([image], [42], settings, inspect=True)
    torch.cuda.synchronize()
    totals, counts = Counter(), Counter()
    traces = []
    for name, begin, end, cpu_begin, cpu_end, stream in recorder.records:
        elapsed = max(0, 1000 * begin.elapsed_time(end))
        totals[name] += elapsed
        counts[name] += 1
        traces.extend((
            {"name": name, "cat": "host dispatch", "ph": "X", "pid": 0, "tid": 0,
             "ts": (cpu_begin - host_anchor) / 1000, "dur": (cpu_end - cpu_begin) / 1000},
            {"name": name, "cat": "CUDA event range", "ph": "X", "pid": 1, "tid": stream,
             "ts": anchor.elapsed_time(begin) * 1000, "dur": elapsed},
        ))
    (args.output / "timeline.json").write_text(json.dumps({"traceEvents": traces}), encoding="utf-8")
    output = {"variant": args.variant, "selected_operator_calls": len(recorder.records), "stages": result["stages"],
              "cuda_events_per_operator": [{"operator": name, "calls": counts[name], "stream_range_ms": round(us / 1e3, 3)}
                                           for name, us in totals.most_common()],
              "top_dispatch_counts": recorder.observed.most_common(30),
              "scope": "ATen stream event ranges include CPU submission gaps; no per-kernel counters"}
    (args.output / "summary.json").write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(json.dumps(output["cuda_events_per_operator"], indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--variant", choices=("baseline", "fp8"), default="baseline")
    run(parser.parse_args())
