import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import median


def analyze(result, trace):
    samples = json.loads(result.read_text())["samples"]
    stages = sorted(((name, round(median(s["stages"][name]["ms"] for s in samples), 2))
                     for name in samples[0]["stages"]), key=lambda item: -item[1])
    report = {"stage_wall_ms_median": dict(stages), "top3": stages[:3],
              "peak_allocated_mib": max(s["memory"]["peak_allocated_mib"] for s in samples),
              "peak_reserved_mib": max(s["memory"]["peak_reserved_mib"] for s in samples)}
    if trace:
        events = json.loads(trace.read_text())["traceEvents"]
        gpu = [event for event in events if event.get("cat") == "kernel" and "dur" in event and "ts" in event]
        cpu_ops = Counter(event["name"] for event in events if event.get("cat") == "cpu_op")
        gpu_totals = Counter()
        for event in gpu:
            gpu_totals[event["name"]] += event.get("dur", 0)
        intervals = sorted((event["ts"], event["ts"] + event["dur"]) for event in gpu)
        busy = 0.0
        if intervals:
            start, end = intervals[0]
            for left, right in intervals[1:]:
                if left > end:
                    busy += end - start
                    start = left
                end = max(end, right)
            busy += end - start
            span = end - intervals[0][0]
        else:
            span = 0.0
        report.update(cuda_kernel_events=len(gpu), gpu_top_cuda_us=gpu_totals.most_common(10),
                      total_small_kernel_events=sum(event.get("dur", 0) < 10 for event in gpu) if gpu else None,
                      trace_kernel_span_us=round(span, 2), trace_kernel_busy_us=round(busy, 2),
                      trace_kernel_active_pct=round(100 * busy / span, 2) if span else None,
                      cuda_memcpy_events=sum(event.get("cat") == "gpu_memcpy" for event in events),
                      cpu_ops=dict(cpu_ops.most_common(20)))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("result", type=Path)
    parser.add_argument("--trace", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(analyze(args.result, args.trace), indent=2), encoding="utf-8")
