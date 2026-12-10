"""Is volume decoding limited by kernel launches or by the work inside them?

The stage runs the geo_decoder MLP once per chunk of query points: 65^3 = 274,625
points, 68 calls at the default chunk of 4096. Total arithmetic is fixed by the grid,
so chunk size changes *only* the number of calls. Sweep it and fit

    T(calls) = a + b * calls

b is what one more call costs (launch + any per-call fixed work), a is the part that
scales with points. Compare b with the measured per-op launch cost, and count the ATen
ops per call, to see whether the stage is dispatch-bound.
"""

import argparse
import json
import statistics
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from inference.pipeline import Generator, Settings, load_image
from profiling.kernel_vs_launch import measure_launch

ROOT = Path(__file__).resolve().parents[1]
POINTS = 65 ** 3


class OpCounter(TorchDispatchMode):
    def __init__(self):
        self.count = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        self.count += 1
        return func(*args, **(kwargs or {}))


def timed_volume(vae):
    original = vae.volume_decoder
    state = {"seconds": 0.0}

    def wrapper(*args, **kwargs):
        torch.cuda.synchronize()
        start = time.perf_counter()
        out = original(*args, **kwargs)
        torch.cuda.synchronize()
        state["seconds"] += time.perf_counter() - start
        return out

    vae.volume_decoder = wrapper
    return lambda: 1000.0 * state["seconds"], lambda: setattr(vae, "volume_decoder", original)


def count_ops(gen, image, settings):
    vae = gen.pipe.vae
    original = vae.volume_decoder
    counter = OpCounter()

    def wrapper(*args, **kwargs):
        with counter:
            return original(*args, **kwargs)

    vae.volume_decoder = wrapper
    try:
        gen.generate([image], [42], settings)
    finally:
        vae.volume_decoder = original
    return counter.count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", default="trt")
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--chunks", type=int, nargs="+", default=[1024, 2048, 4096, 8192, 16384, 65536])
    parser.add_argument("--output", type=Path, default=ROOT / "reports/evidence/volume-chunks")
    args = parser.parse_args()

    gen = Generator("fp16", args.variant)
    image = load_image(ROOT / "assets/reference.png")
    launch = measure_launch((1, 1024), 20000)          # per-op launch cost, same method as the figure
    launch_us = float(launch["per_size_us"]["1"])

    rows = []
    for chunks in args.chunks:
        settings = Settings(chunks=chunks)
        gen.generate([image], [42], settings)                    # warm-up
        read, restore = timed_volume(gen.pipe.vae)
        try:
            samples = []
            for _ in range(args.runs):
                gen.generate([image], [42], settings)
                samples.append(read())
        finally:
            restore()
        calls = -(-POINTS // chunks)
        rows.append({"chunks": chunks, "calls": calls, "volume_ms": round(statistics.median(samples), 2)})
        print(f"chunks {chunks:6d}  calls {calls:4d}  volume {rows[-1]['volume_ms']:8.1f} ms")

    ops = count_ops(gen, image, Settings(chunks=4096))
    calls_default = -(-POINTS // 4096)
    ops_per_call = ops / calls_default

    x = np.array([row["calls"] for row in rows], dtype=float)
    y = np.array([row["volume_ms"] for row in rows], dtype=float)
    slope, intercept = np.polyfit(x, y, 1)
    launch_ms = calls_default * ops_per_call * launch_us / 1000.0
    default_ms = next(row["volume_ms"] for row in rows if row["chunks"] == 4096)

    payload = {"variant": args.variant, "points": POINTS, "launch_us": round(launch_us, 3),
               "aten_ops_per_generation": ops, "aten_ops_per_call": round(ops_per_call, 2),
               "rows": rows, "fit": {"per_call_ms": round(float(slope), 3),
                                     "fixed_ms": round(float(intercept), 3)},
               "default_calls": calls_default, "default_volume_ms": default_ms,
               "launch_ms_at_default": round(launch_ms, 2),
               "share_of_volume": round(launch_ms / default_ms, 4)}
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / f"volume-chunks-{args.variant}.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print()
    print(f"each call runs {ops_per_call:.0f} ATen ops, launch {launch_us:.1f} us per op")
    print(f"fit: volume_ms = {intercept:.1f} + {slope:.3f} * calls")
    print(f"default {calls_default} calls: launch side totals {launch_ms:.1f} ms, "
          f"{payload['share_of_volume'] * 100:.1f}% of volume {default_ms:.1f} ms")


if __name__ == "__main__":
    main()
