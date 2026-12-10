"""Split the field-sampling stage into volume decoding and surface extraction.

`inference/pipeline.py` reports `field_and_marching_cubes` as one number, which is
too coarse now that DiT has been replaced: volume decoding runs the geo_decoder MLP
over chunks of query points (GPU work, shape-driven), while surface extraction runs
Marching Cubes (mostly CPU geometry). They need different fixes, so measure them
apart instead of guessing.

Both halves are wrapped at the instance level, so `hy3dgen` stays untouched. Each
call is followed by `torch.cuda.synchronize()`: that inflates the wall slightly, but
without it a GPU half hands its time to whichever half happens to sync next.
"""

import argparse
import json
import time
from pathlib import Path

import torch

from inference.pipeline import Generator, Settings, load_image

ROOT = Path(__file__).resolve().parents[1]


def split(gen, image, settings, *, runs):
    pipe = gen.pipe
    vae = pipe.vae
    totals = {"volume_decoding": 0.0, "surface_extraction": 0.0}
    calls = {"volume_decoding": 0, "surface_extraction": 0}

    original_volume = vae.volume_decoder
    original_extract = vae.surface_extractor

    def timed(name, fn):
        def wrapper(*args, **kwargs):
            torch.cuda.synchronize()
            start = time.perf_counter()
            out = fn(*args, **kwargs)
            torch.cuda.synchronize()
            totals[name] += time.perf_counter() - start
            calls[name] += 1
            return out
        return wrapper

    vae.volume_decoder = timed("volume_decoding", original_volume)
    vae.surface_extractor = timed("surface_extraction", original_extract)
    try:
        rows = []
        for _ in range(runs):
            before = dict(totals)
            _, report = gen.generate([image], [42], settings, inspect=True)
            rows.append({"stage_ms": report["stages"]["field_and_marching_cubes"]["ms"],
                         "volume_ms": 1000.0 * (totals["volume_decoding"] - before["volume_decoding"]),
                         "surface_ms": 1000.0 * (totals["surface_extraction"] - before["surface_extraction"])})
    finally:
        vae.volume_decoder = original_volume
        vae.surface_extractor = original_extract

    # The first measured run carries allocator warm-up (the chunk buffers of the
    # volume decoder are allocated on demand), so report every run and let the
    # caller read the trend instead of hiding it inside an average.
    ms = {name: sum(row[{"volume_decoding": "volume_ms",
                         "surface_extraction": "surface_ms"}[name]] for row in rows) / runs
          for name in totals}
    return {"stage_ms": sum(row["stage_ms"] for row in rows) / runs, "halves_ms": ms,
            "rows": rows,
            "calls_per_run": {name: count / runs for name, count in calls.items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", default="trt", choices=("baseline", "trt", "compile"))
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--output", type=Path, default=ROOT / "reports/evidence/stage-split")
    args = parser.parse_args()

    gen = Generator("fp16", args.variant)
    image = load_image(ROOT / "assets/reference.png")
    settings = Settings()
    gen.generate([image], [42], settings)                      # warm-up, not counted
    result = split(gen, image, settings, runs=args.runs)

    stage = result["stage_ms"]
    halves = result["halves_ms"]
    other = stage - sum(halves.values())
    args.output.mkdir(parents=True, exist_ok=True)
    payload = {"variant": args.variant, "runs": args.runs, "stage_ms": round(stage, 2),
               "halves_ms": {k: round(v, 2) for k, v in halves.items()},
               "other_ms": round(other, 2),
               "rows": [{k: round(v, 2) for k, v in row.items()} for row in result["rows"]],
               "calls_per_run": result["calls_per_run"]}
    (args.output / f"split-{args.variant}.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(f"variant {args.variant}  阶段总计 {stage:.1f} ms（{args.runs} 次平均）")
    for name, value in halves.items():
        print(f"  {name:20s} {value:8.1f} ms  {value / stage * 100:5.1f}%  "
              f"调用 {result['calls_per_run'][name]:.0f} 次")
    print(f"  {'其他（网格转换等）':20s} {other:8.1f} ms  {other / stage * 100:5.1f}%")
    print("逐次：")
    for index, row in enumerate(result["rows"], 1):
        print(f"  第 {index} 次  阶段 {row['stage_ms']:7.1f}  "
              f"volume {row['volume_ms']:7.1f}  surface {row['surface_ms']:6.1f}")


if __name__ == "__main__":
    main()
