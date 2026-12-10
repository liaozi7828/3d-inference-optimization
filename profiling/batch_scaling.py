"""Measure how wall time scales with the pipeline batch size.

The point is to separate two costs that the per-request profile cannot tell
apart: the part of a request that is paid *once per batch* (Python dispatch,
kernel launches, image decoding, GLB export) and the part paid *per sample*
(GPU work and the per-sample cubic decode).

Protocol, so the number is not an artefact of drift:

* one process, one generator, one image;
* a warm-up call at the largest batch first (engines built, caches hot);
* rounds alternate the batch order (1,2 then 2,1) and each (batch) cell is
  reported as the median over rounds;
* every row records both the outer wall time and the pipeline's own
  ``wall_ms``; the two must agree or the row is flagged.

Run inside the project container::

    bash run.sh trt profiling.batch_scaling --variant baseline
    bash run.sh trt profiling.batch_scaling --variant trtband
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import torch
from PIL import Image

from inference.pipeline import Generator, Settings

OUT = Path("reports/evidence/cpu-profile")


def median(values: list[float]) -> float:
    return round(statistics.median(values), 2)


def main() -> int:
    parser = argparse.ArgumentParser(description="Batch scaling of the end-to-end pipeline")
    parser.add_argument("--variant", default="trtband")
    parser.add_argument("--steps", type=int, default=6)
    parser.add_argument("--resolution", type=int, default=64)
    parser.add_argument("--chunks", type=int, default=4096)
    parser.add_argument("--sizes", default="1,2")
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--image", default="assets/reference.png")
    parser.add_argument("--out", default=str(OUT / "batch_scaling.json"))
    args = parser.parse_args()

    sizes = [int(x) for x in args.sizes.split(",") if x.strip()]
    seeds = [42, 43, 44, 45]
    settings = Settings(steps=args.steps, resolution=args.resolution, chunks=args.chunks)

    t0 = time.perf_counter()
    gen = Generator("fp16", args.variant)
    load_ms = round((time.perf_counter() - t0) * 1000, 1)
    image = Image.open(args.image).convert("RGBA")

    # Warm up at the largest batch: engine build, cuBLAS heuristics, Triton
    # autotune and the allocator all land here, not in the measured cells.
    largest = max(sizes)
    gen.generate([image] * largest, seeds[:largest], settings)
    torch.cuda.synchronize()

    cells: dict[int, list[dict]] = {n: [] for n in sizes}
    for rnd in range(args.rounds):
        order = sizes if rnd % 2 == 0 else list(reversed(sizes))
        for n in order:
            torch.cuda.synchronize()
            start = time.perf_counter()
            meshes, data = gen.generate([image] * n, seeds[:n], settings)
            torch.cuda.synchronize()
            wall = (time.perf_counter() - start) * 1000
            if any(mesh is None or not len(mesh.faces) for mesh in meshes):
                raise ValueError(f"batch {n} produced an empty mesh")
            stages = ({name: round(value["ms"], 2) for name, value in data["stages"].items()}
                      if data.get("stages") else {})
            cells[n].append({"round": rnd, "wall_ms": round(wall, 2), "pipeline_ms": data["wall_ms"],
                             "per_sample_ms": round(wall / n, 2), "peak_mib": data["memory"]["peak_allocated_mib"],
                             "matched": abs(wall - data["wall_ms"]) < 5.0, "stages": stages,
                             "faces": [int(len(mesh.faces)) for mesh in meshes]})

    # One extra pass per batch with stage timers on. stage() synchronises around
    # every stage, so these wall times are not comparable with the timed cells
    # above; they are only used for the per-stage split.
    stage_pass = {}
    for n in sizes:
        _, data = gen.generate([image] * n, seeds[:n], settings, inspect=True)
        stage_pass[n] = {name: round(value["ms"], 2) for name, value in data["stages"].items()}

    summary = {}
    for n, rows in cells.items():
        summary[n] = {
            "per_sample_ms": median([row["per_sample_ms"] for row in rows]),
            "wall_ms": median([row["wall_ms"] for row in rows]),
            "stages": stage_pass.get(n, {}),
            "per_sample_stage_ms": {k: round(v / n, 2) for k, v in stage_pass.get(n, {}).items()},
            "peak_mib": rows[0]["peak_mib"],
            "faces": rows[0]["faces"],
        }

    # T(n) = fixed + n * per_sample, solved from the two smallest batches.
    fixed = per_sample = None
    if 1 in summary and 2 in summary:
        one, two = summary[1]["wall_ms"], summary[2]["wall_ms"]
        per_sample = round(two - one, 2)
        fixed = round(one - per_sample, 2)
        for n, row in summary.items():
            row["predicted_ms"] = round(fixed + n * per_sample, 2)
            row["error_pct"] = round(100 * (row["predicted_ms"] - row["wall_ms"]) / row["wall_ms"], 2)

    report = {"variant": args.variant, "settings": {"steps": args.steps, "resolution": args.resolution,
                                                    "chunks": args.chunks},
              "load_ms": load_ms, "rounds": args.rounds, "fixed_ms": fixed, "per_sample_ms": per_sample,
              "models": summary, "rows": cells}
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=1))

    print(f"variant {args.variant}  load {load_ms:.0f} ms  rounds {args.rounds}")
    print(f"{'batch':>5} {'wall':>9} {'per sample':>11} {'predicted':>10} {'err':>7}")
    for n, row in summary.items():
        print(f"{n:>5} {row['wall_ms']:>9.1f} {row['per_sample_ms']:>11.1f} "
              f"{row.get('predicted_ms', float('nan')):>10.1f} {row.get('error_pct', float('nan')):>7.2f}")
    if fixed is not None:
        print(f"\nT(n) = {fixed:.1f} ms 每批固定 + n * {per_sample:.1f} ms 每样本")
        if per_sample > 0:
            print(f"吞吐上限 = 1000 / {per_sample:.1f} ms = {1000 / per_sample:.3f} 样本/s")
            print(f"batch=1 时固定开销占墙钟 {100 * fixed / summary[1]['wall_ms']:.1f}%")
    print(f"\n写入 {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
