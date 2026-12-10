"""Micro-benchmarks for the host-side costs the CPU profile flagged.

The full-run profile (profiling/cpu_profile.py) showed two suspicious numbers:
68 calls to ``Tensor.to`` costing 171 ms of host time (2.5 ms each, far too
uniform to be data movement of 48 KB) and ``retrieve_timesteps`` at 90 ms.
Both are cheap to isolate, so measure them one by one with the data sizes the
pipeline actually uses.

Run:  bash run.sh trt profiling.cpu_ops
"""

from __future__ import annotations

import json
import statistics
import time
from pathlib import Path

import numpy as np
import torch

PROJECT = Path(__file__).resolve().parents[1]
REPEATS = 30


def bench(label: str, fn, repeats: int = REPEATS) -> dict:
    fn()  # warm
    times = []
    for _ in range(repeats):
        started = time.perf_counter()
        fn()
        times.append((time.perf_counter() - started) * 1e6)
    return {"label": label, "median_us": round(statistics.median(times), 2),
            "min_us": round(min(times), 2), "max_us": round(max(times), 2)}


def main() -> int:
    rows: list[dict] = []
    device = "cuda"

    # --- 1. pageable vs pinned host-to-device of the real chunk size --------
    chunk = np.random.rand(4096, 3).astype(np.float32)          # 48 KiB, one decoder chunk
    grid = np.random.rand(274625, 3).astype(np.float32)          # 3.1 MiB, whole grid
    chunk_t = torch.from_numpy(chunk)
    grid_t = torch.from_numpy(grid)

    rows.append(bench("H2D pageable 48 KiB", lambda: chunk_t.to(device, non_blocking=False)))
    rows.append(bench("H2D pageable 3.1 MiB", lambda: grid_t.to(device, non_blocking=False)))

    chunk_pinned = torch.from_numpy(chunk).pin_memory()
    grid_pinned = torch.from_numpy(grid).pin_memory()
    # 预热一次，让分配器把目标张量准备好
    dst_small = torch.empty_like(chunk_pinned, device=device)
    dst_big = torch.empty_like(grid_pinned, device=device)

    def pinned_small() -> None:
        dst_small.copy_(chunk_pinned, non_blocking=True)

    def pinned_big() -> None:
        dst_big.copy_(grid_pinned, non_blocking=True)

    rows.append(bench("H2D pinned+non_blocking 48 KiB", pinned_small))
    rows.append(bench("H2D pinned+non_blocking 3.1 MiB", pinned_big))

    # --- 2. device-to-host of the field volume -----------------------------
    volume = torch.rand(2, 65, 65, 65, device=device, dtype=torch.float32)
    rows.append(bench("D2H 2x65^3 fp32 (2.2 MiB)", lambda: volume.cpu()))

    # --- 3. synchronise on an idle stream ----------------------------------
    torch.cuda.synchronize()
    rows.append(bench("cuda synchronize (idle)", lambda: torch.cuda.synchronize()))

    # --- 4. the two schedule-related suspects ------------------------------
    def make_generator() -> None:
        torch.Generator(device=device).manual_seed(42)

    rows.append(bench("torch.Generator(device=cuda).manual_seed", make_generator))

    # 上游包的 __init__ 会连带把可选的 MeshLab 编辑依赖拉起来，models/baseline.py
    # 的做法是塞一个只有 __path__ 的桩包绕开它；这里照抄同一个办法。
    import sys
    from types import ModuleType
    upstream = PROJECT / ".assets/upstream"
    sys.path.insert(0, str(upstream))
    shape = ModuleType("hy3dgen.shapegen")
    shape.__path__ = [str(upstream / "hy3dgen/shapegen")]
    sys.modules.setdefault("hy3dgen.shapegen", shape)
    from hy3dgen.shapegen.schedulers import FlowMatchEulerDiscreteScheduler

    scheduler = FlowMatchEulerDiscreteScheduler(shift=1.0, use_dynamic_shifting=False)
    sigmas = np.linspace(0, 1, 6)

    def retrieve() -> None:
        from hy3dgen.shapegen.pipelines import retrieve_timesteps
        retrieve_timesteps(scheduler, 6, device, sigmas=sigmas)

    rows.append(bench("retrieve_timesteps", retrieve))

    # --- 5. numpy grid build (already known cheap, kept for the record) ----
    def build_grid() -> None:
        axis = np.linspace(-1.01, 1.01, 65, dtype=np.float32)
        xs, ys, zs = np.meshgrid(axis, axis, axis, indexing="ij")
        np.stack((xs, ys, zs), axis=-1).reshape(-1, 3)

    rows.append(bench("numpy grid 65^3", build_grid))

    print(f"{'操作':38s} {'中位 us':>10s} {'最小':>9s} {'最大':>9s}")
    for row in rows:
        print(f"{row['label']:38s} {row['median_us']:10.2f} {row['min_us']:9.2f} {row['max_us']:9.2f}")

    target = PROJECT / "reports/evidence/cpu-profile/ops.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps({"device": torch.cuda.get_device_name(0), "rows": rows},
                                 indent=2, ensure_ascii=False))
    print(f"\n[cpu-ops] 写入 {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
