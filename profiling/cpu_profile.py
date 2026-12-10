"""CPU-side profile of one generation: where the host time goes.

The GPU side is at its measured ceiling (four stages 94-110% of the empirical
roofline, see reports/engine_paths.md), so the remaining lever is the host: how
long Python spends building grids, launching 4096-point decoder calls, copying
tensors across PCIe, and waiting on synchronisations.  This script answers four
questions and writes all of them to one JSON:

1. Which phase owns the wall time, measured with an explicit sync between
   phases so the numbers add up to the end-to-end time.
2. How much of the decoder phase is the engine call itself versus host work
   around it (grid build, chunk loop, fill, download).
3. What the host is actually doing: op counts by operator, sync points, copies.
4. What the thread picture looks like (torch threads, OMP env, context switches).

Run:  bash run.sh trt profiling.cpu_profile --variant trtband
"""

from __future__ import annotations

import argparse
import cProfile
import io
import json
import os
import pstats
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from inference.pipeline import DEFAULTS, Generator, Settings, load_image

PROJECT = Path(__file__).resolve().parents[1]


# --------------------------------------------------------------------------- #
# instrumentation
# --------------------------------------------------------------------------- #
class OpCounter(TorchDispatchMode):
    """Count dispatched operators, so host work is visible as an op histogram."""

    WATCHED = (
        "aten::copy_", "aten::to", "aten::empty", "aten::empty_like", "aten::cat",
        "aten::view", "aten::reshape", "aten::expand", "aten::contiguous",
        "aten::clone", "aten::index", "aten::index_select", "aten::_index_put_impl_",
        "aten::_local_scalar_dense", "aten::item", "aten::nonzero", "aten::max",
        "aten::sum", "aten::mul", "aten::add", "aten::sub", "aten::div",
        "aten::max_pool3d_with_indices",   # coarse occupancy
        "aten::masked_fill_", "aten::fill_",
    )

    def __init__(self) -> None:
        super().__init__()
        self.counts: Counter[str] = Counter()
        self.total = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):  # noqa: D105
        name = str(func)
        self.total += 1
        if name in self.WATCHED:
            self.counts[name] += 1
        return func(*args, **(kwargs or {}))


def _proc_counters() -> dict[str, int]:
    out: dict[str, int] = {}
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith(("voluntary_ctxt_switches:", "nonvoluntary_ctxt_switches:")):
            key, value = line.split(":")
            out[key.strip()] = int(value.strip())
    return out


class Timer:
    """Wall clock with a sync on both ends, so phases do not overlap."""

    def __init__(self) -> None:
        self.rows: list[tuple[str, float]] = []

    def __call__(self, label: str):
        return _Span(self, label)


class _Span:
    def __init__(self, timer: Timer, label: str) -> None:
        self.timer, self.label = timer, label

    def __enter__(self):
        torch.cuda.synchronize()
        self.started = time.perf_counter()
        return self

    def __exit__(self, *exc):
        torch.cuda.synchronize()
        self.timer.rows.append((self.label, (time.perf_counter() - self.started) * 1000))
        return False


# --------------------------------------------------------------------------- #
# measurements
# --------------------------------------------------------------------------- #
def grid_build_cost(bounds: float, resolution: int, repeats: int) -> dict:
    """Pure numpy cost of the dense and coarse query grids the decoder rebuilds."""
    def build(n: int) -> np.ndarray:
        axis = np.linspace(-bounds, bounds, n, dtype=np.float32)
        xs, ys, zs = np.meshgrid(axis, axis, axis, indexing="ij")
        return np.stack((xs, ys, zs), axis=-1).reshape(-1, 3)

    out = {}
    for name, n in (("fine", resolution + 1), ("coarse", resolution // 2 + 1)):
        build(n)  # warm the allocator
        times = []
        for _ in range(repeats):
            started = time.perf_counter()
            build(n)
            times.append((time.perf_counter() - started) * 1000)
        out[name] = {"points": int(n ** 3), "ms_min": round(min(times), 2),
                     "ms_median": round(sorted(times)[len(times) // 2], 2)}
    return out


def phase_profile(gen: Generator, image, settings: Settings, seeds: list[int]) -> dict:
    """Walk the pipeline by hand so every phase can be timed separately."""
    pipe = gen.pipe
    timer = Timer()
    with torch.inference_mode():
        with timer("preprocess"):
            cond_inputs = pipe.prepare_image(image)
            cond_image = cond_inputs.pop("image")
        with timer("image_encoder"):
            cond = pipe.encode_cond(image=cond_image, additional_cond_inputs=cond_inputs,
                                    do_classifier_free_guidance=True, dual_guidance=False)
        with timer("dit_total"):
            from hy3dgen.shapegen.pipelines import retrieve_timesteps
            timesteps, _ = retrieve_timesteps(pipe.scheduler, settings.steps, pipe.device,
                                              sigmas=np.linspace(0, 1, settings.steps))
            rngs = [torch.Generator(device=pipe.device).manual_seed(seed) for seed in seeds]
            latents = pipe.prepare_latents(len(seeds), torch.float32, pipe.device, rngs).to(pipe.dtype)
            step_times: list[float] = []
            for step in timesteps:
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                sample = torch.cat((latents, latents))
                t = step.expand(sample.shape[0]).to(latents.dtype) / pipe.scheduler.config.num_train_timesteps
                positive, negative = gen.denoiser(sample, t, cond, guidance=None).chunk(2)
                noise = negative + settings.guidance * (positive - negative)
                latents = pipe.scheduler.step(noise, step, latents).prev_sample.to(pipe.dtype)
                torch.cuda.synchronize()
                step_times.append((time.perf_counter() - t0) * 1000)
        with timer("vae_decoder"):
            features = pipe.vae(latents / pipe.vae.scale_factor)
        with timer("volume_decoder"):
            grid = pipe.vae.volume_decoder(features, pipe.vae.geo_decoder, bounds=1.01,
                                           num_chunks=settings.chunks,
                                           octree_resolution=settings.resolution,
                                           enable_pbar=False)
        with timer("surface_extractor"):
            outputs = pipe.vae.surface_extractor(grid, mc_level=0.0, bounds=1.01,
                                                 octree_resolution=settings.resolution)
        with timer("export_trimesh"):
            from hy3dgen.shapegen.pipelines import export_to_trimesh
            meshes = export_to_trimesh(outputs)
        with timer("save_mesh_glb"):
            from inference.pipeline import save_mesh
            save_mesh(meshes[0], PROJECT / "reports/evidence/cpu-profile/_probe.glb")
    grid = None
    # surface_extractor 每行返回一个上游的 Latent2MeshOutput，整体是 list；
    # export_to_trimesh 收的就是这个 list（见 surface_extractors.py 的 __call__）。
    vertices = outputs[0].mesh_v if outputs and outputs[0] is not None else None
    faces = outputs[0].mesh_f if outputs and outputs[0] is not None else None
    return {"phases": timer.rows, "dit_steps_ms": [round(x, 2) for x in step_times],
            "vertices": int(len(vertices)), "faces": int(len(faces))}


def chunk_profile(gen: Generator, image, settings: Settings, seeds: list[int]) -> dict:
    """Split the decoder phase into engine calls versus host work around them."""
    pipe = gen.pipe
    engine = pipe.vae.geo_decoder
    calls: list[dict] = []

    original = engine.forward

    def timed_forward(*args, **kwargs):  # noqa: ANN002, ANN003
        # 解码器是用关键字调用的：geo_decoder(queries=..., latents=...)，所以
        # wrapper 必须两种调用方式都接住，否则 TypeError: forward() takes 1 positional argument。
        queries = kwargs.get("queries", args[0] if args else None)
        torch.cuda.synchronize()
        started = time.perf_counter()
        out = original(*args, **kwargs)
        torch.cuda.synchronize()
        calls.append({"points": int(queries.shape[1]), "ms": round((time.perf_counter() - started) * 1000, 3)})
        return out

    engine.forward = timed_forward
    try:
        with torch.inference_mode():
            cond_inputs = pipe.prepare_image(image)
            cond_image = cond_inputs.pop("image")
            cond = pipe.encode_cond(image=cond_image, additional_cond_inputs=cond_inputs,
                                    do_classifier_free_guidance=True, dual_guidance=False)
            from hy3dgen.shapegen.pipelines import retrieve_timesteps
            timesteps, _ = retrieve_timesteps(pipe.scheduler, settings.steps, pipe.device,
                                              sigmas=np.linspace(0, 1, settings.steps))
            rngs = [torch.Generator(device=pipe.device).manual_seed(seed) for seed in seeds]
            latents = pipe.prepare_latents(len(seeds), torch.float32, pipe.device, rngs).to(pipe.dtype)
            for step in timesteps:
                sample = torch.cat((latents, latents))
                t = step.expand(sample.shape[0]).to(latents.dtype) / pipe.scheduler.config.num_train_timesteps
                positive, negative = gen.denoiser(sample, t, cond, guidance=None).chunk(2)
                latents = pipe.scheduler.step(negative + settings.guidance * (positive - negative),
                                              step, latents).prev_sample.to(pipe.dtype)
            features = pipe.vae(latents / pipe.vae.scale_factor)
            torch.cuda.synchronize()
            started = time.perf_counter()
            grid = pipe.vae.volume_decoder(features, pipe.vae.geo_decoder, bounds=1.01,
                                           num_chunks=settings.chunks,
                                           octree_resolution=settings.resolution,
                                           enable_pbar=False)
            torch.cuda.synchronize()
            phase_ms = (time.perf_counter() - started) * 1000
            started = time.perf_counter()
            pipe.vae.surface_extractor(grid, mc_level=0.0, bounds=1.01,
                                       octree_resolution=settings.resolution)
            torch.cuda.synchronize()
            mc_ms = (time.perf_counter() - started) * 1000
    finally:
        engine.forward = original

    total_call = sum(c["ms"] for c in calls)
    return {"phase_ms": round(phase_ms, 2), "mc_ms": round(mc_ms, 2),
            "calls": len(calls), "points_per_call": calls[0]["points"] if calls else 0,
            "call_ms_total": round(total_call, 2),
            "call_ms_median": round(sorted(c["ms"] for c in calls)[len(calls) // 2], 3) if calls else 0.0,
            "host_ms_total": round(phase_ms - total_call, 2),
            "host_share": round((phase_ms - total_call) / phase_ms, 4) if phase_ms else 0.0}


def cprofile_top(gen: Generator, image, settings: Settings, seeds: list[int], limit: int) -> dict:
    profiler = cProfile.Profile()
    profiler.enable()
    gen.generate([image], seeds, settings)
    profiler.disable()
    stream = io.StringIO()
    stats = pstats.Stats(profiler, stream=stream).sort_stats("tottime")
    stats.print_stats(limit)
    text = stream.getvalue()

    stream = io.StringIO()
    stats = pstats.Stats(profiler, stream=stream).sort_stats("cumulative")
    stats.print_stats(str(PROJECT / ""), limit)
    own = stream.getvalue()
    return {"tottime_top": text, "cumulative_project_only": own}


def thread_info() -> dict:
    return {"torch_threads": torch.get_num_threads(),
            "torch_interop_threads": torch.get_num_interop_threads(),
            "cpu_count": os.cpu_count(),
            "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
            "mkl_num_threads": os.environ.get("MKL_NUM_THREADS"),
            "torch_num_threads_env": os.environ.get("TORCH_NUM_THREADS"),
            "affinity": len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None}


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", default="assets/reference.png")
    parser.add_argument("--variant", default="trtband")
    parser.add_argument("--dtype", default="fp16")
    parser.add_argument("--steps", type=int, default=DEFAULTS["steps"])
    parser.add_argument("--resolution", type=int, default=DEFAULTS["resolution"])
    parser.add_argument("--chunks", type=int, default=DEFAULTS["chunks"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=0, help="0 表示不改 torch 线程数")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--json", default="reports/evidence/cpu-profile/profile.json")
    parser.add_argument("--no-cprofile", action="store_true")
    args = parser.parse_args()

    if args.threads > 0:
        torch.set_num_threads(args.threads)

    settings = Settings(steps=args.steps, resolution=args.resolution, chunks=args.chunks)
    image = load_image(PROJECT / args.image)
    seeds = [args.seed]

    started = time.perf_counter()
    gen = Generator(dtype=args.dtype, variant=args.variant)
    load_ms = (time.perf_counter() - started) * 1000

    print(f"[cpu] variant={args.variant} torch={torch.__version__} 线程={torch.get_num_threads()} "
          f"CPU={os.cpu_count()} 加载 {load_ms:.0f} ms")
    gen.generate([image], seeds, settings)  # warm: kernels, allocator, engine

    report: dict = {"variant": args.variant, "settings": vars(settings), "load_ms": round(load_ms, 2),
                    "threads": thread_info()}

    # 1) pure numpy grid build
    report["grid_build"] = grid_build_cost(1.01, args.resolution, args.repeats)

    # 2) phase wall clock
    report["phases"] = phase_profile(gen, image, settings, seeds)

    # 3) decoder internals
    report["decoder"] = chunk_profile(gen, image, settings, seeds)

    # 4) host op histogram + context switches over one generation
    counter = OpCounter()
    before = _proc_counters()
    torch.cuda.synchronize()
    started = time.perf_counter()
    with counter:
        gen.generate([image], seeds, settings)
    torch.cuda.synchronize()
    wall = (time.perf_counter() - started) * 1000
    after = _proc_counters()
    report["dispatch"] = {"wall_ms": round(wall, 2), "ops_total": counter.total,
                          "ops_per_ms": round(counter.total / wall, 2),
                          "watched": dict(counter.counts.most_common(30))}
    report["context_switches"] = {k: after.get(k, 0) - before.get(k, 0) for k in before}

    # 5) cProfile
    if not args.no_cprofile:
        report["cprofile"] = cprofile_top(gen, image, settings, seeds, 25)

    # 6) GPU 忙 / CPU 独占 的分解（单请求口径）
    phases = dict(report["phases"]["phases"])
    dec = report["decoder"]
    gpu_busy = (phases.get("dit_total", 0.0) + phases.get("image_encoder", 0.0)
                + phases.get("vae_decoder", 0.0) + phases.get("volume_decoder", 0.0)
                - dec["host_ms_total"])
    cpu_only = (phases.get("preprocess", 0.0) + phases.get("surface_extractor", 0.0)
                + phases.get("export_trimesh", 0.0) + phases.get("save_mesh_glb", 0.0)
                + dec["host_ms_total"])
    total = gpu_busy + cpu_only
    report["split"] = {"gpu_busy_ms": round(gpu_busy, 2), "cpu_only_ms": round(cpu_only, 2),
                       "total_ms": round(total, 2),
                       "cpu_share": round(cpu_only / total, 4) if total else 0.0}

    target = PROJECT / args.json
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, indent=2, ensure_ascii=False))

    print("\n== 线程 ==")
    for key, value in report["threads"].items():
        print(f"  {key:22s} {value}")
    print("\n== 网格生成（纯 numpy，每次生成都要重做） ==")
    for name, item in report["grid_build"].items():
        print(f"  {name:6s} {item['points']:7d} 点  min {item['ms_min']:6.2f} ms  median {item['ms_median']:6.2f} ms")
    print("\n== 阶段墙钟（每段前后 sync） ==")
    for label, ms in report["phases"]["phases"]:
        print(f"  {label:24s} {ms:8.2f} ms")
    print(f"  {'sum':24s} {sum(ms for _, ms in report['phases']['phases']):8.2f} ms")
    print(f"  DiT 每步: {report['phases']['dit_steps_ms']}")
    split = report["split"]
    print(f"\n== GPU 忙 / CPU 独占 ==")
    print(f"  GPU 忙     {split['gpu_busy_ms']:8.2f} ms  {100 * (1 - split['cpu_share']):5.1f}%")
    print(f"  CPU 独占   {split['cpu_only_ms']:8.2f} ms  {100 * split['cpu_share']:5.1f}%   <- 重叠优化最多能吃掉这块")
    print("\n== 场解码内部 ==")
    dec = report["decoder"]
    for key in ("phase_ms", "call_ms_total", "call_ms_median", "calls", "points_per_call",
                "host_ms_total", "host_share", "mc_ms"):
        print(f"  {key:16s} {dec[key]}")
    print("\n== 一次生成的算子统计 ==")
    print(f"  总算子 {report['dispatch']['ops_total']}  wall {report['dispatch']['wall_ms']} ms "
          f"({report['dispatch']['ops_per_ms']} 个/ms)")
    for name, count in list(report["dispatch"]["watched"].items())[:18]:
        print(f"  {name:34s} {count}")
    print(f"  上下文切换 {report['context_switches']}")

    if not args.no_cprofile:
        print("\n== cProfile：自身耗时 top ==")
        print(report["cprofile"]["tottime_top"][:4000])
        print("\n== cProfile：项目内累计耗时 ==")
        print(report["cprofile"]["cumulative_project_only"][:3000])

    print(f"\n[cpu] 写入 {target}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
