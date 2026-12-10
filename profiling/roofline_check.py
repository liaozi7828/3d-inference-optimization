"""How close is each stage to this GPU's measured ceiling?

Two numbers decide whether an optimisation has anywhere left to go:

* the arithmetic ceiling, measured here as a large fp16 matmul (tensor cores, fp32
  accumulate), and
* what the stage actually achieves, counted FLOPs divided by the stage's measured
  milliseconds.

A stage well under the ceiling is either memory bound, dispatch bound, or badly
scheduled; this script prints the arithmetic intensity next to the machine balance so
the three cases can be told apart. Timing comes from the benchmark's ``result.json``
files so the numbers line up with the tables in ``reports/engine_paths.md``.
"""

import json
import pathlib
import time

import torch
from torch.utils.flop_counter import FlopCounterMode

from inference.pipeline import Generator, Settings, load_image

ROOT = pathlib.Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "reports/evidence"
CACHE = ROOT / ".engine-cache"


def measure_peak(sizes: tuple[int, ...] = (2048, 4096), repeats: int = 4) -> float:
    """Best fp16 matmul FLOP/s over a couple of sizes (tensor cores, fp32 accumulate).

    The size matters more than one would like: n=2048 reaches 33.6 TFLOP/s on this
    laptop while n=8192 only manages 26.7, so quoting a single large matmul would
    understate the ceiling by 20% and make every stage look like it beats the peak.
    """
    best_overall = 0.0
    for size in sizes:
        a = torch.randn(size, size, device="cuda", dtype=torch.float16)
        b = torch.randn(size, size, device="cuda", dtype=torch.float16)
        for _ in range(3):
            a @ b
        torch.cuda.synchronize()
        best = float("inf")
        for _ in range(5):
            started = time.perf_counter()
            for _ in range(repeats):
                a @ b
            torch.cuda.synchronize()
            best = min(best, (time.perf_counter() - started) / repeats)
        best_overall = max(best_overall, 2 * size ** 3 / best)
        del a, b
        torch.cuda.empty_cache()
    return best_overall


def measure_bandwidth(mib: int = 512) -> float:
    """Device-to-device copy GB/s, the same probe the project's roofline used."""
    source = torch.empty(mib * 2 ** 20, dtype=torch.uint8, device="cuda")
    target = torch.empty_like(source)
    for _ in range(3):
        target.copy_(source)
    torch.cuda.synchronize()
    best = float("inf")
    for _ in range(5):
        started = time.perf_counter()
        target.copy_(source)
        torch.cuda.synchronize()
        best = min(best, time.perf_counter() - started)
    return 2 * mib * 2 ** 20 / best / 1e9


def stage_ms(name: str, file_name: str) -> float:
    data = json.loads((EVIDENCE / "engine-paths" / file_name / "result.json").read_text())
    values = [sample["stages"][name]["ms"] for sample in data["samples"]]
    return sum(values) / len(values)


def main():
    peak = measure_peak()
    bandwidth = measure_bandwidth()
    balance = peak / (bandwidth * 1e9)
    print(f"峰值 fp16 矩阵乘 {peak / 1e12:.1f} TFLOP/s | D2D 拷贝 {bandwidth:.1f} GB/s "
          f"| 机器平衡点 {balance:.0f} FLOP/byte")

    generator = Generator("fp16", "baseline")
    pipe = generator.pipe
    settings = Settings()
    image = load_image(ROOT / "assets/reference.png")
    cond_inputs = pipe.prepare_image([image])
    pixels = cond_inputs.pop("image")

    with FlopCounterMode(display=False) as counter:
        cond = pipe.encode_cond(image=pixels, additional_cond_inputs=cond_inputs,
                                do_classifier_free_guidance=True, dual_guidance=False)
    encoder_flops = counter.get_total_flops()

    sample = torch.randn(2, 512, 64, device="cuda", dtype=torch.float16)
    timestep = torch.full((2,), 0.5, device="cuda", dtype=torch.float16)
    with FlopCounterMode(display=False) as counter:
        generator.denoiser(sample, timestep, cond, guidance=None)
    dit_step_flops = counter.get_total_flops()

    decoder = pipe.vae.geo_decoder
    queries = torch.rand(1, 4096, 3, device="cuda", dtype=torch.float16) * 2 - 1
    latents = torch.randn(1, 512, 1024, device="cuda", dtype=torch.float16)
    with FlopCounterMode(display=False) as counter:
        decoder(queries=queries, latents=latents)
    field_chunk_flops = counter.get_total_flops()

    steps = settings.steps
    # Both sides come from one run each, so the numbers inside a row were measured
    # under the same clock state. Clocks drift 20-35% between runs on this laptop,
    # which is why the baseline row is not reused from yesterday's table.
    field_decode_share = 0.971  # volume_decoding / field_and_marching_cubes
    rows = [
        {"stage": "image_encoder", "flops": encoder_flops,
         "ms_baseline": stage_ms("image_encoder", "baseline-today.json"),
         "ms_engine": stage_ms("image_encoder", "trtfull3.json")},
        {"stage": "diffusion_transformer", "flops": dit_step_flops * steps,
         "ms_baseline": stage_ms("diffusion_transformer", "baseline-today.json"),
         "ms_engine": stage_ms("diffusion_transformer", "trtfull3.json")},
        # 68 chunks of 4096 queries cover the 65^3 grid at this resolution.
        {"stage": "field_decoding", "flops": field_chunk_flops * 68,
         "ms_baseline": stage_ms("field_and_marching_cubes", "baseline-today.json") * field_decode_share,
         "ms_engine": stage_ms("field_and_marching_cubes", "trtfull3.json") * field_decode_share},
    ]
    for row in rows:
        row["tflops_baseline"] = row["flops"] / row["ms_baseline"] / 1e9
        row["tflops_engine"] = row["flops"] / row["ms_engine"] / 1e9
        row["pct_peak"] = 100 * row["tflops_engine"] / (peak / 1e12)
        print(f"{row['stage']:26s} {row['flops'] / 1e12:7.2f} TFLOP  "
              f"baseline {row['ms_baseline']:7.1f} ms ({row['tflops_baseline']:6.1f} TFLOP/s)  "
              f"engine {row['ms_engine']:7.1f} ms ({row['tflops_engine']:6.1f} TFLOP/s, "
              f"{row['pct_peak']:5.1f}% 峰值)")

    destination = EVIDENCE / "roofline-check"
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "roofline.json").write_text(json.dumps({
        "peak_tflops": peak / 1e12, "bandwidth_gbs": bandwidth, "balance": balance,
        "rows": rows, "field_chunk_flops": field_chunk_flops,
        "dit_step_flops": dit_step_flops, "encoder_flops": encoder_flops,
    }, indent=2), encoding="utf-8")
    print(f"-> {destination / 'roofline.json'}")


if __name__ == "__main__":
    main()
