"""CUDA Event roofline with estimated kernel traffic for a counter-free comparison."""

import argparse
import csv
from pathlib import Path

import torch

from benchmarks.kernel_benchmark import cases, measure


def run(out):
    torch.manual_seed(42)
    dim = 4096
    a = torch.randn((dim, dim), device="cuda", dtype=torch.float16)
    b = torch.randn_like(a)
    output = torch.empty_like(a)
    gemm_us = measure(lambda: torch.mm(a, b, out=output), 30)
    del a, b, output
    source = torch.randn(128 * 2**19, device="cuda", dtype=torch.float16)
    destination = torch.empty_like(source)
    copy_us = measure(lambda: destination.copy_(source), 50)
    saturation_tflops = 2 * dim**3 / gemm_us / 1e6
    saturation_gbps = 2 * source.nbytes / copy_us / 1e3
    del source, destination

    # Bytes count each persistent operand once. Tiling, caching and repeated
    # loads can change DRAM traffic; these intensities are algorithm estimates.
    size, width, heads, dim, neighborhood = 512, 1024, 16, 64, 16
    estimates = {
        "attention": (4 * heads * size**2 * dim, 4 * heads * size * dim * 2),
        "adaln": (9 * 2 * size * width, (2 * 2 * size * width + 2 * 2 * width) * 2),
        "sparse": (size * 128 * neighborhood, size * neighborhood * 8 + (2 * size * 128 + size * 128) * 2),
    }
    rows = []
    for name, (operations, bytes_) in estimates.items():
        observed_us = measure(cases(name, size, torch.float16)["triton"], 150)
        rows.append({"kernel": name, "operations_estimate": operations, "operand_bytes_estimate": bytes_,
                     "operations_per_operand_byte": operations / bytes_, "measured_us": observed_us,
                     "effective_gops": operations / observed_us / 1e3, "observed_gemm_ceiling_tflops": saturation_tflops,
                     "observed_copy_ceiling_gbps": saturation_gbps})
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Observed FP16 GEMM {saturation_tflops:.2f} TFLOP/s, D2D copy {saturation_gbps:.1f} GB/s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    run(parser.parse_args().output)
