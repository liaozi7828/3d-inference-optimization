import argparse
import csv
from pathlib import Path

import torch
import torch.nn.functional as F
import yaml

from kernels.attention.online import online_attention
from kernels.layernorm.adaln import adaln
from kernels.sparse_ops.aggregate import gather_mean, torch_gather_mean


def cases(name, n, dtype):
    def rand(*shape):
        return torch.randn(*shape, dtype=dtype, device="cuda")

    if name == "attention":
        q, k, v = (rand(1, 16, n, 64) for _ in range(3))
        return {"eager": lambda: ((q @ k.transpose(-1, -2)) * 0.125).softmax(-1) @ v,
                "production_sdpa": lambda: F.scaled_dot_product_attention(q, k, v),
                "triton": lambda: online_attention(q, k, v)}
    if name == "adaln":
        x, scale, bias = rand(2, n, 1024), rand(2, 1, 1024), rand(2, 1, 1024)
        return {"eager": lambda: (1 + scale) * F.layer_norm(x, (1024,), eps=1e-6) + bias,
                "triton": lambda: adaln(x, scale, bias)}
    features = rand(n * 2, 128)
    neighbors = torch.randint(-1, n * 2, (n, 16), device="cuda")
    return {"eager": lambda: torch_gather_mean(features, neighbors),
            "triton": lambda: gather_mean(features, neighbors)}


def measure(fn, repeats):
    for _ in range(6):
        fn()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(repeats):
        fn()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) * 1000 / repeats


def run(args):
    torch.manual_seed(42)
    rows = []
    for name in args.kernels:
        for dtype in (torch.float16, torch.bfloat16):
            for size in args.sizes:
                variants = cases(name, size, dtype)
                expected = variants.get("production_sdpa", variants["eager"])()
                triton_result = variants["triton"]()
                tolerance = 0.065 if dtype == torch.bfloat16 else 0.012
                torch.testing.assert_close(triton_result, expected, atol=tolerance, rtol=0.02)
                error = float((triton_result.float() - expected.float()).abs().max())
                for implementation, fn in variants.items():
                    with torch.cuda.nvtx.range(f"{name}/{dtype}/{size}/{implementation}"):
                        elapsed = measure(fn, args.repeats)
                    rows.append({"kernel": name, "tokens_or_rows": size, "dtype": str(dtype),
                                 "impl": implementation, "us": round(elapsed, 3), "triton_max_abs": error})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows)} measurements in {args.output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="CUDA event benchmarks for project Triton kernels")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=100)
    parser.add_argument("--sizes", type=int, nargs="+", default=yaml.safe_load(Path("configs/benchmark.yaml").read_text())["kernel_sizes"])
    parser.add_argument("--kernels", nargs="+", choices=("attention", "adaln", "sparse"), default=["attention", "adaln", "sparse"])
    run(parser.parse_args())
