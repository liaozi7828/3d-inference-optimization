"""Numerical check for the field-decoder engine: engine vs PyTorch on real inputs.

The mesh comparison in benchmarks/quality.py is the end-to-end check, but it can
hide a wrong engine behind a plausible-looking surface. This compares the numbers
that produce the surface: one real query chunk, same latents, both paths.
"""

import argparse
from pathlib import Path

import torch

from inference.pipeline import Generator, Settings, load_image
from models.volume_engine import GeoDecoderEngine

ROOT = Path(__file__).resolve().parents[1]


def capture_chunk(gen, image):
    """Run one baseline generation and keep the first (queries, latents) pair."""
    captured = {}
    decoder = gen.pipe.vae.geo_decoder
    original = decoder.forward

    def spy(*, queries=None, query_embeddings=None, latents=None):
        if not captured:
            captured["queries"] = queries.detach().clone()
            captured["latents"] = latents.detach().clone()
        return original(queries=queries, query_embeddings=query_embeddings, latents=latents)

    decoder.forward = spy
    try:
        gen.generate([image], [42], Settings(), inspect=True)
    finally:
        decoder.forward = original
    return captured["queries"], captured["latents"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, default=ROOT / "assets/reference.png")
    parser.add_argument("--rebuild", action="store_true")
    args = parser.parse_args()

    gen = Generator("fp16", "baseline")
    queries, latents = capture_chunk(gen, load_image(args.image))
    print(f"queries {tuple(queries.shape)} {queries.dtype}  latents {tuple(latents.shape)} {latents.dtype}")

    decoder = gen.pipe.vae.geo_decoder
    with torch.inference_mode():
        reference = decoder(queries=queries, latents=latents).float().clone()
        engine = GeoDecoderEngine(decoder, rebuild=args.rebuild)
        engine(queries=queries, latents=latents)          # 首调负责导出与构建
        got = engine(queries=queries, latents=latents).float().clone()

    diff = (got - reference).abs()
    scale = reference.abs().mean().item()
    cosine = torch.nn.functional.cosine_similarity(got.flatten(), reference.flatten(), dim=0).item()
    print(f"reference |x| 均值 {scale:.6f}  范围 [{reference.min().item():.4f}, {reference.max().item():.4f}]")
    print(f"最大绝对差 {diff.max().item():.3e}  平均绝对差 {diff.mean().item():.3e}  "
          f"相对误差 {diff.mean().item() / max(scale, 1e-9):.4%}")
    print(f"余弦相似度 {cosine:.8f}")

    # 这块算术到底有多少：用 aten 级计数器数出来，而不是按公式估。
    # 有了它才能判断「再加 kernel 融合」还有没有空间。
    from torch.utils.flop_counter import FlopCounterMode

    with torch.inference_mode(), FlopCounterMode(display=False) as counter:
        decoder(queries=queries, latents=latents)
    flops = counter.get_total_flops()
    print(f"每次调用的浮点运算 {flops / 1e9:.1f} GFLOP")

    def timeit(fn, iterations=20):
        for _ in range(3):
            fn()
        torch.cuda.synchronize()
        started, ended = torch.cuda.Event(True), torch.cuda.Event(True)
        started.record()
        for _ in range(iterations):
            fn()
        ended.record()
        torch.cuda.synchronize()
        return started.elapsed_time(ended) / iterations

    with torch.inference_mode():
        torch_ms = timeit(lambda: decoder(queries=queries, latents=latents))
        engine_ms = timeit(lambda: engine(queries=queries, latents=latents))
    for name, ms in (("PyTorch", torch_ms), ("engine", engine_ms)):
        print(f"{name:<8s} {ms:7.3f} ms/次  {flops / ms / 1e9:6.2f} TFLOP/s  "
              f"（整轮 67 次 {ms * 67:.0f} ms）")

    # 同一时刻的稠密 GEMM 上限：engine 到了它的多少，决定「再叠一层融合」还有没有空间。
    a = torch.randn(4096, 4096, dtype=torch.float16, device="cuda")
    b = torch.randn(4096, 4096, dtype=torch.float16, device="cuda")
    with torch.inference_mode():
        matmul_ms = timeit(lambda: a @ b, iterations=10)
    peak = 2 * 4096 ** 3 / (matmul_ms * 1e-3) / 1e12
    print(f"同机稠密 GEMM 上限 {matmul_ms:.3f} ms → {peak:.2f} TFLOP/s；"
          f"engine 达到 {flops / engine_ms / 1e9 / peak:.0%}，PyTorch 达到 {flops / torch_ms / 1e9 / peak:.0%}")

    # 阈值取 FP16 机器精度量级：engine 与 PyTorch 的累加顺序不同，
    # 逐位相等不可能，1e-2 的相对误差已经能排除“接错线”。
    ratio = diff.mean().item() / max(scale, 1e-9)
    verdict = "PASS" if ratio < 1e-2 and cosine > 0.999 else "FAIL"
    print(f"{verdict}（判据：相对误差 < 1% 且余弦 > 0.999）")
    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
