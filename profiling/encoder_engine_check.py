"""Correctness and speed check for the image-encoder engine.

Compares the engine against the PyTorch conditioner on the same image, then times
both on the same stream. Both stay resident (``keep_torch_on_gpu=True``) so the
comparison is like for like; the production path parks the torch copy on the host.

Run inside the project container:
    bash run.sh trt profiling.encoder_engine_check
"""

import time

import torch
from PIL import Image

from models.baseline import load_model

ROOT = __import__("pathlib").Path(__file__).resolve().parents[1]


def timed(fn, *, iterations=20, warmup=3):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    samples = []
    for _ in range(iterations):
        start_event, end_event = torch.cuda.Event(True), torch.cuda.Event(True)
        start_event.record()
        fn()
        end_event.record()
        torch.cuda.synchronize()
        samples.append(start_event.elapsed_time(end_event))
    samples.sort()
    return samples[len(samples) // 2]


def main():
    pipe = load_model("fp16")
    image = Image.open(ROOT / "assets/reference.png").convert("RGBA")
    cond_inputs = pipe.prepare_image([image])
    image = cond_inputs.pop("image")

    conditioner = pipe.conditioner
    with torch.inference_mode():
        reference = conditioner(image=image, **cond_inputs)["main"]
        print(f"参考输出 {tuple(reference.shape)} {reference.dtype} |x|均值 "
              f"{reference.abs().mean().item():.4f}")

        from models.encoder_engine import install

        engine = install(pipe, keep_torch_on_gpu=True)
        got = engine(image=image, **cond_inputs)["main"]

        diff = (got.float() - reference.float()).abs()
        rel = diff.mean().item() / reference.float().abs().mean().item()
        cosine = torch.nn.functional.cosine_similarity(
            got.float().flatten(), reference.float().flatten(), dim=0).item()
        print(f"最大绝对差 {diff.max().item():.3e}  平均绝对差 {diff.mean().item():.3e}  "
              f"相对误差 {rel * 100:.4f}%  余弦 {cosine:.8f}")

        torch_ms = timed(lambda: conditioner(image=image, **cond_inputs))
        engine_ms = timed(lambda: engine(image=image, **cond_inputs))
        print(f"PyTorch {torch_ms:.3f} ms  engine {engine_ms:.3f} ms  "
              f"加速 {torch_ms / engine_ms:.2f} 倍")

        from torch.utils.flop_counter import FlopCounterMode

        with FlopCounterMode(display=False) as counter:
            conditioner(image=image, **cond_inputs)
        flops = counter.get_total_flops()
        counts = {str(key): value for key, value in counter.get_flop_counts()["Global"].items()}
        print(f"每次调用 {flops / 1e9:.1f} GFLOP  "
              f"engine {flops / (engine_ms * 1e-3) / 1e12:.2f} TFLOP/s  "
              f"PyTorch {flops / (torch_ms * 1e-3) / 1e12:.2f} TFLOP/s")
        for key, value in sorted(counts.items(), key=lambda item: -item[1])[:5]:
            print(f"  {key:<28s} {value / 1e9:8.2f} GFLOP")
        print(f"输出形状 {tuple(got.shape)}  引擎 {engine.engine_path.stat().st_size / 2**20:.0f} MiB")


if __name__ == "__main__":
    main()
