"""Probe the image conditioner: signature, input/output shapes, timing.

Run inside the project container:
    bash run.sh trt profiling.encoder_probe
"""

import time

import torch

from models.baseline import DEFAULTS, load_model
from PIL import Image

ROOT = __import__("pathlib").Path(__file__).resolve().parents[1]


def describe(value, prefix=""):
    if isinstance(value, torch.Tensor):
        print(f"{prefix}{tuple(value.shape)} {value.dtype} {value.device}")
        return
    if isinstance(value, dict):
        for key, item in value.items():
            describe(item, f"{prefix}{key}.")
        return
    print(f"{prefix}{type(value).__name__}: {value!r}"[:200])


def main():
    dtype = DEFAULTS.get("dtype", "fp16")
    pipe = load_model("fp16")
    image = Image.open(ROOT / "assets/reference.png").convert("RGBA")
    cond_inputs = pipe.prepare_image([image])
    image = cond_inputs.pop("image")
    print("prepare_image ->", {k: (tuple(v.shape) if isinstance(v, torch.Tensor) else type(v).__name__)
                               for k, v in cond_inputs.items()}, tuple(image.shape), image.dtype)

    print("\nconditioner type:", type(pipe.conditioner).__name__)
    cond = pipe.conditioner(image=image, **cond_inputs)
    print("cond:")
    describe(cond)

    uncond = pipe.conditioner.unconditional_embedding(1)
    print("uncond:")
    describe(uncond)

    with torch.inference_mode():
        for _ in range(2):
            torch.cuda.synchronize()
            start = time.perf_counter()
            pipe.conditioner(image=image, **cond_inputs)
            torch.cuda.synchronize()
            print(f"conditioner {(time.perf_counter() - start) * 1000:.2f} ms")

    # Which submodules run, and how many ATen calls
    from torch.utils.flop_counter import FlopCounterMode

    with FlopCounterMode(display=False) as counter:
        pipe.conditioner(image=image, **cond_inputs)
    print("\nFLOPs:")
    for key, value in counter.get_flop_counts()["Global"].items():
        print(f"  {key:<24s} {value / 1e9:9.2f} GFLOP")
    print(f"  total {counter.get_total_flops() / 1e9:.2f} GFLOP")


if __name__ == "__main__":
    main()
