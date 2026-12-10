"""Build (or reuse) the image-encoder TensorRT engine, one image at a time.

The engine is shape-specialised, so it is built from the real preprocessing output;
run this once per image size before timing anything, otherwise the build cost lands
inside `image_encoder` and makes the stage look 30 seconds long.
"""

import argparse
import sys

import torch
from PIL import Image

from inference.pipeline import Settings
from models.baseline import DEFAULTS, load_model

ROOT = __import__("pathlib").Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", default=str(ROOT / "assets/reference.png"))
    parser.add_argument("--rebuild", action="store_true")
    args = parser.parse_args()

    pipe = load_model("fp16")
    image = Image.open(args.image).convert("RGBA")
    cond_inputs = pipe.prepare_image([image])
    image = cond_inputs.pop("image")

    from models.encoder_engine import install

    engine = install(pipe, rebuild=args.rebuild)
    with torch.inference_mode():
        cond = engine(image=image, **cond_inputs)
    main = cond["main"]
    print(f"输出 {tuple(main.shape)} {main.dtype}  非零比例 {float((main != 0).float().mean()):.3f}",
          file=sys.stderr)
    if engine.build_ms is not None:
        print(f"构建 {engine.build_ms} ms", file=sys.stderr)
    else:
        print("复用缓存（未重建）", file=sys.stderr)


if __name__ == "__main__":
    main()
