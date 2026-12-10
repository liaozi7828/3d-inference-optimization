"""Does the field-decoder engine return a different answer on its first use?

Runs the same seed four times with the engine installed and, for the first chunk of
each generation, records a digest of the inputs (queries, latents) and of the value
the engine returned. If the inputs are identical across generations but the first
generation's values differ, the engine has state that leaks between calls.
"""

import hashlib
import pathlib

import torch

from inference.pipeline import Generator, Settings, load_image

ROOT = pathlib.Path(__file__).resolve().parents[1]


def digest(tensor):
    values = tensor.detach().float().flatten()
    return f"{hashlib.sha256(values.cpu().numpy().tobytes()).hexdigest()[:12]} sum={float(values.sum()):+.4f}"


def main():
    variant = __import__("os").environ.get("VARIANT", "trtvol")
    image = load_image(ROOT / "assets/reference.png")
    settings = Settings()
    generator = Generator("fp16", variant)
    decoder = getattr(generator.pipe.vae, "geo_decoder", None)
    state = {"gen": -1, "chunk": 0, "seen": []}
    if decoder is not None:
        original = decoder.forward

        def spy(queries=None, latents=None, **kwargs):
            first = state["chunk"] == 0
            out = original(queries=queries, latents=latents, **kwargs)
            if first:
                state["seen"].append(
                    {
                        "queries": digest(queries),
                        "latents": digest(latents) if latents is not None else "none",
                        "out": digest(out),
                    }
                )
            state["chunk"] += 1
            return out

        decoder.forward = spy

    prepare = generator.pipe.prepare_latents
    noise = {}

    def spy_prepare(*args, **kwargs):
        out = prepare(*args, **kwargs)
        noise["digest"] = digest(out)
        return out

    generator.pipe.prepare_latents = spy_prepare

    vae_digests = {}

    def vae_hook(module, inputs):
        vae_digests["in"] = digest(inputs[0])

    def vae_hook_out(module, inputs, output):
        vae_digests["out"] = digest(output)

    generator.pipe.vae.register_forward_pre_hook(vae_hook)
    generator.pipe.vae.register_forward_hook(vae_hook_out)
    print(f"low_memory={generator.pipe.low_memory} dtype={generator.pipe.dtype}")

    for index in range(4):
        state["chunk"] = 0
        meshes, _ = generator.generate([image], [42], settings)
        mesh = meshes[0]
        extent = [round(float(v), 3) for v in mesh.bounds[1] - mesh.bounds[0]]
        print(f"gen{index}: faces={len(mesh.faces)} watertight={mesh.is_watertight} extent={extent}")
        print(f"   noise   {noise['digest']}")
        print(f"   vae in  {vae_digests.get('in')}")
        print(f"   vae out {vae_digests.get('out')}")
        if state["seen"]:
            first = state["seen"][-1]
            print(f"   queries {first['queries']}")
            print(f"   chunk0  {first['out']}")


if __name__ == "__main__":
    main()
