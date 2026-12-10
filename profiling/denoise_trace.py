"""Where does the second generation diverge from the first?

Same seed twice, digesting every denoiser call: sample in, timestep, condition, output.
The first line that differs names the culprit.
"""

import hashlib
import pathlib

import torch

from inference.pipeline import Generator, Settings, load_image

ROOT = pathlib.Path(__file__).resolve().parents[1]


def digest(tensor):
    values = tensor.detach().float().flatten()
    return hashlib.sha256(values.cpu().numpy().tobytes()).hexdigest()[:12]


def main():
    image = load_image(ROOT / "assets/reference.png")
    generator = Generator("fp16", "trtvol")
    denoiser = generator.denoiser
    cls = type(denoiser)
    original = cls.__call__

    runs = []

    def spy(self, sample, timestep, condition, **kwargs):
        out = original(self, sample, timestep, condition, **kwargs)
        if len(runs) and len(runs[-1]) < 8:
            runs[-1].append((digest(sample), digest(timestep),
                             digest(condition["main"]), digest(out)))
        return out

    cls.__call__ = spy
    for _ in range(4):
        runs.append([])
        generator.generate([image], [42], Settings())
    cls.__call__ = original

    base = runs[0]
    print(f"steps recorded: {[len(r) for r in runs]}")
    for index in range(1, len(runs)):
        flags = "".join("".join("-" if x == y else "X" for x, y in zip(a, b))
                        for a, b in zip(base, runs[index]))
        print(f"run{index} vs run0: {flags}")
    for index, step in enumerate(base):
        print(f"step{index}: sample {step[0]} t {step[1]} cond {step[2]} out {step[3]}")


if __name__ == "__main__":
    main()
