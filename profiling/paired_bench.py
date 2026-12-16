"""Same-process paired benchmark: every number here is a ratio inside one run.

Cross-run ratios are not usable in this project. Two runs of the identical
command have differed by 30% or more (baseline 1238.8 ms in one session,
1667 ms in another, same image and settings), so a "1.38x" assembled from two
processes is mostly a statement about cache state and clock. This script loads
the pipeline once, builds every arm against that same pipeline, and then
alternates the arms round by round so each ratio is measured on the same GPU
state, the same allocator, and the same clocks.

Protocol, matching what the rest of the repo uses:

* one warm-up call per arm before any timing, so engine load, cuBLAS
  heuristics and Triton autotune never land in a measured cell;
* rounds alternate the order (A,B then B,A), so a monotone drift cancels to
  first order instead of favouring whoever runs second;
* report the median of the per-round ratios, not the ratio of medians;
* report min and max of the per-round ratios so the reader can see whether
  the gap is bigger than the spread.

Usage:
    bash run.sh trt profiling.paired_bench --variants baseline,trt --rounds 4
    bash run.sh trt profiling.paired_bench --variants baseline,trtband --rounds 4 --inspect
"""

import argparse
import gc
from pathlib import Path
import json
import statistics
import time

import torch

from inference.pipeline import Generator, Settings, load_image, save_mesh
from models.baseline import DEFAULTS, DTYPES, ROOT

VARIANTS = ("baseline", "graph", "compile", "trt", "trtvol", "trtfull", "trtband")
# Arms whose denoiser is a TensorRT engine: the torch DiT can be parked on the
# CPU while they run. ``compile`` is deliberately absent: it wraps that module.
ENGINE_ARMS = {"trt", "trtvol", "trtfull", "trtband"}
DEFAULT_OUTPUT = ROOT / "reports/evidence/paired"


def arguments():
    parser = argparse.ArgumentParser(description="Paired, same-process benchmark")
    parser.add_argument("--image", type=Path, default=ROOT / "assets/reference.png")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--dtype", choices=DTYPES, default="fp16")
    parser.add_argument("--variants", default="baseline,trt")
    parser.add_argument("--steps", type=int, default=DEFAULTS["steps"])
    parser.add_argument("--resolution", type=int, default=DEFAULTS["resolution"])
    parser.add_argument("--chunks", type=int, default=DEFAULTS["chunks"])
    parser.add_argument("--seed", type=int, default=DEFAULTS["seed"])
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--discard", type=int, default=1,
                        help="untimed rounds before timing, one per arm each")
    parser.add_argument("--inspect", action="store_true",
                        help="also run one inspect pass per arm (stage split, same process)")
    return parser.parse_args()


class Harness:
    """One pipeline, many arms, restored between arms.

    Every variant in ``models/optimized.py`` either returns a new denoiser or
    swaps an attribute on ``pipe`` (``conditioner``, ``vae.geo_decoder``,
    ``vae.volume_decoder``). Capturing those four slots before a build and
    writing them back afterwards makes the arms interchangeable in one process
    without reloading weights.
    """

    def __init__(self, dtype):
        self.generator = Generator(dtype, "baseline")
        self.pipe = self.generator.pipe
        self.base = self._slots()
        self.engine = None
        self.build_ms = 0.0

    def _slots(self):
        return {
            "conditioner": self.pipe.conditioner,
            "geo_decoder": self.pipe.vae.geo_decoder,
            "volume_decoder": self.pipe.vae.volume_decoder,
            "denoiser": self.pipe.model,
        }

    def _write(self, slots, *, park_model=False, move=True):
        self.pipe.conditioner = slots["conditioner"]
        self.pipe.vae.geo_decoder = slots["geo_decoder"]
        self.pipe.vae.volume_decoder = slots["volume_decoder"]
        self.generator.denoiser = slots["denoiser"]
        # The encoder engine parks the torch conditioner on the CPU
        # (``_park_conditioner``) to free its 2.2 GB. Parking mutates the shared
        # object, so restoring the attribute is not enough: the baseline arm then
        # feeds a CPU ``cond`` into a CUDA DiT and dies with
        # ``mat1 is on cpu, different from other tensors on cuda:0``. Put the
        # torch modules back where the pipeline expects them.
        #
        # ``park_model`` frees the 1.1 GB torch DiT while an engine arm runs: the
        # engine does not need it, only the baseline arm does. Without this a
        # paired baseline-vs-trtband run sits at 7.8 GB of 8 GB and crawls.
        if self.pipe.low_memory or not move:
            return
        for module in (self.pipe.conditioner, self.pipe.vae):
            if isinstance(module, torch.nn.Module):
                module.to("cuda")
        if park_model:
            self.pipe.model.to("cpu")
        else:
            self.pipe.model.to("cuda")

    def use(self, name):
        """Switch to an arm. Engine arms are built here and dropped in release().

        Caching the engine arms kept every TRT context alive at once: a
        baseline-vs-trtband pair sat at 7720 MiB of 8151 MiB and a single
        generation took minutes. Re-loading from the on-disk cache costs 8-20 s
        per arm per round, outside the timed region, which is the cheaper price.
        """
        if name == "baseline":
            self._write(self.base)
            return
        # Put the pipeline back on the torch modules before building: the
        # installers replace ``pipe.conditioner`` / ``pipe.vae.*_decoder`` with
        # wrappers, and installing over a wrapper nests it. That failure showed
        # up as ``AttributeError: 'ImageEncoderEngine' object has no attribute
        # 'main_image_encoder'`` inside ``encoder_engine._pixels``.
        self._write(self.base)
        from models.optimized import optimize

        started = time.perf_counter()
        denoiser = optimize(self.pipe, name)
        self.build_ms = round((time.perf_counter() - started) * 1000, 1)
        self.engine = {
            "conditioner": self.pipe.conditioner,
            "geo_decoder": self.pipe.vae.geo_decoder,
            "volume_decoder": self.pipe.vae.volume_decoder,
            "denoiser": denoiser,
        }
        # Only the engine arms can give the torch DiT up; ``compile`` wraps that
        # very module, so parking it would silently compile for the CPU.
        self._write(self.engine, park_model=name in ENGINE_ARMS)

    def release(self):
        self._write(self.base, move=False)
        # Free execution contexts before moving the eager weights back.
        self.engine = None
        gc.collect()
        torch.cuda.empty_cache()
        self._write(self.base)


def ratio_table(rows, names):
    """Per-round ratios against rows[0], median/min/max of those ratios."""
    table = {}
    for index, name in enumerate(names[1:], start=1):
        pairs = [(row[0], row[index]) for row in rows]
        ratios = [a / b for a, b in pairs]
        table[name] = {
            "median": round(statistics.median(ratios), 3),
            "min": round(min(ratios), 3),
            "max": round(max(ratios), 3),
            "per_round": [round(value, 3) for value in ratios],
        }
    return table


def main():
    args = arguments()
    names = [item.strip() for item in args.variants.split(",") if item.strip()]
    unknown = [name for name in names if name not in VARIANTS]
    if unknown:
        raise SystemExit(f"unknown variant(s) {unknown}; pick from {VARIANTS}")
    if names[0] != "baseline":
        raise SystemExit("put baseline first: every ratio is against it")

    image = load_image(args.image)
    settings = Settings(steps=args.steps, resolution=args.resolution, chunks=args.chunks)
    harness = Harness(args.dtype)

    # Warm-up: one generation per arm, alternating so the first warm-up at a
    # larger batch does not systematically favour one arm. A discarded round
    # follows: the first *timed* round still ran 4-7% high without it (baseline
    # 1904 ms in round 0 against 1777 ms in rounds 2-3), because allocator
    # growth and clock ramp finish only on the second full pass.
    for order in (names, list(reversed(names))):
        for name in order:
            harness.use(name)
            harness.generator.generate([image], [args.seed], settings)
    for _ in range(args.discard):
        for name in names:
            harness.use(name)
            harness.generator.generate([image], [args.seed], settings)
            harness.release()
    harness.release()

    rows = []
    faces = {}
    for round_index in range(args.rounds):
        order = names if round_index % 2 == 0 else list(reversed(names))
        cell = {}
        for name in order:
            harness.use(name)
            # Untimed priming call: an engine arm is built lazily, so its first
            # generation pays ~20 s of engine load and first-run setup
            # (19.5 s measured). Leaving that inside the timed cell made a
            # baseline-vs-trtband round look like minutes per generation.
            harness.generator.generate([image], [args.seed], settings)
            start = time.perf_counter()
            meshes, report = harness.generator.generate([image], [args.seed], settings)
            wall = round((time.perf_counter() - start) * 1000, 2)
            cell[name] = {"wall_ms": wall, "inner_ms": report["wall_ms"],
                          "faces": [len(mesh.faces) for mesh in meshes]}
            faces.setdefault(name, []).append(cell[name]["faces"])
            harness.release()
        rows.append([cell[name]["wall_ms"] for name in names])
        print(f"round {round_index}: " + " | ".join(f"{name} {cell[name]['wall_ms']:.1f}" for name in names), flush=True)

    payload = {
        "image": str(args.image), "seed": args.seed, "repeat": settings.steps,
        "settings": {"steps": settings.steps, "resolution": settings.resolution, "chunks": settings.chunks},
        "variants": names, "rounds": rows,
        # Face counts prove the arms produced comparable geometry: a "faster"
        # arm that silently decoded a smaller volume is not faster, it is wrong.
        "faces": faces,
        "ratio_vs_baseline": ratio_table(rows, names),
    }

    if args.inspect:
        stages = {}
        for name in names:
            harness.use(name)
            _, report = harness.generator.generate([image], [args.seed], settings, inspect=True)
            stages[name] = report["stages"]
            harness.release()
        payload["stages"] = stages

    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "paired.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("\nmedian wall per arm (ms):")
    for index, name in enumerate(names):
        column = [row[index] for row in rows]
        print(f"  {name:9s} {statistics.median(column):9.1f}  (min {min(column):.1f}, max {max(column):.1f})")
    for name, table in payload["ratio_vs_baseline"].items():
        print(f"ratio {names[0]}/{name}: median {table['median']:.3f}x "
              f"(per round {table['per_round']})")
    if args.inspect:
        print("\nstage split (one inspect pass per arm, same process):")
        for name, values in payload["stages"].items():
            total = sum(values.values())
            parts = "  ".join(f"{key} {value:.1f}" for key, value in values.items())
            print(f"  {name:9s} total {total:8.1f} | {parts}")


if __name__ == "__main__":
    main()
