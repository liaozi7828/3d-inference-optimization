"""Repeatability notes for the TensorRT engines, plus the flag handling in one place.

Measured here (RTX 5060 Laptop, TensorRT 11.4.0.106): the pure PyTorch path is bit
reproducible -- four generations with the same seed gave the same mesh every time.
The engine path is not: four generations gave 24986, 31256, 24986, 20578 faces, and a
per-step trace shows the first divergence in the *sample* fed to the next denoiser call,
i.e. a last-bit difference inside the engine that the six diffusion steps amplify.

TensorRT 11 no longer exposes ``BuilderFlag.DETERMINISTIC`` (it existed through 10.x;
``dir(trt.BuilderFlag)`` here lists DEBUG, DIRECT_IO, DISTRIBUTIVE_INDEPENDENCE, TF32,
...). ``DISTRIBUTIVE_INDEPENDENCE`` is the closest remaining promise -- it forces kernels
whose result does not depend on how work is split across devices -- so this module sets
it when present. It is not a guarantee, and the honest statement is that the engine path
is not bit reproducible; see ``reports/engine_paths.md`` for how the quality comparison
handles that (N runs per variant, distribution rather than a single mesh).
"""

import os
from pathlib import Path


def deterministic() -> bool:
    """Kept for call sites; there is no flag to disable any more, only to report."""
    return os.environ.get("TRT_DETERMINISTIC", "1") != "0"


def engine_dir(base: Path) -> Path:
    """Engine caches are shared: the reproducibility caveat is documented, not cached
    away, and rebuilding every variant for a flag that TRT 11 dropped would only make
    the numbers harder to compare."""
    return Path(base)


def configure(builder_config, trt) -> None:
    if os.environ.get("TRT_DETERMINISTIC", "1") == "0":
        return
    for name in ("DETERMINISTIC", "DISTRIBUTIVE_INDEPENDENCE"):
        flag = getattr(trt.BuilderFlag, name, None)
        if flag is not None:
            builder_config.set_flag(flag)
            return
