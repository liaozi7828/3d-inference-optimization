"""Split the field stage into `volume_decoder` and `surface_extractor` on one input.

`profiling/band_check.py` timed both decoders end to end and saw no gain, while
`profiling/band_ab.py` saw 2.14x on the same stage -- one of the two is measuring the
marching-cubes part as if it were the decoder. This script answers it directly: with a
single captured `features` tensor, time the decoder alone and the extractor alone, for
both decoders.

    bash run.sh trt profiling.band_split

Writes reports/evidence/kernel-vs-launch/band_split.json.
"""

import json
import sys
import time
from pathlib import Path

import torch

from inference.pipeline import Generator, Settings, load_image
from models.baseline import ROOT
from models.banded_decoder import BandedVolumeDecoder

OUT = ROOT / "reports/evidence/kernel-vs-launch/band_split.json"
KWARGS = dict(bounds=1.01, mc_level=0.0, num_chunks=4096, octree_resolution=64,
              mc_algo=None, enable_pbar=False)


def timed(fn, repeats=3):
    best = float("inf")
    result = None
    for _ in range(repeats):
        torch.cuda.synchronize()
        started = time.perf_counter()
        result = fn()
        torch.cuda.synchronize()
        best = min(best, (time.perf_counter() - started) * 1000)
    return result, round(best, 2)


def main():
    settings = Settings(steps=6, resolution=64, chunks=4096)
    generator = Generator("fp16", "trtfull")
    pipe = generator.pipe
    vae = pipe.vae
    dense = vae.volume_decoder
    geo = vae.geo_decoder

    captured = {}

    def capture(latents, geo_decoder, **kwargs):
        captured["features"] = latents
        return dense(latents, geo_decoder, **kwargs)

    vae.volume_decoder = capture
    generator.generate([load_image(ROOT / "assets/reference.png")], [42], settings)
    vae.volume_decoder = dense
    features = captured["features"]

    banded = BandedVolumeDecoder(dense, band_cells=1)
    report = {"features": list(features.shape), "kwargs": KWARGS}

    with torch.inference_mode():
        grid_dense, report["dense_decode_ms"] = timed(
            lambda: dense(features, geo, **KWARGS))
        grid_banded, report["banded_decode_ms"] = timed(
            lambda: banded(features, geo, **KWARGS))
        _, report["extract_ms"] = timed(lambda: vae.surface_extractor(grid_dense, **KWARGS))
        _, report["extract_banded_grid_ms"] = timed(lambda: vae.surface_extractor(grid_banded, **KWARGS))

    difference = (grid_dense.float() - grid_banded.float()).abs()
    sign_dense = grid_dense >= 0
    sign_banded = grid_banded >= 0
    report.update({
        "grid_max_abs_diff": float(difference.max()),
        "grid_mean_abs_diff": float(difference.mean()),
        "sign_disagreement_points": int((sign_dense != sign_banded).sum()),
        "grid_points": int(grid_dense.numel()),
        "decode_speedup": round(report["dense_decode_ms"] / report["banded_decode_ms"], 3),
        "stats": dict(banded.last_stats),
        "gpu": torch.cuda.get_device_name(),
    })
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(json.dumps({key: report[key] for key in
                      ("dense_decode_ms", "banded_decode_ms", "decode_speedup",
                       "extract_ms", "sign_disagreement_points", "grid_points",
                       "grid_max_abs_diff", "grid_mean_abs_diff")}, indent=2))
    print("stats", report["stats"]["chunks"], "selected", report["stats"]["selected_points"],
          f"{100 * report['stats']['selected_share']:.1f}%", file=sys.stderr)


if __name__ == "__main__":
    main()
