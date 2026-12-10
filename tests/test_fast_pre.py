"""``recenter_fast`` must be a drop-in replacement, pixel for pixel.

The optimisation only changes *how* the canvas is composited (inside the pasted
box instead of over the whole canvas) and *how* the bounding box is found
(reductions instead of ``np.nonzero``), so the outputs must be identical, not
merely close. These tests are the contract.
"""

from __future__ import annotations

import time

import numpy as np
import pytest

from inference.upstream_env import ensure

ensure()

from hy3dgen.shapegen.preprocessors import ImageProcessorV2  # noqa: E402

from inference.fast_pre import recenter_fast  # noqa: E402


def _rgba(height: int, width: int, box: tuple[int, int, int, int] | None, seed: int = 0):
    rng = np.random.default_rng(seed)
    image = np.zeros((height, width, 4), dtype=np.uint8)
    if box is not None:
        x0, x1, y0, y1 = box
        image[x0:x1, y0:y1, :3] = rng.integers(0, 256, (x1 - x0, y1 - y0, 3), dtype=np.uint8)
        image[x0:x1, y0:y1, 3] = 255
    return image


@pytest.mark.parametrize(
    "height,width,box",
    [
        (64, 64, (10, 50, 12, 40)),
        (37, 91, (5, 30, 8, 60)),
        (512, 512, (100, 400, 120, 380)),
        (256, 256, (0, 256, 0, 256)),      # 全不透明
        (128, 96, None),                    # 全透明 -> 必须报错
    ],
)
@pytest.mark.parametrize("border", [0.15, 0.2])
def test_matches_upstream_rgba(height: int, width: int, box, border: float) -> None:
    image = _rgba(height, width, box)
    if box is None:
        with pytest.raises(ValueError):
            ImageProcessorV2.recenter(image.copy(), border_ratio=border)
        with pytest.raises(ValueError):
            recenter_fast(image.copy(), border_ratio=border)
        return
    want_rgb, want_mask = ImageProcessorV2.recenter(image.copy(), border_ratio=border)
    got_rgb, got_mask = recenter_fast(image.copy(), border_ratio=border)
    assert got_rgb.shape == want_rgb.shape and got_rgb.dtype == want_rgb.dtype
    assert np.array_equal(got_rgb, want_rgb)
    assert np.array_equal(got_mask, want_mask)


def test_matches_upstream_rgb() -> None:
    """Three-channel input takes the "everything opaque" branch."""
    rng = np.random.default_rng(1)
    image = rng.integers(0, 256, (80, 120, 3), dtype=np.uint8)
    want_rgb, want_mask = ImageProcessorV2.recenter(image.copy(), border_ratio=0.15)
    got_rgb, got_mask = recenter_fast(image.copy(), border_ratio=0.15)
    assert np.array_equal(got_rgb, want_rgb)
    assert np.array_equal(got_mask, want_mask)


def test_matches_upstream_reference_asset() -> None:
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "assets/reference.png"
    if not path.is_file():
        pytest.skip("assets/reference.png 不存在")
    from PIL import Image

    with Image.open(path) as handle:
        image = np.asarray(handle.convert("RGBA"))
    want_rgb, want_mask = ImageProcessorV2.recenter(image.copy(), border_ratio=0.15)
    got_rgb, got_mask = recenter_fast(image.copy(), border_ratio=0.15)
    assert np.array_equal(got_rgb, want_rgb)
    assert np.array_equal(got_mask, want_mask)


def test_fast_path_is_actually_faster() -> None:
    """Guards the reason the code exists; a slow machine could make this flaky."""
    image = _rgba(1024, 1024, (200, 800, 220, 780))
    ImageProcessorV2.recenter(image.copy(), border_ratio=0.15)  # 预热
    recenter_fast(image.copy(), border_ratio=0.15)

    def timed(fn) -> float:
        started = time.perf_counter()
        for _ in range(5):
            fn(image.copy(), border_ratio=0.15)
        return (time.perf_counter() - started) / 5

    slow, fast = timed(ImageProcessorV2.recenter), timed(recenter_fast)
    print(f"\nrecenter: upstream {slow * 1000:.2f} ms -> fast {fast * 1000:.2f} ms ({slow / fast:.1f}x)")
    assert fast < slow, f"fast {fast * 1000:.2f} ms 并不比 upstream {slow * 1000:.2f} ms 快"
