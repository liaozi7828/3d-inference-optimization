"""A cheaper ``ImageProcessorV2.recenter`` that produces the same pixels.

The upstream implementation (`.assets/upstream/hy3dgen/shapegen/preprocessors.py`)
does three expensive things on a canvas of ``max(H, W)`` square, no matter how
small the object is:

    coords = np.nonzero(mask)                     # one index pair per opaque pixel
    result = np.zeros((size, size, C))            # full canvas
    bg = np.ones((size, size, 3)) * 255           # another full canvas
    result = result[..., :3] * mask + bg * (1 - mask)   # float32 over size^2 * 3

For a 1024x1024 upload that is ~12 MiB of uint8 arrays and ~48 MiB of float32
arithmetic for every request, measured at 14 ms of the 26 ms preprocess stage
(profiling/cpu_profile.py).  Only the pasted box needs compositing: outside it
the canvas is transparent over white, which is just white.

The replacement below computes the bounding box with row/column reductions,
composites inside the pasted box only, and allocates one output canvas.  It is
bit-identical to the upstream function - ``tests/test_fast_pre.py`` asserts
``np.array_equal`` on several image shapes, including the reference asset.
"""

from __future__ import annotations

import numpy as np

try:  # cv2 is only needed for the resize, same as upstream
    import cv2
except Exception:  # pragma: no cover - cv2 is a hard dependency of upstream too
    cv2 = None


def recenter_fast(image: np.ndarray, border_ratio: float = 0.2):
    """Same contract and same output as ``ImageProcessorV2.recenter``."""
    if image.shape[-1] == 4:
        mask = image[..., 3]
    else:
        mask = np.ones_like(image[..., 0:1]) * 255
        image = np.concatenate([image, mask], axis=-1)
        mask = mask[..., 0]

    height, width, channels = image.shape
    size = max(height, width)

    # Bounding box of the opaque region: two reductions instead of one index
    # pair per opaque pixel (which allocates 2 * n_opaque * 8 bytes).
    rows = np.flatnonzero(mask.any(axis=1))
    cols = np.flatnonzero(mask.any(axis=0))
    if rows.size == 0 or cols.size == 0:
        raise ValueError("input image is empty")
    x_min, x_max = int(rows[0]), int(rows[-1])
    y_min, y_max = int(cols[0]), int(cols[-1])
    h = x_max - x_min
    w = y_max - y_min
    if h == 0 or w == 0:
        raise ValueError("input image is empty")

    desired_size = int(size * (1 - border_ratio))
    scale = desired_size / max(h, w)
    h2 = int(h * scale)
    w2 = int(w * scale)
    x2_min = (size - h2) // 2
    x2_max = x2_min + h2
    y2_min = (size - w2) // 2
    y2_max = y2_min + w2

    resized = cv2.resize(image[x_min:x_max, y_min:y_max], (w2, h2), interpolation=cv2.INTER_AREA)
    alpha = resized[..., 3:4].astype(np.float32) / 255
    # Composite against white, but only inside the pasted box.
    rgb = np.clip(resized[..., :3] * alpha + 255.0 * (1.0 - alpha), 0, 255).astype(np.uint8)

    result = np.full((size, size, 3), 255, dtype=np.uint8)
    result[x2_min:x2_max, y2_min:y2_max] = rgb
    mask_out = np.zeros((size, size), dtype=np.uint8)
    mask_out[x2_min:x2_max, y2_min:y2_max] = np.clip(alpha[..., 0] * 255, 0, 255).astype(np.uint8)
    # 上游的 mask 是 ``result[..., 3:]``，仍是三阶 (size, size, 1)；调用方按三阶
    # 使用，少一维会在算术里广播成 (size, size, size) 而不报错。
    return result, mask_out[:, :, None]


def install() -> bool:
    """Swap the upstream method for the fast one. Returns True if it took effect."""
    from inference.upstream_env import ensure

    ensure()
    from hy3dgen.shapegen.preprocessors import ImageProcessorV2, MVImageProcessorV2

    if getattr(ImageProcessorV2.recenter, "_fast_pre", False):
        return True
    recenter_fast._fast_pre = True  # type: ignore[attr-defined]
    for cls in (ImageProcessorV2, MVImageProcessorV2):
        if hasattr(cls, "recenter"):
            cls.recenter = staticmethod(recenter_fast)
    return True
