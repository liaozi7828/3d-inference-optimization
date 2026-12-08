import torch
import triton
import triton.language as tl


@triton.jit
def _gather_mean(X, I, Y, C: tl.constexpr, NEIGHBORS: tl.constexpr, R: tl.constexpr, BC: tl.constexpr, BK: tl.constexpr):
    row = tl.program_id(0)
    c = tl.program_id(1) * BC + tl.arange(0, BC)
    k = tl.arange(0, BK)
    idx = tl.load(I + row * NEIGHBORS + k, k < NEIGHBORS, other=-1)
    entry = (idx >= 0) & (idx < R)
    x = tl.load(X + idx[:, None] * C + c[None, :], entry[:, None] & (c[None, :] < C), other=0)
    total = tl.sum(x.to(tl.float32), 0)
    count = tl.maximum(1, tl.sum(entry.to(tl.int32), 0))
    tl.store(Y + row * C + c, total / count, c < C)


def gather_mean(features, neighbors):
    outputs, count = neighbors.shape
    rows, channels = features.shape
    if count < 1 or count > 64 or neighbors.dtype not in (torch.int32, torch.int64):
        raise ValueError("Expected 1–64 integer indices per output row")
    out = torch.empty((outputs, channels), device=features.device, dtype=features.dtype)
    _gather_mean[(outputs, triton.cdiv(channels, 64))](features.contiguous(), neighbors.contiguous(),
                                                     out, channels, count, rows, 64, triton.next_power_of_2(count))
    return out


def torch_gather_mean(features, neighbors):
    valid = (neighbors >= 0) & (neighbors < len(features))
    gathered = features[neighbors.clamp(0, len(features) - 1)].float()
    return ((gathered * valid[..., None]).sum(1) / valid.sum(1).clamp_min(1)[:, None]).to(features.dtype)
