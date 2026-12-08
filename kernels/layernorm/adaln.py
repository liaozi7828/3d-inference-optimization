import torch
import triton
import triton.language as tl


@triton.jit
def _ada_layernorm(X, S, B, Y, ROWS: tl.constexpr, D: tl.constexpr, EPS: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    dtype = X.dtype.element_ty
    x = tl.load(X + row * D + col, col < D, other=0).to(tl.float32)
    scale = tl.load(S + row // ROWS * D + col, col < D, other=0).to(tl.float32)
    bias = tl.load(B + row // ROWS * D + col, col < D, other=0).to(tl.float32)
    mean = tl.sum(x, 0) / D
    delta = x - mean
    var = tl.sum(tl.where(col < D, delta * delta, 0), 0) / D
    # Keep the eager model's low-precision operation boundaries.
    norm = (delta * tl.rsqrt(var + EPS)).to(dtype).to(tl.float32)
    gain = (1.0 + scale).to(dtype).to(tl.float32)
    product = (gain * norm).to(dtype).to(tl.float32)
    tl.store(Y + row * D + col, product + bias, col < D)


def adaln(x, scale, shift, eps=1e-6):
    batch, rows, dim = x.shape
    if scale.shape != (batch, 1, dim) or shift.shape != scale.shape:
        raise ValueError("AdaLN requires per-batch modulation vectors")
    x, scale, shift = (t.contiguous() for t in (x, scale, shift))
    out = torch.empty_like(x)
    _ada_layernorm[(batch * rows,)](x, scale, shift, out, rows, dim, eps, triton.next_power_of_2(dim),
                                  num_warps=4, enable_fp_fusion=False)
    return out
