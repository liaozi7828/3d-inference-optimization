import torch
import triton
import triton.language as tl


@triton.jit
def _online_attention(Q, K, V, O, NQ: tl.constexpr, NK: tl.constexpr, D: tl.constexpr,
                      SCALE: tl.constexpr, M: tl.constexpr, N: tl.constexpr):
    head = tl.program_id(1)
    i = tl.program_id(0) * M + tl.arange(0, M)
    j = tl.arange(0, N)
    d = tl.arange(0, D)
    q = tl.load(Q + (head * NQ + i[:, None]) * D + d[None, :], i[:, None] < NQ, other=0)
    maximum = tl.full((M,), float("-inf"), tl.float32)
    total = tl.full((M,), 0, tl.float32)
    acc = tl.full((M, D), 0, tl.float32)
    for start in range(0, NK, N):
        col = start + j
        k = tl.load(K + (head * NK + col[None, :]) * D + d[:, None], col[None, :] < NK, other=0)
        v = tl.load(V + (head * NK + col[:, None]) * D + d[None, :], col[:, None] < NK, other=0)
        scores = tl.dot(q, k) * SCALE
        scores = tl.where(col[None, :] < NK, scores, float("-inf"))
        high = tl.maximum(maximum, tl.max(scores, 1))
        factor = tl.exp2(maximum - high)
        weights = tl.exp2(scores - high[:, None])
        total = total * factor + tl.sum(weights, 1)
        acc = tl.dot(weights.to(v.dtype), v, acc * factor[:, None])
        maximum = high
    tl.store(O + (head * NQ + i[:, None]) * D + d[None, :], acc / total[:, None], i[:, None] < NQ)


def online_attention(q, k, v):
    if (q.ndim != 4 or q.shape[:2] != k.shape[:2] or k.shape != v.shape or q.shape[-1] != 64
            or any(t.dtype != q.dtype or t.device != q.device for t in (k, v))
            or q.dtype not in (torch.float16, torch.bfloat16) or not q.is_cuda):
        raise ValueError("Expected CUDA [B,H,N,64] FP16/BF16 tensors with matching K/V")
    q, k, v = (item.contiguous() for item in (q, k, v))
    batch, heads, queries, dim = q.shape
    output = torch.empty_like(q)
    _online_attention[(triton.cdiv(queries, 32), batch * heads)](
        q, k, v, output, queries, k.shape[-2], dim, dim**-0.5 * 1.4426950408889634, 32, 64, num_warps=4)
    return output
