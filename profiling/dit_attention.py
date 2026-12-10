"""How much is left in the DiT's attention, and can a Triton kernel take it?

The DiT already runs inside a TensorRT engine, which is where the 1.88x came from:
the engine picks tensor-core kernels, fuses the elementwise chains and the
softmax epilogue. So "add kernel fusion to the DiT" cannot mean adding another
pass on top of the engine - the engine owns the graph. The only lever left inside
it is the attention, which the ONNX export had to write out as
matmul/softmax/matmul because ONNX has no SDPA op.

This script measures, at the exact shapes the DiT uses, what that costs:
FP16 manual attention vs PyTorch SDPA (which dispatches to flash attention).
Both are measured on the same tensors with the same scale, so the ratio is the
headroom a fused-attention kernel (or an attention plugin) would have inside the
engine, and the last line converts it to the DiT stage's share of end-to-end.
"""

import argparse
import time

import torch


def bench(fn, iterations=200, warmup=20):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    started = torch.cuda.Event(True)
    ended = torch.cuda.Event(True)
    started.record()
    for _ in range(iterations):
        fn()
    ended.record()
    torch.cuda.synchronize()
    return started.elapsed_time(ended) / iterations


def manual(q, k, v):
    weights = (q * (q.shape[-1] ** -0.5)) @ k.transpose(-1, -2)
    return weights.softmax(dim=-1) @ v


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--sequence", type=int, default=512)
    parser.add_argument("--heads", type=int, default=16)
    parser.add_argument("--dim-head", type=int, default=64)
    parser.add_argument("--calls-per-step", type=int, default=45,
                        help="SDPA calls per denoise step measured by the profiler (268 / 6)")
    parser.add_argument("--steps", type=int, default=6)
    parser.add_argument("--dit-ms", type=float, default=590.0,
                        help="DiT stage in the engine, from the trtvol run")
    args = parser.parse_args()

    shape = (args.batch * args.heads, args.sequence, args.dim_head)
    q, k, v = (torch.randn(shape, dtype=torch.float16, device="cuda") for _ in range(3))
    print(f"shape {shape} fp16  （{args.batch} batch x {args.heads} heads, "
          f"seq {args.sequence}, head_dim {args.dim_head}）")

    with torch.inference_mode():
        t_manual = bench(lambda: manual(q, k, v))
        backends = {}
        # 必须逐后端显式测：默认派发在某次测量里退化到 math 后端，会得到
        # 「SDPA 比手写慢 4.8 倍」这种反直觉结论（p5 里踩过一次同样的坑）。
        for name, backend in (("flash", torch.nn.attention.SDPBackend.FLASH_ATTENTION),
                              ("efficient", torch.nn.attention.SDPBackend.EFFICIENT_ATTENTION),
                              ("math", torch.nn.attention.SDPBackend.MATH)):
            try:
                with torch.nn.attention.sdpa_kernel([backend]):
                    backends[name] = bench(
                        lambda: torch.nn.functional.scaled_dot_product_attention(q, k, v))
            except Exception as error:      # 后端在 sm_120 上不可用
                backends[name] = None
                print(f"  {name} 不可用：{type(error).__name__}: {error}")

    per_step = args.calls_per_step
    manual_step = t_manual * per_step
    print(f"manual matmul/softmax {t_manual * 1000:8.2f} us/次   "
          f"{manual_step:7.2f} ms/步   {manual_step * args.steps:7.2f} ms/6 步")
    for name, value in backends.items():
        if value is None:
            continue
        print(f"SDPA {name:<9s}        {value * 1000:8.2f} us/次   "
              f"{value * per_step:7.2f} ms/步   {value * per_step * args.steps:7.2f} ms/6 步")
    usable = {name: value for name, value in backends.items() if value is not None}
    if not usable:
        print("所有 SDPA 后端都不可用，只看手动实现的绝对值")
        return
    best_name, best = min(usable.items(), key=lambda item: item[1])
    print(f"最快的 SDPA 后端是 {best_name}：{best * 1000:.2f} us/次，"
          f"相对手动实现 {t_manual / best:.2f}x")
    saved = (manual_step - best * per_step) * args.steps
    print(f"六步注意力：手动 {manual_step * args.steps:.0f} ms vs {best_name} "
          f"{best * per_step * args.steps:.0f} ms，差值 {saved:.0f} ms"
          f"（{saved / args.dit_ms:.0%} 的 DiT，{saved / 957:.1%} 的端到端）")
    print("注意：这是纯 CUDA 侧的注意力开销，不含引擎里被融合掉的 elementwise；"
          "要把它换成融合版本，得写 attention plugin，Triton kernel 进不了引擎。")


if __name__ == "__main__":
    main()
