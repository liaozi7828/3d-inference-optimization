"""Per-tensor E4M3 storage and optional native cuBLAS FP8 GEMM."""

import torch


FP8 = torch.float8_e4m3fn
MAX = torch.finfo(FP8).max


def quantize(tensor):
    source = tensor.float()
    scale = (source.abs().amax() / MAX).clamp_min(1e-12).reshape(1)
    return (source / scale).clamp(-MAX, MAX).to(FP8), scale


class Float8Projection(torch.nn.Module):
    def __init__(self, original, native=True):
        super().__init__()
        # Initial conversion on the host bounds the construction-time VRAM spike.
        stored, scale = quantize(original.weight.detach().cpu())
        if native:
            self.register_buffer("weight", stored.to(original.weight.device))
            self.register_buffer("scale", scale.to(original.weight.device))
        else:
            # Quality-only fallback. Return FP8-rounded weights to the original
            # dtype once on the host, then use standard Linear execution.
            decoded = (stored.float() * scale).to(original.weight.dtype)
            self.register_buffer("weight", decoded.to(original.weight.device))
        self.bias = original.bias
        self.native = native

    def forward(self, value):
        if not self.native:
            return torch.nn.functional.linear(value, self.weight, self.bias)
        shape = value.shape[:-1]
        matrix, scale = quantize(value.reshape(-1, value.shape[-1]).contiguous())
        result = torch._scaled_mm(matrix, self.weight.t(), scale_a=scale, scale_b=self.scale,
                                  bias=self.bias, out_dtype=value.dtype, use_fast_accum=False)
        return result.reshape(*shape, self.weight.shape[0])


@torch.inference_mode()
def smoke():
    generator = torch.Generator(device="cuda").manual_seed(42)
    a = torch.randn((256, 1024), device="cuda", dtype=torch.float16, generator=generator) * .2
    projection = torch.nn.Linear(1024, 1024, device="cuda", dtype=torch.float16)
    output = Float8Projection(projection)(a)
    reference = projection(a)
    if not torch.isfinite(output).all():
        raise ValueError("Non-finite FP8 GEMM output")
    error = (output.float() - reference.float()).norm() / reference.float().norm()
    if error.item() > .08:
        raise ValueError(f"FP8 GEMM relative error {error.item():.4f}")
    print(f"Native FP8 _scaled_mm {list(output.shape)} relative L2 {error.item():.5f}")


if __name__ == "__main__":
    smoke()
