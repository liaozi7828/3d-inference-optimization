from types import MethodType
import math

import torch
from einops import rearrange

from kernels.layernorm.adaln import adaln


def fused_block(self, x, vec, pe):
    from hy3dgen.shapegen.models.denoisers.hunyuan3ddit import attention

    mod, _ = self.modulation(vec)
    x_mod = adaln(x, mod.scale, mod.shift, self.pre_norm.eps)
    qkv, mlp = torch.split(self.linear1(x_mod), [3 * self.hidden_size, self.mlp_hidden_dim], dim=-1)
    q, k, v = rearrange(qkv, "B L (K H D) -> K B H L D", K=3, H=self.num_heads)
    q, k = self.norm(q, k, v)
    attended = attention(q, k, v, pe=pe)
    return x + mod.gate * self.linear2(torch.cat((attended, self.mlp_act(mlp)), 2))


class StaticDenoiser:
    """One shape bucket and memory pool. Eager fallback admits other shapes."""

    def __init__(self, model):
        self.model = model
        self.frequencies = torch.exp(-math.log(model.time_factor) * torch.arange(128, dtype=torch.float32) / 128).cuda()
        self.graph = None
        self.key = None

    def forward(self, sample, timestep, context):
        model = self.model
        # Match upstream's positional argument semantics. Its third argument
        # sets max_period; time_factor inside timestep_embedding remains 1000.
        args = (1000.0 * timestep)[:, None].float() * self.frequencies[None, :]
        vec = model.time_in(torch.cat((args.cos(), args.sin()), dim=-1).to(sample.dtype))
        latent, cond = model.latent_in(sample), model.cond_in(context)
        for block in model.double_blocks:
            latent, cond = block(img=latent, txt=cond, vec=vec, pe=None)
        merged = torch.cat((cond, latent), dim=1)
        for block in model.single_blocks:
            merged = block(merged, vec=vec, pe=None)
        return model.final_layer(merged[:, cond.shape[1]:], vec)

    def __call__(self, sample, timestep, condition, *, guidance=None):
        context = condition["main"]
        key = tuple((tuple(item.shape), item.dtype, item.device) for item in (sample, timestep, context))
        if self.key is not None and key != self.key:
            return self.model(sample, timestep, condition, guidance=guidance)
        if self.graph is None:
            self.sample, self.timestep, self.context = (item.clone() for item in (sample, timestep, context))
            warmup = torch.cuda.Stream()
            warmup.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(warmup):
                self.forward(self.sample, self.timestep, self.context)
            torch.cuda.current_stream().wait_stream(warmup)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                self.output = self.forward(self.sample, self.timestep, self.context)
            self.graph, self.key = graph, key
        self.sample.copy_(sample)
        self.timestep.copy_(timestep)
        self.context.copy_(context)
        self.graph.replay()
        return self.output


class QuantizedProjection(torch.nn.Module):
    def __init__(self, original, mode):
        super().__init__()
        dtype = torch.int8 if mode == "int8" else torch.float8_e4m3fn
        cap = 127 if mode == "int8" else torch.finfo(dtype).max
        scale = original.weight.float().abs().amax(dim=1, keepdim=True).clamp_min(1e-9) / cap
        values = (original.weight.float() / scale).clamp(-cap, cap)
        self.register_buffer("weight", (values.round() if mode == "int8" else values).to(dtype))
        self.register_buffer("scale", scale)
        self.bias = original.bias

    def forward(self, value):
        weight = (self.weight.float() * self.scale).to(value.dtype)
        return torch.nn.functional.linear(value, weight, self.bias)


def optimize(pipe, variant):
    if pipe.low_memory:
        raise ValueError("Engine options require GPU-resident FP16/BF16")
    model = pipe.model
    if variant == "triton":
        for block in model.single_blocks:
            block.forward = MethodType(fused_block, block)
    elif variant == "graph":
        if model.guidance_embed:
            raise ValueError("Graph capture supports the selected nondistilled model only")
        return StaticDenoiser(model)
    elif variant in ("reuse", "kv"):
        from inference.grid import ReusableGridDecoder
        pipe.vae.volume_decoder = ReusableGridDecoder(cache_kv=variant == "kv")
    elif variant == "int8":
        # Scope quantization to the DiT's largest regular projections and
        # measure the impact on the final mesh. GEMM is still FP16/BF16.
        for block in model.single_blocks:
            block.linear1 = QuantizedProjection(block.linear1, variant)
            block.linear2 = QuantizedProjection(block.linear2, variant)
    elif variant in ("fp8", "fp8-weight"):
        from models.float8 import Float8Projection

        for block in model.single_blocks:
            block.linear1 = Float8Projection(block.linear1, native=variant == "fp8")
            block.linear2 = Float8Projection(block.linear2, native=variant == "fp8")
    elif variant == "compile":
        from models.engine import CompiledDenoiser

        return CompiledDenoiser(model)
    elif variant == "trt":
        from models.engine import TensorRTDenoiser

        return TensorRTDenoiser(model)
    elif variant == "trtvol":
        # DiT engine plus an engine for the field decoder chunk: profiling put that
        # chunk at 31% of end-to-end and 96% of it is arithmetic, not dispatch.
        from models.engine import TensorRTDenoiser
        from models.volume_engine import install

        install(pipe)
        return TensorRTDenoiser(model)
    elif variant == "trtfull":
        # All three fixed-shape blocks: DiT, field decoder and the image encoder.
        # The encoder was the largest untouched stage (13% to 17%) after the first
        # two engines landed.
        from models.encoder_engine import install as install_encoder
        from models.engine import TensorRTDenoiser
        from models.volume_engine import install as install_volume

        install_volume(pipe)
        install_encoder(pipe)
        return TensorRTDenoiser(model)
    elif variant == "trtband":
        # trtfull plus two-level volume decoding: a coarse pass over the whole volume,
        # then a full-resolution pass only on the shell around the surface. Profiling
        # put that shell at 13.6% of the grid, so 68 engine calls become 19.
        from models.banded_decoder import install as install_band
        from models.encoder_engine import install as install_encoder
        from models.engine import TensorRTDenoiser
        from models.volume_engine import install as install_volume

        install_volume(pipe)
        install_encoder(pipe)
        install_band(pipe)
        return TensorRTDenoiser(model)
    else:
        raise ValueError(f"Unknown engine variant {variant}")
    return model
