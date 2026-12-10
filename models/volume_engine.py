"""TensorRT engine for one chunk of the shape-VAE field decoder.

The DiT was worth a 1.88x engine because it is a fixed-shape transformer body called
6 times. The field decoder is the same kind of target for a different reason: the
chunk size is a constant (4096 points), the latent tensor is a constant (2, 1370,
1536), and the decoder is called 68 times per generation. Its cost is 97% of the
"field sampling" stage and 31% of end-to-end, and the profiling in
reports/engine_paths.md shows 96% of that time is arithmetic, not dispatch - so the
lever is a better implementation of the same arithmetic, not fewer launches.

Two things make this engine cheaper to run than a naive per-chunk engine:

* the latents do not change across the 68 calls, so they are copied once per
  generation and the bound address is reused;
* queries are 24 KiB each, so the remaining per-call traffic is negligible.

Shape changes (a different resolution or chunk size) fall back to the PyTorch
decoder instead of silently rebuilding a second engine mid-benchmark.
"""

import importlib
import os
import sys
import time
from pathlib import Path
from typing import Any

import torch

from models import trt_flags

TRT_ROOT = Path(os.environ.get("TRT_ROOT", Path.home() / "tools/TensorRT-11.4.0.106"))
# run.sh 把 DiT 引擎缓存放 /project/.engine-cache/3d-dit，这里并排放同级目录。
# 不要用 /home/app 下面的路径：容器是 --rm 的，下一次运行就找不到引擎，会重编 24 秒。
_ENGINE_ENV = os.environ.get("ENGINE_DIR")
ENGINE_DIR = Path(os.environ.get(
    "VOLUME_ENGINE_DIR",
    (Path(_ENGINE_ENV).parent / "3d-volume") if _ENGINE_ENV else
    Path(__file__).resolve().parents[1] / ".engine-cache/3d-volume",
))


def _load_trt() -> Any:
    from models.engine import _load_trt as load

    return load()


def _manual_attention():
    def attention(q, k, v, **kwargs):
        weights = (q * (q.shape[-1] ** -0.5)) @ k.transpose(-1, -2)
        return weights.softmax(dim=-1) @ v

    return attention


class _ExportModule(torch.nn.Module):
    def __init__(self, decoder):
        super().__init__()
        self.decoder = decoder

    def forward(self, queries, latents):
        return self.decoder(queries=queries, latents=latents)


def export_onnx(decoder, queries, latents, target: Path) -> Path:
    """Export one decoder call. Attention is written out as matmul/softmax because
    the ONNX graph has no SDPA op and the legacy exporter cannot encode it."""
    import torch.nn.functional as F

    original = F.scaled_dot_product_attention
    F.scaled_dot_product_attention = _manual_attention()
    try:
        module = _ExportModule(decoder).eval()
        with torch.inference_mode():
            torch.onnx.export(
                module, (queries, latents), str(target),
                input_names=["queries", "latents"], output_names=["occ"],
                opset_version=17, do_constant_folding=True, dynamo=False,
            )
    finally:
        F.scaled_dot_product_attention = original
    return target


class GeoDecoderEngine(torch.nn.Module):
    """Drop-in replacement for ``vae.geo_decoder``.

    Subclasses ``nn.Module`` because ``pipe.vae.geo_decoder`` is a module attribute:
    assigning a plain callable there raises ``TypeError: cannot assign ... as child
    module``. The original decoder stays a child module, so ``.to()`` and state_dict
    keep working, and any shape the engine was not built for falls back to it.
    """

    def __init__(self, decoder, *, workdir: Path = ENGINE_DIR, rebuild: bool = False):
        super().__init__()
        self.decoder = decoder
        self.workdir = trt_flags.engine_dir(workdir)
        self.rebuild = rebuild
        self.engine = None
        self.context = None
        self.key = None
        self.tensors: dict[str, torch.Tensor] = {}
        self.latents_ref = None
        self.build_ms = None
        self.calls = 0
        self.engine_calls = 0

    # -- construction -------------------------------------------------------
    def _bootstrap(self, queries, latents):
        trt = _load_trt()
        self.trt = trt
        self.workdir.mkdir(parents=True, exist_ok=True)
        shape = f"q{queries.shape[1]}_b{queries.shape[0]}"
        self.onnx_path = self.workdir / f"volume-{shape}.onnx"
        self.engine_path = self.workdir / f"volume-{shape}.fp16.engine"
        if self.rebuild or not self.onnx_path.is_file():
            started = time.perf_counter()
            export_onnx(self.decoder, queries, latents, self.onnx_path)
            print(f"[volume-trt] 导出 ONNX {self.onnx_path.name} "
                  f"{self.onnx_path.stat().st_size / 2**20:.1f} MiB "
                  f"{(time.perf_counter() - started) * 1000:.0f} ms", file=sys.stderr)
        if self.rebuild or not self.engine_path.is_file():
            started = time.perf_counter()
            self._build()
            self.build_ms = round((time.perf_counter() - started) * 1000, 2)
            print(f"[volume-trt] 构建引擎 {self.build_ms} ms "
                  f"{self.engine_path.stat().st_size / 2**20:.1f} MiB", file=sys.stderr)
        self._load()
        self.key = self._key(queries, latents)
        print(f"[volume-trt] 引擎就绪 输入 {[tuple(self.tensors[n].shape) for n in ('queries', 'latents')]}",
              file=sys.stderr)

    def _build(self):
        trt = self.trt
        logger = trt.Logger(trt.Logger.WARNING)
        builder = trt.Builder(logger)
        network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
        parser = trt.OnnxParser(network, logger)
        if not parser.parse_from_file(str(self.onnx_path)):
            raise RuntimeError(f"ONNX 解析失败：{parser.get_error(0)}")
        config = builder.create_builder_config()
        config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)
        trt_flags.configure(config, trt)
        profile = builder.create_optimization_profile()
        for index in range(network.num_inputs):
            tensor = network.get_input(index)
            dims = tuple(tensor.shape)
            profile.set_shape(tensor.name, dims, dims, dims)
        config.add_optimization_profile(profile)
        serialized = builder.build_serialized_network(network, config)
        if serialized is None:
            raise RuntimeError("TensorRT 构建失败，见上方日志")
        self.engine_path.write_bytes(bytes(serialized))

    def _load(self):
        trt = self.trt
        logger = trt.Logger(trt.Logger.WARNING)
        runtime = trt.Runtime(logger)
        engine = runtime.deserialize_cuda_engine(self.engine_path.read_bytes())
        if engine is None:
            raise RuntimeError("引擎反序列化失败")
        context = engine.create_execution_context()
        if context is None:
            raise RuntimeError("create_execution_context 返回 None")
        self.engine, self.context = engine, context
        self.stream = torch.cuda.Stream()
        for index in range(engine.num_io_tensors):
            name = engine.get_tensor_name(index)
            dims = tuple(engine.get_tensor_shape(name))
            if -1 in dims:
                raise RuntimeError(f"张量 {name} 有动态维 {dims}")
            dtype = {trt.DataType.HALF: torch.float16, trt.DataType.FLOAT: torch.float32,
                     trt.DataType.BF16: torch.bfloat16}[engine.get_tensor_dtype(name)]
            self.tensors[name] = torch.empty(dims, dtype=dtype, device="cuda")

    @staticmethod
    def _key(queries, latents):
        return ((tuple(queries.shape), queries.dtype), (tuple(latents.shape), latents.dtype))

    # -- call ---------------------------------------------------------------
    def forward(self, *, queries=None, query_embeddings=None, latents=None):
        self.calls += 1
        if query_embeddings is not None or queries is None or latents is None:
            return self.decoder(query_embeddings=query_embeddings, latents=latents)
        if self.key is None:
            self._bootstrap(queries, latents)
        elif self._key(queries, latents) != self.key:
            return self.decoder(queries=queries, latents=latents)

        context = self.context
        if context is None:
            raise RuntimeError("执行上下文还没建立")
        if latents is not self.latents_ref:
            # 不能拿 data_ptr 判断“还是同一份 latents”：缓存分配器会把刚释放的地址
            # 再发给下一轮的张量，地址相同而内容已经变了，引擎就会一直用上一轮的
            # 隐变量（症状：不同 seed 生成出逐顶点相同的 mesh）。持有引用可以保证
            # 这个地址在持有期间不会被别人复用，于是“同一对象”就是“同一份内容”。
            self.tensors["latents"].copy_(latents)
            self.latents_ref = latents
            context.set_tensor_address("latents", self.tensors["latents"].data_ptr())
        self.tensors["queries"].copy_(queries)
        context.set_tensor_address("queries", self.tensors["queries"].data_ptr())
        context.set_tensor_address("occ", self.tensors["occ"].data_ptr())
        # 引擎跑在自己的流上，用事件和当前流对接：copy_ 在当前流，引擎流先等当前
        # 流，跑完再让当前流等引擎流。这样 67 次调用之间不需要同步，只有调用方最后
        # 取结果时同步一次；直接在当前流上 enqueue 会被 TensorRT 警告“默认流会额外
        # 调 cudaStreamSynchronize”。
        current = torch.cuda.current_stream()
        self.stream.wait_stream(current)
        with torch.cuda.stream(self.stream):
            context.execute_async_v3(self.stream.cuda_stream)
        current.wait_stream(self.stream)
        self.engine_calls += 1
        # 每次调用必须返回独立内存：调用方把 68 个 chunk 的 logits 收集起来、最后
        # 才 torch.cat 成一整卷，直接返回同一个 occ 缓冲会让 68 项全部别名到最后
        # 一块，整卷变成重复值，marching_cubes 报
        # ValueError: Surface level must be within volume data range.
        return self.tensors["occ"].clone()


def install(pipe, *, rebuild: bool = False):
    """Swap the shape-VAE field decoder for its engine, keeping a fallback."""
    decoder = pipe.vae.geo_decoder
    engine = GeoDecoderEngine(decoder, rebuild=rebuild)
    pipe.vae.geo_decoder = engine
    return engine
