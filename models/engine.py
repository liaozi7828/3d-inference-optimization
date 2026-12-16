"""Engine-level paths for the DiT denoiser: torch.compile and TensorRT.

Both paths need one thing first: a denoiser forward that is plain ATen. The
upstream ``Hunyuan3DDiT.forward`` is a superset (guidance embedding, optional
positional embeddings, multiple condition branches); this fixed model uses none
of that, so ``denoiser_forward`` below is the same closed-form the CUDA Graph
variant already uses (``models/optimized.py::StaticDenoiser.forward``). Keeping
one implementation means the compiled path, the engine path and the graph path
can be compared against the same arithmetic.

What each path buys, and what it costs:

* ``compile`` runs the forward through torch.compile (inductor). It fuses the
  elementwise chains (AdaLN modulation, GELU, residual adds) and removes the
  Python loop over blocks, but it is still the same kernels on the same data.
  First call pays the compile (tens of seconds); later calls are the measured
  numbers. Shapes are baked in, so a different batch or token count falls back
  to eager rather than silently recompiling mid-benchmark.
* ``trt`` exports the forward to ONNX and lets TensorRT build an FP16 engine.
  ONNX has no ``scaled_dot_product_attention`` op, so the export swaps attention
  for an explicit matmul/softmax/matmul with the same scale. The swap is guarded
  and restored, and it is the only arithmetic change on this path: if the mesh
  changes, that is the first place to look.

Neither path touches the VAE or the image encoder; the report labels the stage
so the reader knows what the number covers.
"""

from __future__ import annotations

import importlib
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import torch

from models import trt_flags

TRT_ROOT = Path(os.environ.get("TRT_ROOT", Path.home() / "tools/TensorRT-11.4.0.106"))
ENGINE_DIR = Path(os.environ.get("ENGINE_DIR", Path.home() / "engine-cache/3d-dit"))


def denoiser_forward(model, frequencies, sample, timestep, context):
    """The denoiser body, with no Python-level dispatch beyond the block loops."""
    args = (1000.0 * timestep)[:, None].float() * frequencies[None, :]
    vec = model.time_in(torch.cat((args.cos(), args.sin()), dim=-1).to(sample.dtype))
    latent, cond = model.latent_in(sample), model.cond_in(context)
    for block in model.double_blocks:
        latent, cond = block(img=latent, txt=cond, vec=vec, pe=None)
    merged = torch.cat((cond, latent), dim=1)
    for block in model.single_blocks:
        merged = block(merged, vec=vec, pe=None)
    return model.final_layer(merged[:, cond.shape[1]:], vec)


def time_frequencies(model):
    return torch.exp(-math.log(model.time_factor) * torch.arange(128, dtype=torch.float32) / 128).cuda()


class CompiledDenoiser:
    """torch.compile around the denoiser body, keyed on input shapes."""

    def __init__(self, model, *, mode="reduce-overhead"):
        self.model = model
        self.frequencies = time_frequencies(model)
        self.mode = mode
        self.fn = None
        self.key = None
        self.compile_ms = None

    def _call(self, sample, timestep, context):
        return denoiser_forward(self.model, self.frequencies, sample, timestep, context)

    def __call__(self, sample, timestep, condition, *, guidance=None):
        context = condition["main"]
        key = tuple((tuple(item.shape), item.dtype) for item in (sample, timestep, context))
        if self.key is not None and key != self.key:
            # A new shape would trigger a full recompile inside the timed
            # region and produce a number that measures inductor, not inference.
            return self.model(sample, timestep, condition, guidance=guidance)
        if self.fn is None:
            started = time.perf_counter()
            self.fn = torch.compile(self._call, mode=self.mode)
            self.fn(sample, timestep, context)
            torch.cuda.synchronize()
            self.compile_ms = round((time.perf_counter() - started) * 1000, 2)
            self.key = key
            print(f"[compile] 首次编译并跑通 {self.compile_ms} ms", file=sys.stderr)
        return self.fn(sample, timestep, context)


def _manual_attention():
    """Matmul/softmax/matmul with SDPA's default scale (1/sqrt(head_dim))."""

    def attention(q, k, v, **kwargs):
        weights = (q * (q.shape[-1] ** -0.5)) @ k.transpose(-1, -2)
        weights = weights.softmax(dim=-1)
        return weights @ v

    return attention


class _ExportModule(torch.nn.Module):
    """Shape-specialised wrapper so the exporter sees one fixed graph."""

    def __init__(self, model, frequencies):
        super().__init__()
        self.model, self.frequencies = model, frequencies

    def forward(self, sample, timestep, context):
        return denoiser_forward(self.model, self.frequencies, sample, timestep, context)


def export_onnx(model, sample, timestep, context, target):
    """Export the denoiser body with attention written out as matmul/softmax."""
    from hy3dgen.shapegen.models.denoisers import hunyuan3ddit

    original = hunyuan3ddit.scaled_dot_product_attention
    hunyuan3ddit.scaled_dot_product_attention = _manual_attention()
    try:
        module = _ExportModule(model, time_frequencies(model)).eval()
        with torch.inference_mode():
            torch.onnx.export(
                module, (sample, timestep, context), str(target),
                input_names=["sample", "timestep", "context"], output_names=["out"],
                opset_version=17, do_constant_folding=True, dynamo=False,
            )
    finally:
        hunyuan3ddit.scaled_dot_product_attention = original
    return target


def _load_trt() -> Any:
    """Import the TensorRT Python bindings, which only the engine image ships.

    ``tensorrt`` 的包体是动态装配的：真正的类由 ``tensorrt_libs`` 在 import 时注入，
    静态检查器看到的要么是「找不到模块」（没装这个包的环境），要么是「模块里没有
    Logger 这类属性」（装了的环境），两种都不是代码问题。用 ``importlib`` 取回来并
    标注成 ``Any``，运行时行为完全一致，也不必给十几行加 ignore。
    """
    for candidate in (TRT_ROOT / "python", TRT_ROOT / "lib"):
        if candidate.is_dir() and str(candidate) not in sys.path:
            sys.path.insert(0, str(candidate))
    try:
        trt = importlib.import_module("tensorrt")
    except ModuleNotFoundError as err:
        raise RuntimeError(
            "TensorRT 的 Python 绑定不在当前环境。--variant trt 要用装了它的镜像："
            "bash run.sh trt ...（镜像 codex-3d-inference:trt 只多装约 2 MB 的 wheel，"
            "共享库来自运行时挂载的 /opt/trt/lib，见 reports/engine_paths.md）"
        ) from err

    return trt


class TensorRTDenoiser:
    """ONNX to TensorRT FP16 engine for the denoiser body.

    The engine is built from the first batch of inputs it sees, because the
    token count depends on the image and the batch depends on how many seeds
    the pipeline runs. Building is a one-off cost that belongs outside the
    measured window: ``tools/build_engine.py`` pays it once so that
    ``--variant trt`` afterwards only deserialises the cached engine.
    """

    def __init__(self, model, *, workdir=ENGINE_DIR, rebuild=False):
        self.trt = _load_trt()
        self.model = model
        self.workdir = trt_flags.engine_dir(workdir)
        self.rebuild = rebuild
        self.engine = None
        self.context = None
        self.key = None
        self.export_ms = None
        self.build_ms = None
        self.engine_calls = 0

    def _bootstrap(self, sample, timestep, context):
        workdir = self.workdir
        workdir.mkdir(parents=True, exist_ok=True)
        # Batch 1 uses the original cache. Other input shapes must not bind
        # their tensors to an engine built for the original shape.
        actual_shapes = tuple(tuple(item.shape) for item in (sample, timestep, context))
        legacy_shapes = ((2, 512, 64), (2,), (2, 1370, 1536))
        suffix = "" if actual_shapes == legacy_shapes and sample.dtype == torch.float16 else (
            "-" + "_".join("x".join(map(str, shape)) for shape in actual_shapes)
            + "-" + str(sample.dtype).split(".")[-1]
        )
        self.onnx_path = workdir / f"dit{suffix}.onnx"
        self.engine_path = workdir / f"dit{suffix}.fp16.engine"
        if self.rebuild or not self.onnx_path.is_file():
            started = time.perf_counter()
            model_device = next(self.model.parameters()).device
            try:
                self.model.to(sample.device)
                export_onnx(self.model, sample, timestep, context, self.onnx_path)
            finally:
                self.model.to(model_device)
                torch.cuda.empty_cache()
            self.export_ms = round((time.perf_counter() - started) * 1000, 2)
            print(f"[trt] 导出 ONNX {self.onnx_path.name} "
                  f"{self.onnx_path.stat().st_size / 2**20:.0f} MiB {self.export_ms} ms", file=sys.stderr)
        if self.rebuild or not self.engine_path.is_file():
            started = time.perf_counter()
            self._build(self.onnx_path, self.engine_path)
            self.build_ms = round((time.perf_counter() - started) * 1000, 2)
            print(f"[trt] 构建引擎 {self.build_ms} ms "
                  f"{self.engine_path.stat().st_size / 2**20:.0f} MiB", file=sys.stderr)
        self._load_engine()
        self._allocate()
        for name, value in zip(("sample", "timestep", "context"), (sample, timestep, context)):
            if self.tensors[name].shape != value.shape or self.tensors[name].dtype != value.dtype:
                raise RuntimeError(f"TensorRT DiT cache {self.engine_path} has incompatible {name}")
        # context 进到这里已经是张量（__call__ 里取了 condition["main"]），
        # 再下标一次会报 IndexError: too many indices for tensor of dimension 3。
        self.key = self._key(sample, timestep, context)
        print(f"[trt] 引擎就绪，输入 {[tuple(self.tensors[n].shape) for n in ('sample', 'timestep', 'context')]}",
              file=sys.stderr)

    @staticmethod
    def _key(sample, timestep, context):
        return tuple((tuple(item.shape), item.dtype) for item in (sample, timestep, context))

    def _build(self, onnx_path, engine_path):
        trt = self.trt
        logger = trt.Logger(trt.Logger.WARNING)
        builder = trt.Builder(logger)
        network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
        parser = trt.OnnxParser(network, logger)
        if not parser.parse_from_file(str(onnx_path)):
            raise RuntimeError(f"ONNX 解析失败：{parser.get_error(0)}")
        config = builder.create_builder_config()
        config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 2 << 30)
        trt_flags.configure(config, trt)
        profile = builder.create_optimization_profile()
        for index in range(network.num_inputs):
            tensor = network.get_input(index)
            shape = tuple(tensor.shape)
            profile.set_shape(tensor.name, shape, shape, shape)
        config.add_optimization_profile(profile)
        serialized = builder.build_serialized_network(network, config)
        if serialized is None:
            raise RuntimeError("TensorRT 构建失败，见上方日志")
        engine_path.write_bytes(serialized)

    def _load_engine(self):
        trt = self.trt
        self.logger = trt.Logger(trt.Logger.WARNING)
        runtime = trt.Runtime(self.logger)
        engine = runtime.deserialize_cuda_engine(self.engine_path.read_bytes())
        if engine is None:
            raise RuntimeError("引擎反序列化失败")
        context = engine.create_execution_context()
        if context is None:
            raise RuntimeError("create_execution_context 返回 None")
        self.engine, self.context = engine, context
        self.stream = torch.cuda.Stream()

    def _allocate(self):
        trt = self.trt
        engine = self.engine
        if engine is None:
            raise RuntimeError("引擎还没加载：先调 _load_engine()")
        self.tensors = {}
        for index in range(engine.num_io_tensors):
            name = engine.get_tensor_name(index)
            mode = engine.get_tensor_mode(name)
            shape = tuple(engine.get_tensor_shape(name))
            if -1 in shape:
                raise RuntimeError(f"引擎张量 {name} 有动态维 {shape}，本脚本只导出静态形状")
            dtype = {trt.DataType.HALF: torch.float16, trt.DataType.FLOAT: torch.float32,
                     trt.DataType.BF16: torch.bfloat16}[engine.get_tensor_dtype(name)]
            self.tensors[name] = torch.empty(shape, dtype=dtype, device="cuda")
            if mode == trt.TensorIOMode.INPUT and name not in ("sample", "timestep", "context"):
                raise RuntimeError(f"未预期的输入张量 {name}")
        self.input_names = ["sample", "timestep", "context"]

    def __call__(self, sample, timestep, condition, *, guidance=None):
        if self.engine is None:
            self._bootstrap(sample, timestep, condition["main"])
        if self._key(sample, timestep, condition["main"]) != self.key:
            return self.model(sample, timestep, condition, guidance=guidance)
        context = self.context
        if context is None:
            raise RuntimeError("执行上下文还没建立")
        self.tensors["sample"].copy_(sample)
        self.tensors["timestep"].copy_(timestep)
        self.tensors["context"].copy_(condition["main"])
        for name, tensor in self.tensors.items():
            context.set_tensor_address(name, tensor.data_ptr())
        current = torch.cuda.current_stream()
        self.stream.wait_stream(current)
        if not context.execute_async_v3(self.stream.cuda_stream):
            raise RuntimeError("TensorRT DiT enqueue failed")
        self.stream.synchronize()
        self.engine_calls += 1
        return self.tensors["out"]
