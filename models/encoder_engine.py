"""TensorRT engine for the image conditioner (DINOv2 ViT-g/14).

The conditioner is the third fixed-shape block in this pipeline: one image in, a
(1, 1370, 1536) token sequence out, called exactly once per generation. It costs
13% to 17% of end-to-end depending on the clock, and unlike the DiT it has never
been touched by any of the optimisations in this project.

The whole encoder is one transformer tower, so the same reasoning that made the
DiT work applies here: static shape, arithmetic dominated, no host round trips.
The only per-call host work is the image transform (resize, crop, normalise),
which stays in PyTorch because it is 1/1000 of the cost.

What this module does NOT do is change the arithmetic: the projection to 1536
hidden units and the patch embedding stay exactly as upstream ships them.

Shape changes fall back to the PyTorch encoder. The fallback keeps working even
after the engine has taken over the GPU, because the torch module is parked on
the host and only moved back when the engine cannot serve a call.
"""

import os
import sys
import time
from pathlib import Path
from typing import Any

import torch

from models import trt_flags

TRT_ROOT = Path(os.environ.get("TRT_ROOT", Path.home() / "tools/TensorRT-11.4.0.106"))
_ENGINE_ENV = os.environ.get("ENGINE_DIR")
ENGINE_DIR = Path(os.environ.get(
    "ENCODER_ENGINE_DIR",
    (Path(_ENGINE_ENV).parent / "3d-encoder") if _ENGINE_ENV else
    Path(__file__).resolve().parents[1] / ".engine-cache/3d-encoder",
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
    def __init__(self, tower):
        super().__init__()
        self.tower = tower

    def forward(self, pixel_values):
        return self.tower(pixel_values).last_hidden_state


def export_onnx(tower, pixel_values, target: Path) -> Path:
    """Export the DINOv2 tower. Attention is written as matmul/softmax because the
    ONNX graph has no SDPA op (and on this card the torch SDPA path falls back to
    the slow math kernel anyway)."""
    import torch.nn.functional as F

    original = F.scaled_dot_product_attention
    F.scaled_dot_product_attention = _manual_attention()
    try:
        module = _ExportModule(tower).eval()
        with torch.inference_mode():
            torch.onnx.export(
                module, (pixel_values,), str(target),
                input_names=["pixel_values"], output_names=["last_hidden_state"],
                opset_version=17, do_constant_folding=True, dynamo=False,
            )
    finally:
        F.scaled_dot_product_attention = original
    return target


class ImageEncoderEngine(torch.nn.Module):
    """Drop-in replacement for ``pipe.conditioner`` (a ``SingleImageEncoder``)."""

    def __init__(self, conditioner, *, workdir: Path = ENGINE_DIR, rebuild: bool = False,
                 keep_torch_on_gpu: bool = False):
        super().__init__()
        self.conditioner = conditioner
        workdir = trt_flags.engine_dir(workdir)
        self.workdir = Path(workdir)
        self.rebuild = rebuild
        # The encoder is 1.1B parameters: keeping both the torch module and the
        # engine resident costs about 4.4 GB on an 8 GB card and the rest of the
        # pipeline needs room, so the torch copy parks on the host by default.
        self.keep_torch_on_gpu = keep_torch_on_gpu
        self.engine = None
        self.context = None
        self.key = None
        self.tensors: dict[str, torch.Tensor] = {}
        self.build_ms = None
        self.calls = 0
        self.engine_calls = 0
        self._parked = False

    # -- construction -------------------------------------------------------
    def _bootstrap(self, pixel_values):
        trt = _load_trt()
        self.trt = trt
        batch, c, h, w = pixel_values.shape
        bucket = self.workdir
        if batch != 1 or pixel_values.dtype != torch.float16:
            # ONNX external data names are independent of the model filename.
            # Keep each static shape in its own directory during export.
            dtype = str(pixel_values.dtype).split(".")[-1]
            bucket = bucket / f"b{batch}-{dtype}-c{c}-h{h}-w{w}"
        bucket.mkdir(parents=True, exist_ok=True)
        self.onnx_path = bucket / f"encoder-c{c}-h{h}-w{w}.onnx"
        self.engine_path = bucket / f"encoder-c{c}-h{h}-w{w}.fp16.engine"
        build = self.rebuild or not self.engine_path.is_file()
        if build:
            started = time.perf_counter()
            export_onnx(self.conditioner.main_image_encoder.model, pixel_values, self.onnx_path)
            print(f"[encoder-trt] 导出 ONNX {self.onnx_path.name} "
                  f"{self.onnx_path.stat().st_size / 2**20:.1f} MiB "
                  f"{(time.perf_counter() - started) * 1000:.0f} ms", file=sys.stderr)
        if not self.keep_torch_on_gpu:
            self._park_conditioner()
        if build:
            started = time.perf_counter()
            self._build()
            self.build_ms = round((time.perf_counter() - started) * 1000, 2)
            print(f"[encoder-trt] 构建引擎 {self.build_ms} ms "
                  f"{self.engine_path.stat().st_size / 2**20:.1f} MiB", file=sys.stderr)
        self._load()
        cached = self.tensors["pixel_values"]
        if cached.shape != pixel_values.shape or cached.dtype != pixel_values.dtype:
            raise RuntimeError(f"TensorRT encoder cache {self.engine_path} has incompatible input")
        self.key = self._key(pixel_values)
        print(f"[encoder-trt] 引擎就绪 输入 {tuple(self.tensors['pixel_values'].shape)} "
              f"输出 {tuple(self.tensors['last_hidden_state'].shape)}", file=sys.stderr)

    def _build(self):
        trt = self.trt
        logger = trt.Logger(trt.Logger.WARNING)
        builder = trt.Builder(logger)
        network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
        parser = trt.OnnxParser(network, logger)
        if not parser.parse_from_file(str(self.onnx_path)):
            raise RuntimeError(f"ONNX 解析失败：{parser.get_error(0)}")
        config = builder.create_builder_config()
        trt_flags.configure(config, trt)
        config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 2 << 30)
        profile = builder.create_optimization_profile()
        for index in range(network.num_inputs):
            tensor = network.get_input(index)
            dims = tuple(tensor.shape)
            profile.set_shape(tensor.name, dims, dims, dims)
        config.add_optimization_profile(profile)
        serialized = builder.build_serialized_network(network, config)
        if serialized is None:
            raise RuntimeError("TensorRT 构建失败，见上方日志")
        self.engine_path.write_bytes(serialized)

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

    def _park_conditioner(self):
        self.conditioner.to("cpu")
        torch.cuda.empty_cache()
        self._parked = True

    @staticmethod
    def _key(pixel_values):
        return (tuple(pixel_values.shape), pixel_values.dtype)

    # -- call ---------------------------------------------------------------
    def _pixels(self, image):
        """The upstream preprocessing, unchanged: value-range map, resize, crop,
        normalise, cast. Runs on the GPU because the resize is cheaper there and
        the engine input lives there too."""
        main = self.conditioner.main_image_encoder
        model = main.model
        image = (image - (-1)) / (1 - (-1))
        image = image.to(device="cuda" if torch.cuda.is_available() else "cpu",
                         dtype=model.dtype)
        return main.transform(image)

    def _fallback(self, image, mask, kwargs):
        if self._parked:
            self.conditioner.to("cuda")
            self._parked = False
        try:
            return self.conditioner(image=image, mask=mask, **kwargs)
        finally:
            if self.conditioner is not None and not self.keep_torch_on_gpu:
                self._park_conditioner()

    def forward(self, image, mask=None, **kwargs):
        self.calls += 1
        pixels = self._pixels(image)
        if self.key is None:
            self._bootstrap(pixels)
        elif self._key(pixels) != self.key:
            return self._fallback(image, mask, kwargs)

        context = self.context
        if context is None:
            raise RuntimeError("执行上下文还没建立")
        self.tensors["pixel_values"].copy_(pixels)
        context.set_tensor_address("pixel_values", self.tensors["pixel_values"].data_ptr())
        context.set_tensor_address("last_hidden_state", self.tensors["last_hidden_state"].data_ptr())
        current = torch.cuda.current_stream()
        self.stream.wait_stream(current)
        with torch.cuda.stream(self.stream):
            context.execute_async_v3(self.stream.cuda_stream)
        current.wait_stream(self.stream)
        self.engine_calls += 1
        return {"main": self.tensors["last_hidden_state"].clone()}

    def unconditional_embedding(self, batch_size, **kwargs):
        # The upstream implementation asks the torch module for zeros, which puts
        # them on whatever device the module currently sits on -- and this wrapper
        # parks that module on the CPU once the engine is built. The caller then
        # concatenates them with the engine output, which lives on the GPU:
        #   RuntimeError: Expected all tensors to be on the same device, but got
        #   tensors is on cpu, different from other tensors on cuda:0
        # So build the zeros next to the engine output instead.
        template = self.tensors.get("last_hidden_state")
        if template is None:
            return self.conditioner.unconditional_embedding(batch_size, **kwargs)
        zeros = torch.zeros((batch_size,) + tuple(template.shape[1:]),
                            dtype=template.dtype, device=template.device)
        return {"main": zeros}


def install(pipe, *, rebuild: bool = False, keep_torch_on_gpu: bool = False):
    """Swap ``pipe.conditioner`` for the engine, keeping a working fallback."""
    conditioner = pipe.conditioner
    engine = ImageEncoderEngine(conditioner, rebuild=rebuild,
                                keep_torch_on_gpu=keep_torch_on_gpu)
    pipe.conditioner = engine
    return engine
