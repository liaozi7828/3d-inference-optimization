import sys
from types import ModuleType
from pathlib import Path

import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
DEFAULTS = yaml.safe_load((ROOT / "configs/model.yaml").read_text())
DTYPES = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}


def load_model(dtype, assets=ROOT / ".assets"):
    sys.path.insert(0, str(assets / "upstream"))
    # Import the upstream shape subpackage directly. Its convenience __init__
    # also imports optional MeshLab mesh editing, which this pipeline never uses.
    shape = ModuleType("hy3dgen.shapegen")
    shape.__path__ = [str(assets / "upstream/hy3dgen/shapegen")]
    sys.modules.setdefault(shape.__name__, shape)
    from hy3dgen.shapegen.pipelines import Hunyuan3DDiTFlowMatchingPipeline

    filename = assets / "weights/model.fp16.safetensors"
    if not filename.is_file():
        raise FileNotFoundError(f"Run bash bootstrap.sh to prepare {filename}")
    # Instantiate directly in the target storage dtype to avoid simultaneous
    # multi-GB FP32 and FP16 parameter copies in the WSL host.
    previous = torch.get_default_dtype()
    load_dtype = torch.float16 if dtype == "fp32" else DTYPES[dtype]
    try:
        torch.set_default_dtype(load_dtype)
        pipe = Hunyuan3DDiTFlowMatchingPipeline.from_single_file(
            str(filename), str(assets / "weights/config.yaml"), device="cpu",
            dtype=load_dtype, use_safetensors=True,
        )
    finally:
        torch.set_default_dtype(previous)
    # FP32 uses stage transfers to fit the desktop GPU. Keep modest-precision
    # models resident so the production worker amortizes model transfers.
    pipe.device = torch.device("cuda")
    pipe.low_memory = dtype == "fp32"
    pipe.dtype = DTYPES[dtype]
    for module in (pipe.model, pipe.conditioner, pipe.vae):
        module.eval()
        if not pipe.low_memory:
            module.to("cuda")
    return pipe
