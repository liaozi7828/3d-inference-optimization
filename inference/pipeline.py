import contextlib
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from models.baseline import DEFAULTS, load_model


@dataclass(frozen=True)
class Settings:
    steps: int = DEFAULTS["steps"]
    resolution: int = DEFAULTS["resolution"]
    chunks: int = DEFAULTS["chunks"]
    guidance: float = DEFAULTS["guidance"]


def tensor_info(value):
    if isinstance(value, torch.Tensor):
        return {"shape": list(value.shape), "dtype": str(value.dtype), "device": str(value.device)}
    if isinstance(value, dict):
        return {key: tensor_info(item) for key, item in value.items()}
    return str(type(value).__name__)


def memory():
    stats = torch.cuda.memory_stats()
    return {"allocated_mib": round(torch.cuda.memory_allocated() / 2**20, 2),
            "reserved_mib": round(torch.cuda.memory_reserved() / 2**20, 2),
            "peak_allocated_mib": round(torch.cuda.max_memory_allocated() / 2**20, 2),
            "peak_reserved_mib": round(torch.cuda.max_memory_reserved() / 2**20, 2),
            "inactive_split_mib": round(stats.get("inactive_split_bytes.all.current", 0) / 2**20, 2),
            "inactive_split_peak_mib": round(stats.get("inactive_split_bytes.all.peak", 0) / 2**20, 2),
            "alloc_retries_total": stats.get("num_alloc_retries", 0), "oom_total": stats.get("num_ooms", 0)}


@contextlib.contextmanager
def stage(name, records):
    with torch.profiler.record_function(name), torch.cuda.nvtx.range(name):
        if records is None:
            yield
            return
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        yield
        torch.cuda.synchronize()
        records[name] = {"ms": round((time.perf_counter() - start) * 1000, 2), **memory()}


class Generator:
    def __init__(self, dtype="fp16", variant="baseline"):
        self.dtype, self.variant = dtype, variant
        # 预处理里的 recenter 在上游实现里对整张 size^2 画布做 float32 合成，
        # 1024^2 上传要 14 ms（见 profiling/cpu_profile.py）。fast_pre 用同
        # 一套算术只在粘贴框内合成，输出逐像素相同（tests/test_fast_pre.py）。
        # FAST_PRE=0 保留给 A/B。
        if os.environ.get("FAST_PRE", "1") != "0":
            from inference.fast_pre import install
            install()
        self.pipe = load_model(dtype)
        self.denoiser = self.pipe.model
        if variant != "baseline":
            from models.optimized import optimize
            self.denoiser = optimize(self.pipe, variant)

    @contextlib.contextmanager
    def on_device(self, module):
        if self.pipe.low_memory:
            module.to(device="cuda", dtype=self.pipe.dtype)
        try:
            yield
        finally:
            if self.pipe.low_memory:
                module.to(device="cpu", dtype=torch.float16)
                torch.cuda.empty_cache()

    @torch.inference_mode()
    def generate(self, images, seeds, settings, *, inspect=False):
        from hy3dgen.shapegen.pipelines import export_to_trimesh, retrieve_timesteps

        pipe = self.pipe
        stages = {} if inspect else None
        tensors = {}
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        with stage("preprocess", stages):
            cond_inputs = pipe.prepare_image(images)
            image = cond_inputs.pop("image")
        with stage("image_encoder", stages), self.on_device(pipe.conditioner):
            cond = pipe.encode_cond(image=image, additional_cond_inputs=cond_inputs,
                                    do_classifier_free_guidance=True, dual_guidance=False)
        with stage("diffusion_transformer", stages), self.on_device(pipe.model):
            timesteps, _ = retrieve_timesteps(pipe.scheduler, settings.steps, pipe.device,
                                              sigmas=np.linspace(0, 1, settings.steps))
            rngs = [torch.Generator(device=pipe.device).manual_seed(seed) for seed in seeds]
            # Generate initial noise in full precision before converting so all
            # precision experiments start from the same noise distribution/sample.
            latents = pipe.prepare_latents(len(seeds), torch.float32, pipe.device, rngs).to(pipe.dtype)
            tensors["noise"] = tensor_info(latents)
            for step in timesteps:
                sample = torch.cat((latents, latents))
                t = step.expand(sample.shape[0]).to(latents.dtype) / pipe.scheduler.config.num_train_timesteps
                positive, negative = self.denoiser(sample, t, cond, guidance=None).chunk(2)
                noise = negative + settings.guidance * (positive - negative)
                latents = pipe.scheduler.step(noise, step, latents).prev_sample.to(pipe.dtype)
        with self.on_device(pipe.vae):
            with stage("vae_decoder", stages):
                features = pipe.vae(latents / pipe.vae.scale_factor)
            with stage("field_and_marching_cubes", stages):
                meshes = export_to_trimesh(pipe.vae.latents2mesh(
                    features, bounds=1.01, mc_level=0.0, num_chunks=settings.chunks,
                    octree_resolution=settings.resolution, mc_algo=None, enable_pbar=False,
                ))
        torch.cuda.synchronize()
        total_ms = round((time.perf_counter() - started) * 1000, 2)
        if len(meshes) != len(seeds) or any(mesh is None or not len(mesh.faces) for mesh in meshes):
            raise ValueError("3D model returned an empty mesh")
        tensors.update(image=tensor_info(image), condition=tensor_info(cond), latent=tensor_info(latents),
                       decoder=tensor_info(features))
        totals = memory()
        if stages:
            for metric in ("peak_allocated_mib", "peak_reserved_mib", "inactive_split_peak_mib"):
                totals[metric] = max(item[metric] for item in stages.values())
        return meshes, {"wall_ms": total_ms, "stages": stages, "memory": totals, "tensors": tensors,
                        "settings": asdict(settings), "dtype": self.dtype, "variant": self.variant}


def save_mesh(mesh, target):
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(mesh.export(file_type="glb"))
    return {"vertices": len(mesh.vertices), "faces": len(mesh.faces), "watertight": bool(mesh.is_watertight),
            "extent": mesh.extents.tolist(), "bytes": target.stat().st_size}


def load_image(path):
    with Image.open(path) as image:
        return image.convert("RGBA")
