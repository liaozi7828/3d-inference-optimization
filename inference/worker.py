import asyncio
import time
from pathlib import Path

import torch

from inference.pipeline import Generator, Settings, save_mesh
from serving.metrics import BATCH, PENDING, QUEUE, VRAM


class Worker:
    def __init__(self, variant, output):
        self.generator = Generator("fp16", variant)
        self.output = Path(output)

    def generate(self, jobs):
        settings = Settings(steps=jobs[0].key[0], resolution=jobs[0].key[1])
        return self.generator.generate([job.image for job in jobs], [job.seed for job in jobs], settings)

    def execute(self, jobs):
        try:
            results = [(jobs, self.generate(jobs), False)]
        except torch.OutOfMemoryError:
            if len(jobs) == 1:
                torch.cuda.empty_cache()
                raise
            # A single split retry bounds OOM recovery. Release failed batch
            # temporaries after leaving this exception handler.
            results = []
        if not results:
            torch.cuda.empty_cache()
            for job in jobs:
                try:
                    results.append(([job], self.generate([job]), True))
                except torch.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    results.append(([job], None, True))
        outputs = {}
        for group, result, retried in results:
            if result is None:
                outputs[group[0].id] = None
                continue
            meshes, data = result
            for job, mesh in zip(group, meshes, strict=True):
                temp = self.output / f"{job.id}.tmp"
                stats = save_mesh(mesh, temp)
                temp.replace(self.output / f"{job.id}.glb")
                outputs[job.id] = {"asset": f"/assets/{job.id}.glb", "mesh": stats,
                                   "batch": len(group), "retried": retried,
                                   "gpu_ms": data["wall_ms"], "peak_mib": data["memory"]["peak_allocated_mib"]}
        return outputs

    async def run(self, scheduler, executor):
        loop = asyncio.get_running_loop()
        while True:
            jobs = await scheduler.take()
            PENDING.set(len(scheduler.pending))
            BATCH.observe(len(jobs))
            now = loop.time()
            for job in jobs:
                QUEUE.labels(job.priority).observe(now - job.arrived)
            try:
                results = await loop.run_in_executor(executor, self.execute, jobs)
                for job in jobs:
                    result = results[job.id]
                    if result is not None:
                        VRAM.set(result["peak_mib"])
                        result["queue_ms"] = round((now - job.arrived) * 1000, 2)
                    if not job.future.done():
                        job.future.set_result(result)
            except Exception as exc:
                for job in jobs:
                    if not job.future.done():
                        job.future.set_exception(exc)
