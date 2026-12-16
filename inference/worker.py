import asyncio
import time
from pathlib import Path

import torch

from inference.pipeline import Generator, Settings, load_image, save_mesh
from serving.metrics import BATCH, PENDING, QUEUE, VRAM


class Worker:
    def __init__(self, variant, output):
        self.generator = Generator("fp16", variant)
        self.output = Path(output)
        self.overlap_export = True
        if variant.startswith("trt"):
            # The serving admission policy pins the external batch to one.
            # The cached DiT engine owns its weights, so leave the fallback
            # PyTorch copy on the host to avoid duplicate GPU residency.
            self.generator.pipe.model.to("cpu")
            torch.cuda.empty_cache()
            image = load_image(Path(__file__).resolve().parents[1] / "assets/reference.png")
            self.generator.generate([image], [42], Settings())

    def generate(self, jobs):
        settings = Settings(steps=jobs[0].key[0], resolution=jobs[0].key[1])
        return self.generator.generate([job.image for job in jobs], [job.seed for job in jobs], settings)

    def infer(self, jobs):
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
        return results

    def persist(self, results):
        outputs = {}
        for group, result, retried in results:
            if result is None:
                outputs[group[0].id] = None
                continue
            meshes, data = result
            for job, mesh in zip(group, meshes, strict=True):
                started = time.perf_counter()
                temp = self.output / f"{job.id}.tmp"
                stats = save_mesh(mesh, temp)
                temp.replace(self.output / f"{job.id}.glb")
                outputs[job.id] = {"asset": f"/assets/{job.id}.glb", "mesh": stats,
                                   "batch": len(group), "retried": retried,
                                   "export_ms": round((time.perf_counter() - started) * 1000, 2),
                                   "gpu_ms": data["wall_ms"], "peak_mib": data["memory"]["peak_allocated_mib"]}
        return outputs

    def execute(self, jobs):
        return self.persist(self.infer(jobs))

    @staticmethod
    def complete(jobs, results, dispatched):
        for job in jobs:
            result = results[job.id]
            if result is not None:
                VRAM.set(result["peak_mib"])
                result["queue_ms"] = round((dispatched - job.arrived) * 1000, 2)
            if not job.future.done():
                job.future.set_result(result)

    @staticmethod
    def fail(jobs, error):
        for job in jobs:
            if not job.future.done():
                job.future.set_exception(error)

    async def export_batch(self, jobs, inferred, dispatched):
        try:
            results = await asyncio.to_thread(self.persist, inferred)
            self.complete(jobs, results, dispatched)
        except Exception as error:
            self.fail(jobs, error)

    async def run(self, scheduler, executor):
        loop = asyncio.get_running_loop()
        exporting = None
        try:
            while True:
                jobs = await scheduler.take()
                PENDING.set(len(scheduler.pending))
                BATCH.observe(len(jobs))
                now = loop.time()
                for job in jobs:
                    QUEUE.labels(job.priority).observe(now - job.arrived)
                try:
                    if self.overlap_export:
                        inferred = await loop.run_in_executor(executor, self.infer, jobs)
                        # At most one export batch plus one GPU batch are in
                        # flight. Slow storage applies backpressure here.
                        if exporting is not None:
                            await exporting
                        exporting = asyncio.create_task(self.export_batch(jobs, inferred, now))
                    else:
                        results = await loop.run_in_executor(executor, self.execute, jobs)
                        self.complete(jobs, results, now)
                except Exception as error:
                    self.fail(jobs, error)
        finally:
            if exporting is not None:
                await exporting
