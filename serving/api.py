import asyncio
import base64
import binascii
import io
import os
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager, suppress
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, Response
from PIL import Image, UnidentifiedImageError
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
import torch

from inference.memory_manager import MemoryBudget
from inference.scheduler import Job, QueueDeadline, QueueFull, Scheduler
from inference.worker import Worker
from serving.metrics import JOBS, LATENCY, PENDING
from serving.schemas import GenerateRequest


OUTPUT = Path(os.environ.get("MESH_OUTPUT", "runs/service-assets"))


@asynccontextmanager
async def lifespan(app):
    variant = os.environ.get("MODEL_VARIANT", "baseline")
    max_batch = int(os.environ.get("MAX_BATCH_SIZE", "1"))
    if max_batch < 1:
        raise ValueError("MAX_BATCH_SIZE must be positive")
    if variant.startswith("trt") and max_batch != 1:
        raise ValueError("TensorRT serving requires MAX_BATCH_SIZE=1 for its resident static engine")
    wait_ms = float(os.environ.get("BATCH_WAIT_MS", "15"))
    if not 0 <= wait_ms <= 1000:
        raise ValueError("BATCH_WAIT_MS must be between 0 and 1000")
    budget = MemoryBudget(limit_mib=int(os.environ.get("GPU_BUDGET_MIB", "5600")), max_batch=max_batch)
    app.state.scheduler = Scheduler(budget, limit=int(os.environ.get("QUEUE_LIMIT", "8")), wait_s=wait_ms / 1000)
    loop = asyncio.get_running_loop()
    with ThreadPoolExecutor(max_workers=1) as executor:
        worker = await loop.run_in_executor(executor, Worker, variant, OUTPUT)
        app.state.worker = worker
        task = asyncio.create_task(worker.run(app.state.scheduler, executor))
        try:
            yield
        finally:
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task


app = FastAPI(title="Image to 3D GLB", lifespan=lifespan)


def decode_image(value):
    try:
        data = base64.b64decode(value, validate=True)
        with Image.open(io.BytesIO(data), formats=("PNG", "JPEG", "WEBP")) as image:
            if max(image.size) > 2048 or min(image.size) < 16:
                raise ValueError("Image dimensions outside 16–2048")
            return image.convert("RGBA")
    except (ValueError, binascii.Error, UnidentifiedImageError, OSError, Image.DecompressionBombError) as error:
        raise HTTPException(422, "Provide a valid PNG, JPEG or WebP image of 16–2048 pixels per side") from error


@app.get("/healthz")
def health():
    return {"ready": True}


@app.get("/metrics")
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.get("/assets/{asset_id}.glb")
def asset(asset_id: uuid.UUID):
    path = OUTPUT / f"{asset_id}.glb"
    if not path.is_file():
        raise HTTPException(404, "Asset not found")
    return FileResponse(path, media_type="model/gltf-binary")


@app.post("/generate")
async def generate(body: GenerateRequest):
    loop = asyncio.get_running_loop()
    started = loop.time()
    image = await asyncio.to_thread(decode_image, body.image_base64)
    scheduler = app.state.scheduler
    request_id = str(uuid.uuid4())
    job = Job(request_id, image, body.seed, (body.steps, body.resolution), body.priority, loop.time(),
              loop.time() + body.queue_timeout_s, loop.create_future())
    outcome = "failed"
    timer = None
    try:
        scheduler.submit(job)
        PENDING.set(len(scheduler.pending))

        def expire():
            scheduler.expire(job)
            PENDING.set(len(scheduler.pending))

        timer = loop.call_at(job.expires, expire)
        result = await asyncio.wait_for(job.future, timeout=body.queue_timeout_s + 60)
        if result is None:
            outcome = "oom"
            raise HTTPException(503, "GPU out of memory after admission")
        outcome = "ok"
        return {"id": request_id, **result}
    except QueueFull as error:
        outcome = "queue_full"
        raise HTTPException(429, "Queue is full", headers={"Retry-After": "1"}) from error
    except QueueDeadline as error:
        outcome = "queue_timeout"
        raise HTTPException(504, "Queue deadline exceeded") from error
    except asyncio.TimeoutError as error:
        outcome = "request_timeout"
        raise HTTPException(504, "Execution deadline exceeded") from error
    except torch.OutOfMemoryError as error:
        outcome = "oom"
        raise HTTPException(503, "GPU out of memory after admission") from error
    except ValueError as error:
        raise HTTPException(422, str(error)) from error
    except asyncio.CancelledError:
        outcome = "cancelled"
        scheduler.expire(job)
        PENDING.set(len(scheduler.pending))
        raise
    finally:
        if timer:
            timer.cancel()
        JOBS.labels(outcome, body.priority).inc()
        LATENCY.labels(body.priority).observe(loop.time() - started)
