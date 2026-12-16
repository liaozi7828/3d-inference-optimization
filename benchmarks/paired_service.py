"""Compare queue policies in the same running HTTP service and GPU worker."""

import argparse
import asyncio
import base64
import json
import os
import statistics
import subprocess
import time
from collections import Counter
from dataclasses import replace
from pathlib import Path

import aiohttp
import numpy as np
import uvicorn


def check_gpu():
    result = subprocess.run(
        ["/usr/lib/wsl/lib/nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, check=True,
    )
    others = [pid for pid in result.stdout.splitlines() if pid.strip().isdigit()
              and int(pid) != os.getpid()]
    if others:
        raise RuntimeError(f"Unexpected GPU compute processes: {others}")


async def run(args):
    args.output.mkdir(parents=True, exist_ok=True)
    os.environ["MODEL_VARIANT"] = args.variant
    os.environ["MAX_BATCH_SIZE"] = "1"
    os.environ["MESH_OUTPUT"] = str(args.output / "assets")
    from serving.api import app

    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=args.port,
                                          log_level="warning", access_log=False))
    task = asyncio.create_task(server.serve())
    url = f"http://127.0.0.1:{args.port}"
    image = base64.b64encode(Path("assets/reference.png").read_bytes()).decode()
    payload = {"image_base64": image, "steps": 6, "resolution": 64, "queue_timeout_s": 30}
    results = []
    policies = {"legacy": (args.legacy_batch, False, False), "immediate": (1, True, True)}
    try:
        while not server.started:
            if task.done():
                await task
                raise RuntimeError("Service exited before readiness")
            await asyncio.sleep(.1)
        scheduler = app.state.scheduler
        budget = scheduler.budget
        if args.exclusive_gpu:
            check_gpu()
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=90)) as client:
            async def send(index):
                start = time.perf_counter()
                async with client.post(url + "/generate", json={
                    **payload, "seed": 42 + index, "priority": "online" if index % 2 == 0 else "bulk"
                }) as response:
                    data = await response.json()
                    return {"status": response.status, "latency_ms": (time.perf_counter() - start) * 1000,
                            "index": index, **data}

            async def burst(level):
                started = time.perf_counter()
                rows = await asyncio.gather(*(send(index) for index in range(level)))
                return rows, time.perf_counter() - started

            # Verify readiness, prewarm and validate a real asset download.
            first, _ = await burst(1)
            if first[0]["status"] != 200:
                raise RuntimeError(f"warmup failed: {first}")
            async with client.get(url + first[0]["asset"]) as response:
                assert response.status == 200 and (await response.read())[:4] == b"glTF"
            for level in args.concurrency:
                for repeat in range(args.rounds):
                    order = list(policies) if repeat % 2 == 0 else list(reversed(policies))
                    for name in order:
                        assert not scheduler.pending
                        maximum, immediate, overlap_export = policies[name]
                        scheduler.budget = replace(budget, max_batch=maximum)
                        scheduler.immediate = immediate
                        app.state.worker.overlap_export = overlap_export
                        if args.exclusive_gpu:
                            check_gpu()
                        rows, elapsed = await burst(level)
                        if args.exclusive_gpu:
                            check_gpu()
                        good = [row for row in rows if row["status"] == 200]
                        cell = {"policy": name, "concurrency": level, "round": repeat,
                                "seconds": elapsed, "goodput": len(good) / elapsed,
                                "statuses": dict(Counter(row["status"] for row in rows)),
                                "batches": dict(Counter(row["batch"] for row in good)),
                                "rows": rows}
                        results.append(cell)
                        (args.output / "rows.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
                        print(name, level, repeat, round(cell["goodput"], 3), cell["batches"], flush=True)
                        if len(good) != len(rows):
                            raise RuntimeError(f"Benchmark request failure: {cell['statuses']}")
            async with client.get(url + "/metrics") as response:
                (args.output / "metrics.txt").write_text(await response.text(), encoding="utf-8")
        summary = []
        for level in args.concurrency:
            group = [cell for cell in results if cell["concurrency"] == level]
            arms = {}
            for name in policies:
                cells = [cell for cell in group if cell["policy"] == name]
                rows = [row for cell in cells for row in cell["rows"] if row["status"] == 200]
                arms[name] = {"goodput": statistics.median(cell["goodput"] for cell in cells),
                              "p50_ms": float(np.percentile([r["latency_ms"] for r in rows], 50)),
                              "p95_ms": float(np.percentile([r["latency_ms"] for r in rows], 95)),
                              "queue_p50_ms": float(np.percentile([r["queue_ms"] for r in rows], 50)),
                              "export_p50_ms": float(np.percentile([r["export_ms"] for r in rows], 50)),
                              "success": len(rows), "total": sum(len(cell["rows"]) for cell in cells)}
            immediate = [c["goodput"] for c in group if c["policy"] == "immediate"]
            legacy = [c["goodput"] for c in group if c["policy"] == "legacy"]
            summary.append({"concurrency": level, **arms,
                            "paired_goodput_ratios": [a / b for a, b in zip(immediate, legacy)]})
        (args.output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(json.dumps(summary, indent=2))
    finally:
        server.should_exit = True
        await task


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", default="baseline")
    parser.add_argument("--legacy-batch", type=int, default=2)
    parser.add_argument("--concurrency", nargs="+", type=int, default=[1, 2, 4])
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--port", type=int, default=18201)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--exclusive-gpu", action="store_true", help="Check WSL NVML for other GPU PIDs")
    args = parser.parse_args()
    if args.rounds < 2 or args.legacy_batch < 1 or any(level < 1 for level in args.concurrency):
        parser.error("Use positive concurrency/batch and at least two rounds")
    if args.variant.startswith("trt") and args.legacy_batch != 1:
        parser.error("The resident TensorRT engine requires Batch 1")
    asyncio.run(run(args))
