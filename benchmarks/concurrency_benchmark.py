import argparse
import asyncio
import base64
import json
import time
from collections import Counter
from pathlib import Path

import aiohttp
import numpy as np
import yaml


async def main(args):
    args.output.mkdir(parents=True, exist_ok=True)
    payload = {"image_base64": base64.b64encode(args.image.read_bytes()).decode(),
               "steps": args.steps, "seed": 42, "resolution": 64}
    summary = []
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=150)) as session:
        async def fetch(route):
            async with session.get(args.url + route) as response:
                response.raise_for_status()
                return await response.read()

        async def send(priority, timeout):
            start = time.perf_counter()
            async with session.post(args.url + "/generate", json={**payload, "priority": priority,
                                                                  "queue_timeout_s": timeout}) as response:
                content = await response.json()
                return {"status": response.status, "priority": priority,
                        "ms": round((time.perf_counter() - start) * 1000, 2), **content}

        first = await send("online", 30)
        if first["status"] != 200:
            raise RuntimeError(f"Service warm-up failed: {first}")
        artifact = await fetch(first["asset"])
        if artifact[:4] != b"glTF":
            raise ValueError("API returned an invalid GLB header")
        (args.output / "api-mesh.glb").write_bytes(artifact)
        for level in args.concurrency:
            started = time.perf_counter()
            rows = []
            for _ in range(args.repeats):
                rows += await asyncio.gather(*(send("online" if i % 2 == 0 else "bulk", 30) for i in range(level)))
            elapsed = time.perf_counter() - started
            good = [item for item in rows if item["status"] == 200]
            summary.append({"concurrency": level, "scheduled": len(rows), "goodput_per_s": round(len(good) / elapsed, 3),
                            "statuses": dict(Counter(item["status"] for item in rows)),
                            "p50_ms": round(float(np.percentile([item["ms"] for item in good], 50)), 2) if good else None,
                            "p95_ms": round(float(np.percentile([item["ms"] for item in good], 95)), 2) if good else None,
                            "actual_batches": dict(Counter(item["batch"] for item in good)),
                            "peak_allocated_mib": max((item["peak_mib"] for item in good), default=None), "rows": rows})
        burst = await asyncio.gather(*(send("bulk", .1) for _ in range(14)))
        recovery = await send("online", 30)
        if recovery["status"] != 200 or not any(item["status"] in (429, 504) for item in burst):
            raise RuntimeError("Overload/recovery acceptance failed")
        (args.output / "prometheus.txt").write_bytes(await fetch("/metrics"))
        report = {"results": summary, "overload": burst, "recovery": recovery}
        if args.soak_seconds > 0:
            started = time.perf_counter()
            samples = []
            while time.perf_counter() - started < args.soak_seconds:
                samples.extend(await asyncio.gather(send("online", 30), send("bulk", 30)))
            report["soak"] = {"elapsed_s": round(time.perf_counter() - started, 2), "samples": samples,
                              "statuses": dict(Counter(item["status"] for item in samples))}
        (args.output / "result.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps([{k: v for k, v in item.items() if k != "rows"} for item in summary], indent=2))
        print("overload", dict(Counter(item["status"] for item in burst)), "recovery", recovery["status"])


if __name__ == "__main__":
    config = yaml.safe_load(Path("configs/benchmark.yaml").read_text())
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:18200")
    parser.add_argument("--image", type=Path, default=Path("assets/reference.png"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=6)
    parser.add_argument("--concurrency", nargs="+", type=int, default=config["concurrency"])
    parser.add_argument("--repeats", type=int, default=config["repeats"])
    parser.add_argument("--soak-seconds", type=float, default=0)
    asyncio.run(main(parser.parse_args()))
