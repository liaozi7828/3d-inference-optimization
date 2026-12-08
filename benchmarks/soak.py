"""Run a timed fixed-concurrency API soak and persist every response immediately."""

import argparse
import asyncio
import base64
import json
import math
import time
import uuid
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import aiohttp


async def run(args):
    args.output.mkdir(parents=True, exist_ok=False)
    image = base64.b64encode(args.image.read_bytes()).decode()
    log = args.output / "requests.jsonl"
    started = time.monotonic()
    deadline = started + args.seconds
    rows = []
    timeout = aiohttp.ClientTimeout(total=90)
    async with aiohttp.ClientSession(timeout=timeout) as session:
        async def request(lane):
            while time.monotonic() < deadline:
                began = time.monotonic()
                try:
                    async with session.post(args.url + "/generate", json={"image_base64": image, "seed": 42,
                                            "priority": "online" if lane == 0 else "bulk", "queue_timeout_s": 30}) as r:
                        data = await r.json()
                        status = r.status
                except (aiohttp.ClientError, TimeoutError, ValueError) as error:
                    data, status = {"error": str(error)}, 0
                row = {"elapsed_s": round(time.monotonic() - started, 3), "status": status,
                       "latency_ms": round((time.monotonic() - began) * 1000, 2), "lane": lane, **data}
                rows.append(row)
                with log.open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(row) + "\n")
                if data.get("asset") and args.delete_service_assets:
                    # Benchmark-generated objects only. No deletion endpoint is exposed.
                    asset = Path(data["asset"]).name
                    if asset == f'{data["id"]}.glb' and asset == f'{uuid.UUID(data["id"])}.glb':
                        (Path("runs/service-assets") / asset).unlink(missing_ok=True)

        async def scrape():
            while time.monotonic() < deadline:
                try:
                    async with session.get(args.url + "/metrics") as response:
                        metrics = await response.text()
                        relevant = [s for s in metrics.splitlines() if s.startswith(("mesh_jobs_total", "mesh_queue_pending",
                                                                                      "mesh_peak_allocated_mib"))]
                except (aiohttp.ClientError, TimeoutError) as error:
                    relevant = [str(error)]
                with (args.output / "metrics.jsonl").open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps({"elapsed_s": round(time.monotonic() - started, 2), "metrics": relevant}) + "\n")
                await asyncio.sleep(max(0, min(30, deadline - time.monotonic())))

        (args.output / "start.json").write_text(json.dumps({"started_at": datetime.now(timezone.utc).isoformat(),
                                                             "seconds": args.seconds, "concurrency": args.concurrency}, indent=2))
        await asyncio.gather(scrape(), *(request(lane) for lane in range(args.concurrency)))
    elapsed = time.monotonic() - started
    success = [row for row in rows if row["status"] == 200]
    latencies = sorted(row["latency_ms"] for row in success)
    memory = [row["peak_mib"] for row in success]
    result = {"elapsed_s": round(elapsed, 3), "planned_s": args.seconds, "concurrency": args.concurrency,
              "requests": len(rows), "statuses": dict(Counter(row["status"] for row in rows)),
              "errors": dict(Counter(row.get("detail", row.get("error", "unknown")) for row in rows if row["status"] != 200)),
              "success_per_s": round(len(success) / elapsed, 3),
              "p50_ms": latencies[math.ceil(len(latencies) * .5) - 1] if latencies else None,
              "p95_ms": latencies[math.ceil(len(latencies) * .95) - 1] if latencies else None,
              "batch_by_request": dict(Counter(row["batch"] for row in success)),
              "peak_mib_range": [min(memory), max(memory)] if memory else None}
    (args.output / "result.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:18200")
    parser.add_argument("--image", type=Path, default=Path("assets/reference.png"))
    parser.add_argument("--seconds", type=int, default=3600)
    parser.add_argument("--concurrency", type=int, default=2)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--delete-service-assets", action="store_true")
    args = parser.parse_args()
    if min(args.seconds, args.concurrency) <= 0:
        parser.error("seconds and concurrency must be positive")
    asyncio.run(run(args))
