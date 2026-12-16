"""Same-process inference profiling and batch capacity on one GPU."""

import argparse
import gc
import hashlib
import json
import math
import os
import shutil
import statistics
import subprocess
import threading
import time
import traceback
import uuid
from pathlib import Path

import torch

from benchmarks.quality import quality
from inference.pipeline import Settings, load_image
from profiling.hot_stages import profile_hot_stages
from profiling.paired_bench import Harness


MIB = 2 ** 20


class GPUInUse(Exception):
    pass


class DeviceSamples:
    def __enter__(self):
        self.rows = []
        fields = "memory.used,utilization.gpu,utilization.memory,clocks.sm,temperature.gpu"
        self.smi = shutil.which("nvidia-smi") or "/usr/lib/wsl/lib/nvidia-smi"
        self.check_exclusive()
        self.proc = subprocess.Popen(
            [self.smi, f"--query-gpu={fields}", "--format=csv,noheader,nounits", "-lms", "200"],
            stdout=subprocess.PIPE, text=True,
        )
        self.reader = threading.Thread(target=self.read, daemon=True)
        self.reader.start()
        return self

    def check_exclusive(self):
        result = subprocess.run([self.smi, "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
                                check=True, capture_output=True, text=True, timeout=10)
        others = [int(pid) for line in result.stdout.splitlines()
                  if (pid := line.strip()).isdigit() and int(pid) != os.getpid()]
        if others:
            raise GPUInUse(f"GPU also used by PID(s) {others}")

    def read(self):
        for line in self.proc.stdout:
            try:
                values = [int(value.strip()) for value in line.split(",")]
            except ValueError:
                continue
            if len(values) == 5:
                self.rows.append((time.perf_counter(), *values))

    def summary(self, started, finished):
        samples = [row[1:] for row in self.rows if started <= row[0] <= finished]
        return {"samples": len(samples), "device_used_max_mib": max(row[0] for row in samples),
                "gpu_active_median_pct": statistics.median(row[1] for row in samples),
                "memory_active_median_pct": statistics.median(row[2] for row in samples),
                "sm_clock_median_mhz": statistics.median(row[3] for row in samples),
                "temperature_max_c": max(row[4] for row in samples)} if samples else {"samples": 0}

    def __exit__(self, *exc):
        self.proc.terminate()
        self.reader.join()
        self.proc.wait()
        self.proc.stdout.close()


class Experiment:
    def __init__(self, args, monitor):
        self.args, self.monitor = args, monitor
        self.image = load_image(args.image)
        self.settings = Settings()
        self.harness = Harness("fp16")
        self.generator = self.harness.generator
        self.result = {
            "run_id": str(uuid.uuid4()), "pid": os.getpid(), "gpu": torch.cuda.get_device_name(),
            "device_total_mib": torch.cuda.mem_get_info()[1] // MIB,
            "torch": str(torch.__version__), "cuda": torch.version.cuda,
            "image_sha256": hashlib.sha256(args.image.read_bytes()).hexdigest(),
            "settings": vars(self.settings), "seed_start": 42, "rows": [],
        }

    def save(self):
        path = self.args.output / "capacity.json"
        temp = path.with_suffix(".tmp")
        temp.write_text(json.dumps(self.result, indent=2), encoding="utf-8")
        temp.replace(path)

    def generate(self, batch, *, inspect=False):
        return self.generator.generate([self.image] * batch, list(range(42, 42 + batch)),
                                       self.settings, inspect=inspect)

    def measured(self, arm, batch, round_index, *, collect_mesh=False):
        self.monitor.check_exclusive()
        torch.cuda.synchronize()
        before = torch.cuda.mem_get_info()[0]
        start = time.perf_counter()
        meshes, data = self.generate(batch)
        finished = time.perf_counter()
        self.monitor.check_exclusive()
        # Read after generation; includes workspace and engine residency as
        # seen by CUDA. Torch allocator counters cover PyTorch blocks only.
        after = torch.cuda.mem_get_info()[0]
        elapsed = (finished - start) * 1000
        row = {"arm": arm, "batch": batch, "round": round_index, "wall_ms": elapsed,
               "assets_per_s": batch * 1000 / elapsed, "memory": data["memory"],
               "cuda_free_before_mib": before // MIB, "cuda_free_after_mib": after // MIB,
               "telemetry": self.monitor.summary(start, finished),
               "watertight": sum(bool(mesh.is_watertight) for mesh in meshes)}
        if collect_mesh:
            for index, mesh in enumerate(meshes):
                path = self.args.output / f"{arm}-b{batch}-seed{42 + index}.glb"
                path.write_bytes(mesh.export(file_type="glb"))
        self.result["rows"].append(row)
        self.save()
        peak = data["memory"]["peak_allocated_mib"]
        print(f"{arm:8} b={batch:2} round={round_index:2} {elapsed:8.1f} ms "
              f"{row['assets_per_s']:5.3f} assets/s torch_peak={peak:.0f} "
              f"device_peak={row['telemetry'].get('device_used_max_mib')}", flush=True)
        return row

    def failure(self, arm, batch, phase, error):
        row = {"arm": arm, "batch": batch, "phase": phase, "type": type(error).__name__,
               "error": str(error), "traceback": traceback.format_exc()}
        self.result.setdefault("failures", []).append(row)
        self.save()
        print(f"{arm} b={batch} {phase} {row['type']}: {error}", flush=True)

    def sweep(self):
        sizes = []
        for batch in self.args.sizes:
            print(f"baseline b={batch} qualification", flush=True)
            gc.collect()
            torch.cuda.empty_cache()
            try:
                row = self.measured("baseline", batch, -1)
            except (RuntimeError, ValueError) as error:
                self.failure("baseline", batch, "qualification", error)
                break
            sizes.append(batch)
            # Under WDDM, demand beyond physical VRAM can page to system RAM.
            # A sharp collapse near full VRAM is a useful capacity endpoint.
            telemetry = row["telemetry"]
            full = telemetry.get("device_used_max_mib", 0) >= .94 * self.result["device_total_mib"]
            prior = [item["assets_per_s"] for item in self.result["rows"] if item["round"] == -1]
            if batch > sizes[0] and full and row["assets_per_s"] < .60 * max(prior):
                self.result["pressure_stop_batch"] = batch
                self.save()
                sizes.pop()
                break
        for rnd in range(self.args.rounds):
            order = sizes if rnd % 2 == 0 else list(reversed(sizes))
            for batch in order:
                torch.cuda.empty_cache()
                try:
                    self.measured("baseline", batch, rnd)
                except (RuntimeError, ValueError) as error:
                    self.failure("baseline", batch, f"round {rnd}", error)
                    sizes = [size for size in sizes if size != batch]

    def _stage_counts(self):
        pipe = self.generator.pipe
        return {name: (getattr(module, "engine_calls", 0), getattr(module, "calls", 0)) for name, module in (
            ("dit", self.generator.denoiser), ("encoder", pipe.conditioner), ("field", pipe.vae.geo_decoder))}

    def pair(self, arm, batch):
        pair_rows = []
        for rnd in range(self.args.rounds):
            rows = {}
            order = ("baseline", arm) if rnd % 2 == 0 else (arm, "baseline")
            for name in order:
                print(f"pair {arm} b={batch} round={rnd} warming {name}", flush=True)
                try:
                    self.harness.use(name)
                    self.generate(batch)
                    if rnd == 0:
                        _, stats = self.generate(batch, inspect=True)
                        self.result.setdefault("paired_stages", {}).setdefault(f"{arm}-b{batch}", {})[name] = (
                            stats["stages"]
                        )
                    before = self._stage_counts()
                    row = self.measured(name, batch, rnd, collect_mesh=rnd == 0)
                    after = self._stage_counts()
                    row["experiment"] = arm
                    row["engine_calls"] = {key: tuple(y - x for x, y in zip(before[key], after[key]))
                                           for key in before}
                    if name.startswith("trt"):
                        expected = self.settings.steps
                        if row["engine_calls"]["dit"][0] != expected:
                            raise RuntimeError("TensorRT DiT did not run for every diffusion step")
                        if name in {"trtfull", "trtband"} and (not row["engine_calls"]["encoder"][0]
                                                              or not row["engine_calls"]["field"][0]):
                            raise RuntimeError("Missing TensorRT encoder or field execution")
                    rows[name] = row
                    self.save()
                except (RuntimeError, ValueError) as error:
                    self.failure(name, batch, f"{arm} pair", error)
                    return False
                finally:
                    self.harness.release()
            pair_rows.append(rows["baseline"]["wall_ms"] / rows[arm]["wall_ms"])
            self.result.setdefault("pairs", {})[f"{arm}-b{batch}"] = pair_rows
            self.save()
        self.result.setdefault("quality", {})[f"{arm}-b{batch}"] = [
            quality(self.args.output / f"baseline-b{batch}-seed{seed}.glb",
                    self.args.output / f"{arm}-b{batch}-seed{seed}.glb")
            for seed in range(42, 42 + batch)
        ]
        self.save()
        return True

    def probe_pressure(self, batch, timeout):
        """Run the risky batch after saving the paired results."""
        self.monitor.check_exclusive()
        torch.cuda.empty_cache()
        done = threading.Event()
        start = time.perf_counter()
        evidence = self.args.output / "pressure.json"

        def watchdog():
            if done.wait(timeout):
                return
            payload = {"batch": batch, "status": "timeout", "seconds": timeout,
                       "telemetry": self.monitor.summary(start, time.perf_counter())}
            evidence.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            print(f"pressure batch {batch} exceeded {timeout:g}s", flush=True)
            # CUDA work blocked by residency pressure cannot be cancelled
            # from Python. All comparison rows are already on disk.
            os._exit(124)

        print(f"baseline pressure probe b={batch}, timeout={timeout:g}s", flush=True)
        threading.Thread(target=watchdog, daemon=True).start()
        try:
            self.measured("baseline", batch, -1)
        except (RuntimeError, ValueError) as error:
            self.failure("baseline", batch, "pressure probe", error)
        finally:
            done.set()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--image", type=Path, default=Path("assets/reference.png"))
    parser.add_argument("--sizes", type=int, nargs="+", default=(1, 2, 4, 8))
    parser.add_argument("--trt-sizes", type=int, nargs="*", default=(1, 2))
    parser.add_argument("--pressure-batch", type=int)
    parser.add_argument("--pressure-timeout", type=float, default=90)
    parser.add_argument("--rounds", type=int, default=3)
    args = parser.parse_args()
    if args.rounds < 2 or any(size < 1 for size in (*args.sizes, *args.trt_sizes)):
        parser.error("Use at least two rounds and positive batch sizes")
    if args.pressure_batch is not None and (args.pressure_batch < 1
                                           or not math.isfinite(args.pressure_timeout)
                                           or args.pressure_timeout <= 0):
        parser.error("Pressure batch size and timeout must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    print(f"Loading FP16 model, pid {os.getpid()}", flush=True)
    try:
        with DeviceSamples() as monitor:
            experiment = Experiment(args, monitor)
            experiment.generate(1)
            experiment.result["profile"] = profile_hot_stages(
                experiment.generator, experiment.image, experiment.settings, args.output)
            monitor.check_exclusive()
            experiment.save()
            experiment.pair("graph", 1)
            if args.trt_sizes:
                experiment.pair("trtfull", 1)
            for batch in args.trt_sizes:
                if not experiment.pair("trtband", batch):
                    if batch > 1:
                        experiment.pair("trt", batch)
                    break
            experiment.sweep()
            if args.pressure_batch is not None:
                experiment.probe_pressure(args.pressure_batch, args.pressure_timeout)
    except GPUInUse as error:
        (args.output / "contaminated.txt").write_text(str(error) + "\n", encoding="utf-8")
        raise SystemExit(75) from error


if __name__ == "__main__":
    main()
