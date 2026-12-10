# Batch scaling and the scheduling question

Question this file answers: *two samples in one batch looked like a 2x win per
sample, so how much of the pipeline can a scheduler actually recover?*

The short answer: **almost none of it, and the earlier 2x number does not
survive a controlled measurement.** Two samples cost two samples' worth of GPU
work; the only per-batch fixed costs are image preprocessing (~12 ms) and the
Python dispatch around the stages (~1 ms). That is 1% of a 1.5 s request, not
50%.

## Protocol

`profiling/batch_scaling.py`, one process, one image, `steps=6`,
`resolution=64`, `chunks=4096`, fp16:

* one warm-up call at the largest batch first, so engine build, cuBLAS
  heuristics, Triton autotune and allocator growth do not land in a measured
  cell;
* rounds alternate the batch order (`1,2` then `2,1`) and each cell is the
  median over rounds;
* every row records the outer wall time *and* the pipeline's own `wall_ms`,
  and they must agree within 5 ms or the row is suspect;
* stage timings come from a separate `inspect=True` pass, because `stage()`
  synchronises around every stage and would inflate the timed cells.

## Measured: batching does not amortise

`variant=baseline`, 2 rounds:

| batch | wall (ms) | per sample (ms) |
|---|---|---|
| 1 | 1546.2 | 1546.2 |
| 2 | 3134.0 | 1567.0 |

Solving `T(n) = F + n*S` from the two cells: `S = 1587.8 ms`,
**`F = -41.7 ms`**. A negative fixed cost is not physical; it means `F` is
indistinguishable from zero inside run-to-run noise. Two samples cost two
single-sample runs, plus 1.3% for the privilege.

The per-stage pass says the same thing stage by stage (`inspect=True`, so the
absolute values carry sync overhead; the ratios are what matter):

| stage | batch 1 (ms) | batch 2 (ms) | ratio | per sample saved |
|---|---|---|---|---|
| preprocess | 9.73 | 16.20 | **1.66x** | 1.6 ms |
| DINOv2 encoder | 161.12 | 344.27 | 2.14x | -11.0 ms |
| DiT, 6 steps | 990.69 | 2064.92 | 2.08x | -41.8 ms |
| Shape VAE | 12.79 | 24.45 | 1.91x | 0.6 ms |
| field decode + MC | 352.52 | 722.72 | 2.05x | -8.8 ms |
| **sum of stages** | **1526.9** | **3172.6** | **2.08x** | **-59.4 ms** |

Preprocessing is the only stage under 2x, and it is 0.6% of the request. Every
GPU stage is 1.9-2.1x: they are compute-bound, so a second sample is a second
sample's arithmetic, not a free rider.

Where the earlier "439 ms per sample at batch 2" came from: that run measured
batch 1 first and batch 2 second, in one process, without a warm-up at the
larger batch. The first cell paid the one-time cost (engine build / autotune /
allocator growth) and the second did not. This is the same trap that was
already documented for the ITL curve in the LLM project: in an A/B, whoever
runs first pays.

## Why the pipeline cannot amortise: every stage is per-sample compute

Per request, `variant=baseline`, 1546 ms, batch 1:

| stage | who runs it | ms | share | scales with samples? |
|---|---|---|---|---|
| preprocess (recenter, resize, normalise, H2D) | CPU + one copy | 9.7 | 0.6% | **per batch**, the only sublinear stage |
| DINOv2 image encoder | GPU | 161.1 | 10.4% | per sample (compute) |
| DiT, 6 steps | GPU | 990.7 | 64.1% | per sample (compute) |
| Shape VAE | GPU | 12.8 | 0.8% | per sample |
| volume decode + marching cubes | GPU + CPU loop | 352.5 | 22.8% | per sample |
| (missing from the sum) export GLB | CPU | ~20 | 1.3% | per sample |

The DiT does 17.88 TFLOP in 990.7 ms, i.e. **18.0 TFLOP/s**, against a measured
fp16 matmul peak of 26.4 TFLOP/s (`reports/gpu-ceiling.md`) — 68%. At batch 2
the same stage does 35.76 TFLOP in 2064.9 ms, i.e. **17.3 TFLOP/s**: doubling
the rows does not raise efficiency, it lowers it by 4%. The kernel is bound by
something that scales with rows (memory traffic per row, or a tile shape that
does not grow), so a second sample is a second sample's cost.

Nothing a scheduler does changes that. The only per-batch items are the 9.7 ms
of preprocessing and the Python dispatch around stages (~1 ms); together they
are under 1% of the request, which is exactly the size of the
`F = -41.7 ms` we measured — i.e. noise.

## A real defect this exposed

`variant=trtband` cannot even run batch 2: the DINOv2 engine is built for the
exact CFG batch it saw first, so the second sample raises

```
RuntimeError: output with shape [1, 3, 518, 518] doesn't match the broadcast
shape [2, 3, 518, 518]
  models/encoder_engine.py:219, self.tensors["pixel_values"].copy_(pixels)
```

The same is true of the DiT engine (its sample axis is `2 * batch` because of
CFG) and the banded field decoder. **Static-batch engines silently cap the
serving batch at whatever the first call used**, and the pipeline's fallback
path hides it by quietly running eager kernels. Any batching policy is dead on
arrival until the engines are built with a profile `min=1, max=2*batch`.

That is the first item to fix, and it is a correctness/architecture fix, not a
scheduling trick.

## What a scheduling policy should therefore do

Given `T(n) = F + n*S` with `F ~= 0` and `S` dominated by per-sample GPU
compute, the scheduler cannot buy throughput. What it *can* buy:

1. **Latency isolation.** The GPU is busy 96.6% of a single request
   (`profiling/stage_gpu_busy.py`), so at concurrency the queue — not the
   kernel — is what a client waits on. Admission control plus a deadline per
   job is the whole game: `429` when the queue is full, `504` when the
   deadline would be missed, and a priority rank so bulk work never blocks
   online work (already implemented in `inference/scheduler.py`).
2. **Batch formation that uses the measured model, not a fixed wait.** The
   current `take()` sleeps a fixed 15 ms and then groups by `(steps,
   resolution)`. A model-based version dispatches as soon as
   `now + T(n) > deadline_oldest`, with `T(n)` fitted from this file's
   protocol: it only waits when the wait cannot break a deadline.
3. **Overlap the per-batch CPU work with the GPU.** Preprocessing of batch
   *n+1* and GLB export of batch *n* can run on a second thread while the GPU
   works on batch *n*. Ceiling: the 2-4% of wall time that is currently
   CPU-only.
4. **Do not batch what is already saturated.** If `T(n) = n*S` holds for the
   DiT-heavy variant too, batching only adds queueing delay to the tail. The
   scheduler should prefer *not* to hold a request for 15 ms hoping for a
   partner when it knows `F` is negligible.

Expected gain from all four: a few percent of latency and a tighter p99 under
load, plus correctness (batch 2 actually works with engines). Throughput on one
GPU is set by `1/S`, i.e. by the kernels and by precision — FP8 is the lever,
and it costs mesh closure (see `reports/engine_paths.md`).

## Reproduce

```bash
bash run.sh trt profiling.batch_scaling --variant baseline --sizes 1,2 --rounds 2
bash run.sh trt profiling.batch_scaling --variant trtband  --sizes 1,2 --rounds 2  # blocked by the engine batch bug
```
