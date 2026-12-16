# 3D 大模型高性能推理系统与算子优化

在 VS Code 的 WSL Ubuntu 工作区运行。实测对象为 Hunyuan3D-2mini 图生几何模型。原始输入、随机种子、扩散步数、网格分辨率和上游版本均固定。生成结果是无纹理 GLB。对照 TRELLIS / TRELLIS.2 的官方 16 / 24 GB 要求后，在 8 GB RTX 5060 Laptop 上选择了这个有官方轻量权重的模型。 [TRELLIS](https://github.com/microsoft/TRELLIS) · [TRELLIS.2](https://github.com/microsoft/TRELLIS.2) · [Hunyuan3D-2](https://github.com/Tencent-Hunyuan/Hunyuan3D-2)

## 运行真实模型

项目在本机已经准备好权重和容器。在新环境先运行 `bash bootstrap.sh` 和 `bash run.sh build`，权重下载约 3.8 GB。默认镜像使用 PyTorch CUDA 12.8 runtime，本机复用了已有 CUDA 12.8 PyTorch 底图，可通过 `BASE_IMAGE` 覆盖。`HF_ENDPOINT`、`PIP_INDEX_URL` 可配置下载端点。运行前保留足够的可用显存。WSL 通过 `/dev/dxg` 映射 GPU，原生 Linux 走 NVIDIA Container Toolkit。

```bash
bash run.sh benchmarks.inference_benchmark --output runs/baseline
bash run.sh profiling.pytorch_profiler --output runs/torch-profile
bash run.sh benchmarks.kernel_benchmark --output runs/kernels/results.csv
bash run.sh pytest -q
```

通过 VS Code `Tasks: Run Task` 可运行基线、算子基准、启动服务和下载 GLB。直接看已保存证据可从[基线报告](reports/baseline.md)、[算子报告](reports/kernel_optimization.md)、[引擎路径报告](reports/engine_paths.md)、[场解码器引擎报告](reports/volume_engine.md)、[服务报告](reports/final_benchmark.md)、[合批与调度](reports/cpu-scheduling.md)进入。

## 推理流程

```mermaid
flowchart LR
  A[RGBA 输入与前景裁剪] --> B[DINOv2 图像编码]
  B --> C[条件与无条件向量]
  Z[固定种子的初始噪声] --> D[DiT 与 Flow Matching 多步去噪]
  C --> D
  D --> E[Shape VAE 解码]
  E --> F[分块采样 3D 连续场]
  F --> G[Marching Cubes]
  G --> H[GLB]
```

`models/` 适配固定的官方模型和推理选项。`inference/pipeline.py` 记录阶段时延、张量形状和 PyTorch allocator 指标。主要尺寸与实测显存在基线报告。`profiling/` 包含 PyTorch trace、Nsight 采集入口以及 TOP 3 汇总脚本。

## 优化对照与质量

```bash
bash run.sh trt tools.build_engine             # 只建一次 TRT 引擎，56 秒，窗口外
bash run.sh benchmarks.inference_benchmark --variant triton --output runs/triton
bash run.sh benchmarks.inference_benchmark --variant graph --output runs/graph
bash run.sh benchmarks.inference_benchmark --variant reuse --output runs/reuse
bash run.sh trt benchmarks.inference_benchmark --variant trt --output runs/trt
bash run.sh benchmarks.inference_benchmark --variant compile --output runs/compile
bash run.sh benchmarks.paired_benchmark --output runs/paired
bash run.sh benchmarks.inference_benchmark --dtype bf16 --output runs/bf16
bash run.sh benchmarks.inference_benchmark --dtype fp32 --output runs/fp32
bash run.sh benchmarks.inference_benchmark --variant int8 --output runs/int8
bash run.sh benchmarks.quality runs/baseline/mesh-0.glb runs/bf16/mesh-0.glb \
  runs/graph/mesh-0.glb runs/trt/mesh-0.glb runs/int8/mesh-0.glb --output runs/quality.json
```

FP8 与多输入补测入口如下。`assets/validation` 内保存 3 张上游示例图，和原图组成 4 张图、2 个 seed 的验收集。

```bash
bash run.sh models.float8
bash run.sh benchmarks.multi_quality --output runs/multi-fp16
bash run.sh benchmarks.multi_quality --variant fp8 --output runs/multi-fp8 --reference runs/multi-fp16
```

`graph` 只捕获固定形状的 DiT 前向，输入复制到固定缓冲，图外做调度、网格提取与导出。其它 Batch 形状走 eager。`reuse` 复用最多两种分辨率的 GPU 查询坐标，并按块写入预分配结果。`kv` 进一步复用同一次生成的 VAE K/V 投影，交替基准用相同 GPU 常驻模型评估。量化实验只改 DiT 的投影权重，线性计算前反量化回模型 dtype。`trt` 与 `compile` 把 DiT 整段换掉：前者走 ONNX 加 TensorRT 引擎（强类型、静态 profile、`execute_async_v3`），后者走 inductor，两者形状不符时都回退 eager。`trtvol` 在 `trt` 的基础上再把场解码器（`vae.geo_decoder`，逐点 MLP）也换成引擎，隐变量每次生成只拷一次。`trtfull` 把编码器也换掉。`trtband` 在 `trtfull` 上再把场解码改成两级：先 33³ 粗网格拿全场的符号，再只在贴着表面的薄壳上跑全分辨率，未测点从最近粗值填充。质量脚本比较 GLB 几何，计算网格封闭性、表面距离与 F-score。报告记录比较口径和实际结果。

引擎与编译这两条路径的实测（跨运行，只当量级看）：端到端 1238.8 ms 降到 **897.0 ms（1.38 倍）** 与 1087.5 ms（1.14 倍），网格封闭性不变、F-score@2% 都是 1.0000。同项目里的子图 CUDA Graph 反而慢 2%——图只省启动，引擎还把算子边界重新切了一遍。详见[引擎路径报告](reports/engine_paths.md)。

两级场解码另算：在**同一份 latents** 下（`profiling/band_check.py`）场解码段 197.86 ms 降到 **90.04 ms（2.20 倍）**，端到端 871.93 ms 降到 **771.03 ms（1.13 倍）**，网格 F-score@2% 仍是 **1.0000**、对称表面距离 0.00533，274,625 个网格点里只有 512 个符号不同。这个比值只能在同一进程内交替测（`profiling/band_ab.py`）：这台机器跨运行漂移 20% 到 35%。

**把倍数钉死**（`profiling/paired_bench.py`，一个进程内两套 arm 逐轮配对相除）：DiT 引擎 **1.414 倍**、加场解码 `trtvol` **1.622 倍**、加 DINOv2 编码器 `trtfull` **1.760 倍**、再加两级场解码 `trtband` **2.039 倍**（每轮 2.012 / 2.039 / 2.053，基线 1446.8 ms 对 709.4 ms）；`torch.compile` 是 **1.149 倍**。前面那个 1238.8 → 897.0 ms（1.38 倍）是跨运行的，只当量级看。

DiT 之外的第二大头是场解码（`field_and_marching_cubes`，占 31%，其中 97% 是逐点 MLP、Marching Cubes 只占 1.8%）。把它也接进引擎之后：该段 **1.69 倍**（363 到 214 ms）、端到端 **1.16 倍**（1109 到 958 ms，跨运行；配对口径见上面的 1.622 倍），数值相对误差 0.053%、余弦 1.00000000，几何 F-score@2% 0.99935；代价是三个样本里有一个网格不再封闭（引擎 1e-3 量级数值差翻掉了临界格上的少数三角形）。详见[场解码器引擎报告](reports/volume_engine.md)。

**现在谁到了算力上限**：把 DINOv2 编码器也接进引擎（`models/encoder_engine.py`，该段 165.8 到 95.3 ms，1.74 倍，相对误差 0.51%、余弦 0.99998），三个阶段就能用同一把尺子量——算出来的 FLOPs 除以实测毫秒，再和这张卡 fp16 矩阵乘上限 **33.7 TFLOP/s** 比：**DiT 99.4%、场解码 94.7%、编码器 110%**（超过 100% 是 FLOP 计数按 padding 形状偏高）。也就是说**三个引擎都已经贴着算力上限，再往里加融合 kernel 不会更快**，剩下的只有"少算"：场解码的 65³ 网格里，真正挨着表面的壳只占 **13.6%（10 块 / 68 块）**，两级方案（33³ 粗网格 9 块 + 壳 10 块）能把这块计算量压到 **27.9%，3.58 倍**，折端到端 14% 到 16%。脚本 `profiling/roofline_check.py` 与 `profiling/field_band.py`，数字见[报告新增一节](reports/engine_paths.md)。

这个判断是量出来的，不是猜的：判据是「每次调用的平均 GPU 时间 ÷ 一次启动的 CPU 开销」。一次 DiT 前向发 **3973 个 ATen 调用**，一次启动 **11–15 µs**，CPU 侧合计 43–60 ms，只占一次生成 1484–1497 ms 的 **2.9–4.0%**——图把启动成本全压掉，上限也只有 1.03–1.04 倍；而 **13.5% 的调用比一次启动还便宜，合起来只占总时间的 0.07%**，省它们换不来任何东西。所以只有换内核（TensorRT 把 DiT 从 771.18 压到 410.43 ms，1.88 倍）才动得了这块。脚本见 `profiling/kernel_vs_launch.py`，口径与交叉验证见报告的「这条判据的量化」一节。

引擎之外还想再叠一层融合的话，DiT 这边只剩注意力可动，上限是 **72 ms（占 DiT 的 12%）**：flash 与 efficient 两个 SDPA 后端在这张 sm_120 卡上被 runtime 禁用（显式指定直接 `No available kernel`），只剩 math 后端，手写 `q k^T → softmax → v` 比它快 5.5 倍（265.83 对 1471.50 µs），而 ONNX 导出本来就必须手写，所以这条已经吃到了。再往上只能写注意力 plugin，GEMM 那部分已经被 TRT 的 tactic 与 epilogue 融合吃掉（引擎 27 到 36 TFLOP/s，高于同机稠密 GEMM 的 19.64）。

![为什么 CUDA Graph 帮不上这个模型](reports/evidence/kernel-vs-launch/kernel_vs_launch.png)

## 服务与回放

```bash
# 终端一
bash run.sh serve
# 或启动预热后的 TensorRT 三段引擎服务（单请求派发）
bash run.sh serve-trt

# 终端二
python3 -m serving.client --output runs/service.glb
bash run.sh benchmarks.concurrency_benchmark --output runs/service-bench --soak-seconds 60
curl -fsS http://127.0.0.1:18200/metrics
bash run.sh benchmarks.soak --seconds 3600 --concurrency 2 --delete-service-assets --output runs/soak-1h
```

本机 API 绑定 `127.0.0.1:18200`。`POST /generate` 接收 base64 图片以及步数、分辨率、seed、业务优先级、排队预算。`GET /assets/{id}.glb` 下载。FastAPI 将任务交给 asyncio 有界队列。调度器以步数和分辨率做同类合批，在线优先，批处理等待两秒后提升调度等级。单线程单 GPU worker 持有模型和 CUDA 状态。队列满返回 429，队列超时返回 504。已派发的 GPU 执行会继续完成。Batch OOM 后拆成单请求各重试一次，单请求 OOM 返回 503。Prometheus 统计队列时长、响应、拒绝、实际 Batch 和峰值显存。

根据本机 Batch 实验，服务默认 `MAX_BATCH_SIZE=1`。满批或接近排队截止时间时立即派发，部分批次最多等待 `BATCH_WAIT_MS`（默认 15）。GLB 序列化和写盘由 CPU 线程执行，可与下一批推理重叠，最多保留一个待完成的导出批次和一个推理批次。`export_ms` 单独记录每个资产的写出耗时。

`serve-trt` 默认执行 `trtfull`，启动时完成引擎加载与真实模型预热，随后才开始接收请求。该服务固定 Batch 1，避免其他 Batch 触发不同静态引擎或模型回退；可用 `MODEL_VARIANT=trtband bash run.sh serve-trt` 显式启用带薄壳采样的实验变体。原生 FP16 服务仍可通过环境变量提高 Batch 上限。

同一服务进程内的配对 HTTP 压测结果与复现实验见 [服务侧优化报告](reports/service_optimization_2026-12-11.md)。

## 性能分析工具

TensorRT 的逐层算子时间、Engine Inspector tactic、同 shape GEMM 对照和分析限制见 [TensorRT 算子 Profiling 报告](reports/trt_operator_profiling_2026-12-11.md)。

容量实验在一个 Python 进程内测量固定图片、种子序列和模型设置。单独预热各优化路径，按轮次交替执行基线与优化路径。报告同时记录 Batch 吞吐、PyTorch 峰值和整卡显存采样，TensorRT 构建时间单独留在启动日志中。

```bash
bash run.sh trt profiling.capacity_check --output runs/capacity --trt-sizes 1 2 4
```

如果 CUPTI 无法采集 CUDA activity，可在 WSL 编译主机 launch API 探针并加入同一次容量实验。探针统计测试线程经动态符号调用的 CPU API 耗时。

```bash
mkdir -p runs
gcc -O2 -fPIC -shared profiling/launch_probe.c -o runs/mesh-launch-probe.so -ldl
PROFILE_LD_PRELOAD=/project/runs/mesh-launch-probe.so \
  bash run.sh trt profiling.capacity_check --output runs/capacity --trt-sizes 1 2 4
```

需要接近显存极限时，可以加上 `--pressure-batch 12 --pressure-timeout 90`。压力档在所有对比写入后运行。超时会保存设备采样并结束实验进程。

服务可通过 `MAX_BATCH_SIZE` 设置调度上限。达到该上限还需要足够的 `GPU_BUDGET_MIB`、`QUEUE_LIMIT` 和同形状排队请求。例如在网格分辨率 64 下，`MAX_BATCH_SIZE=4 GPU_BUDGET_MIB=5800 QUEUE_LIMIT=16 bash run.sh serve` 允许调度器按当前预算规则派发四个请求。

```bash
bash profiling/nsight_scripts/capture.sh systems
bash profiling/nsight_scripts/capture.sh compute
bash run.sh profiling.cuda_event_timeline runs/operator-events
bash run.sh profiling.empirical_roofline runs/roofline-estimates.csv
bash run.sh trt profiling.roofline_check          # 每阶段 FLOPs 与达成率对比 fp16 上限
bash run.sh trt profiling.field_band --variant baseline --ms-per-chunk 5.28   # 表面薄壳占多少块
bash run.sh trt profiling.kernel_vs_launch        # 启动成本 vs 单次调用 GPU 时间
bash run.sh trt profiling.stage_split --variant trtfull          # 场阶段拆成解码与网格提取
bash run.sh trt profiling.band_split             # 两级场解码：同一份 latents 下只量解码器
bash run.sh trt profiling.band_check             # 两级场解码：同一份 latents 的网格质量对照
bash run.sh trt profiling.band_ab --repeats 3    # 两级场解码：整条管线里交替对照
bash run.sh trt benchmarks.inference_benchmark --variant trtfull --output runs/trtfull --repeats 3 --warmup 1
bash run.sh trt benchmarks.inference_benchmark --variant trtband --output runs/trtband --repeats 3 --warmup 1
```

本机验证了 FP16 与 FP8 的 CUDA 流算子时间线，可用 Chrome Trace / Perfetto 查看。Nsight Systems 的 CUDA kernel 时间线、Compute 的硬件计数器仍受驱动和采集环境限制。经验 Roofline 用本机实测 GEMM、D2D copy 和算法数据量估算。 [本机诊断与证据](reports/kernel_optimization.md#roofline-补测)

## 验收状态

| 模块 | 本机已有证据 |
|---|---|
| 推理基线 | 官方权重生成实物 GLB，固定输入/seed，五阶段耗时、张量、allocator 峰值 |
| 性能分析 | PyTorch CPU/内存 trace、Nsight Systems NVTX、阶段 TOP 3、实际 CUDA 流的 ATen 时间线、实测上限的经验 Roofline；逐 kernel Nsight CUDA 活动与硬件计数待兼容环境补采 |
| 算子 | 三个重点算子，FP16/BF16、三档尺寸、误差、CUDA Event。AdaLN 已接入实际 DiT |
| 引擎 | BF16、逐阶段 FP32、INT8 权重、子图 CUDA Graph、坐标与 K/V 复用、原生 FP8；**TensorRT 引擎与 torch.compile 两条路径把 DiT 整段换掉（同进程配对 1.414 倍 / 1.149 倍，质量 F-score 1.0000）**；编解码三段都进引擎（配对 1.760 倍）；**场解码再改两级（粗网格 + 薄壳），全链路配对 2.039 倍**，单段同一份 latents 下 2.20 倍、F-score 1.0000、距离 0.00533；记录 FP8 网格几何退化 |
| 服务 | Docker、单 GPU Worker、同参数合批、排队预算、拒绝、故障注入回退、Prometheus |
| 性能验收 | 并发 1/2/4、过载与恢复、一小时稳定性、4 图 × 2 seed 几何验收、12 个测试和四份报告 |
