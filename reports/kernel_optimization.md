# GPU 算子与推理引擎优化

## 三个重点 Triton 算子

各算子用 PyTorch 对照，测 128、512、1024 三档与 FP16/BF16，预热后用 CUDA Events 测持续发起时的平均时间。以下为 FP16、512 档。原始数据共 42 项。数值测试另包含非对齐 token 191、无邻居和越界掩码。 [原始 CSV](evidence/kernels.csv) · [测试输出](evidence/tests.txt)

| 算子 | PyTorch 参照 | Triton | 实测结果 |
|---|---:|---:|---|
| Tiled Attention + Online Softmax | 朴素 122.29 µs，SDPA 65.49 µs | 66.92 µs | 较朴素版约 1.83×，模型继续用 SDPA |
| AdaLN + scale/shift 融合 | 75.69 µs | 23.07 µs | 约 3.28×，接入 DiT 中 16 个 single-stream block 的归一化与调制 |
| 稀疏邻域 Gather + Mean | 216.57 µs | 25.79 µs | 约 8.40×。独立微基准，模型默认网格解码为稠密 |

注意力以 32×64 tiles 流式维护最大值、softmax 归一化因子和加权输出，使用 `tl.dot` 实现 tile 内矩阵乘法。AdaLN 采用行内 FP32 归约并显式保留低精度舍入边界。Gather 根据索引直接读取并归约，避免物化 `[输出行,邻居,通道]`。独立算子的范围是在线 Softmax Attention、融合 LayerNorm、稀疏特征聚合。矩阵乘法在注意力 tile 内练习，Linear GEMM 由 PyTorch 调用底层库。

### 算术强度估算

用 512 序列、单头维度 64 粗估两次 Attention 矩阵乘法，单头约 67.1 MFLOP，16 头约 1.07 GFLOP。在线实现避免在显存中保存完整的 512×512 分数及概率矩阵。其有效 I/O 还取决于 K/V tile 重用和 L2 命中。AdaLN 的输入与输出只做有限次逐元素运算和归约，流量相对算力更重要。稀疏聚合受 feature 索引局部性影响，需硬件计数器确认缓存与带宽。以上为算法级候选判断，Nsight Compute 未返回可用于硬件 Roofline 的计数器。 [采集命令](../profiling/nsight_scripts/capture.sh) · [失败日志](evidence/compute.log)

## 引擎与最终 GLB 对照

| 对照 | P50 端到端 | 峰值 allocated | 相对 FP16 基线的表面 F1@2% |
|---|---:|---:|---:|
| FP16 基线 | 1.520 s | 4039 MiB | 1.0000 |
| BF16 | 1.510 s | 4039 MiB | 0.9984 |
| FP32 逐阶段搬运 | 11.075 s | 4486 MiB | 0.9999 |
| DiT AdaLN 融合 | 1.521 s | 4039 MiB | 1.0000 |
| DiT CUDA Graph | 1.551 s | 3996 MiB | 1.0000 |
| 重用坐标与预分配输出 | 1.571 s | 4041 MiB | 1.0000 |
| INT8 投影权重 + 反量化 | 1.586 s | 5790 MiB | 1.0000 |

FP32 把同一份 FP16 checkpoint 逐阶段转成 FP32 计算，搬运时延计入端到端。它可用于数值和资源对照。图捕获前移除每步的 CPU→GPU 正弦频率拷贝，复用静态输入和独立 graph pool，改变 Batch 形状时回退 eager。Graph allocated 减少约 43 MiB，同时 reserved 从 4284 增至 4460 MiB。INT8 路径只改投影权重存储，反量化临时分配使峰值增高，GEMM 仍然走浮点。 [GLB 质量明细](evidence/quality.json) · [Graph 原始记录](evidence/graph.json) · [INT8 原始记录](evidence/int8.json)

算子微基准的收益没有自动转成整模型收益。在此模型、固定样本和测试轮次下，AdaLN 的整体时间与基线近似，Graph 与单独坐标复用未显示加速。质量比较对每个网格按固定随机种子采样 10,000 个表面点，距离以基线包围盒对角线归一化。高 F-score 表明该样本的几何接近，模型数据集级质量需要多输入复验。

## K/V 投影复用的交替对照

网格分块查询共享同一组 VAE latent。`kv` 路径在每次生成内计算一次归一化及 K/V 投影，供各块读取，同时保留原 SDPA。用一个模型进程，预热后交替执行原始路径与 `kv`。同一组只改执行路径。默认分块 4096 时，P50 从 **2582.02 ms** 降至 **2479.18 ms**（约 **1.04×**），其中场采样与提网格从 **563.01 ms** 到 **550.05 ms**。分块 512 时，两者 P50 分别为 **2876.06 ms** 和 **2999.26 ms**，复用路径变慢。两档的导出几何一致。默认档只有三个交替样本，且独立的服务回放没有观察到稳定收益，保留原路径作为服务默认值。 [交替对照数据](evidence/paired.json) · [服务回放](evidence/service-kv.json)

## 原生 FP8 与多输入几何补测

本机 PyTorch 2.11 + CUDA 12.8 的原生 FP8 `_scaled_mm` 探针通过，FP8 与 FP16 矩阵乘相对 L2 误差为 **0.03635**。将 DiT 的 16 个 single-stream block 中两组 Linear 投影切换为 **FP8 E4M3 权重与激活、per-tensor 缩放、FP16 输出**。权重在初始化时量化，输入每次量化；编码器、VAE、场采样等仍为 FP16。 [探针原始输出](evidence/gpu-followup/fp8-probe.log) · [实现](../models/float8.py)

补测采用同一上游版本中的 `004`、`052`、`073`、`075`，每张图使用 seed 42 和 123。每个方案都生成 8 个 GLB。几何以同输入同 seed 的 FP16 网格为参考，独立采样表面，阈值为参考包围盒对角线的 2%。各方案是独立运行，耗时中位数用于描述该轮结果。 [逐变体汇总](evidence/geometry/summary.csv) · [样本来源](https://github.com/Tencent-Hunyuan/Hunyuan3D-2/tree/f8db63096c8282cb27354314d896feba5ba6ff8a/assets/example_images)

| 方案 | GLB | 封闭网格 | 最低 / 中位 F1@2% | 端到端 P50 | 最高峰值 allocated |
|---|---:|---:|---:|---:|---:|
| FP16 | 8/8 | 7/8 | 参考 | 3506.55 ms | 4039.12 MiB |
| BF16 | 8/8 | 8/8 | 0.9543 / 0.9890 | 4366.04 ms | 4039.12 MiB |
| AdaLN Triton | 8/8 | 8/8 | 0.9852 / 0.9967 | 4147.30 ms | 4039.12 MiB |
| CUDA Graph | 8/8 | 7/8 | 1.0000 / 1.0000 | 4148.55 ms | 3996.16 MiB |
| INT8 权重 | 8/8 | 8/8 | 0.9801 / 0.9908 | 4357.81 ms | 5790.12 MiB |
| 原生 FP8 | 8/8 | 7/8 | 0.9173 / 0.9807 | 2607.00 ms | 4040.14 MiB |

CUDA Graph 的 8 个导出文件与参考逐字节一致。FP8 该轮 P50 较 FP16 低约 26%，但最差样本 `075-123` 从封闭网格变为开放网格，另一个 seed 的封闭性有改善。在这 8 个用例内，整体峰值显存也没有下降。服务仍使用 FP16。 [FP8 逐样本](evidence/geometry/fp8/result.json) · [075-123 FP8 GLB](evidence/geometry/fp8/075-123.glb) · [075-123 FP16 GLB](evidence/geometry/baseline/075-123.glb)

## Roofline 补测

在同一 GPU 上实测 FP16 GEMM 和 D2D copy 工作点，分别为 **9.36 TFLOP/s** 和 **152.1 GB/s**。用相同尺寸的三个 Triton kernel CUDA Event，以及算法估算的外部操作数流量作图。这张图用于对照访存或算力候选区间，横轴尚缺实际 DRAM 字节计数。 [估算图](evidence/gpu-followup/empirical-roofline.png) · [实测与估算明细](evidence/gpu-followup/empirical-roofline.csv)

硬件计数仍受当前环境阻塞。Nsight Compute 2025.1.1 从 Windows 原生进程成功连接 CUDA 目标后报 `LibraryNotLoaded`，同一 cubin 脱离 profiler 能正常执行。WSL 2025.3.1 报驱动不兼容。基线与量化业务验证不受这项采集限制。后续需要与目标版本兼容的 NVIDIA 驱动和可访问的 GPU 性能计数器，再采集 Nsight Compute 的 `SpeedOfLight` 与对应精度的 Roofline section。 [Windows profiler 日志](evidence/gpu-followup/ncu-shortpath.log) · [同机 cubin 执行](evidence/gpu-followup/native-launch.log) · [WSL profiler 日志](evidence/gpu-followup/ncu-linux-attention.log) · [NVIDIA 计数器说明](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html)
