# TensorRT 算子 Profiling

## 测量方法

对 Batch 1 TensorRT 引擎启用 ProfilingVerbosity.DETAILED，在 GPU 独占窗口内用 TensorRT IProfiler 采样每层时间，并用 Engine Inspector 映射融合层、输入 shape、数据类型及 tactic。每个引擎预热 3 次、取 8 次 profiler 样本的逐层中位数。CUPTI/Nsight Compute 先前在当前 WSL 驱动上报错，因此这份报告用的是 TensorRT 自己的层级计时。

每层 median_ms 是同一 engine execution 中该层的诊断计时。所有 layer median 求和不是服务延迟，层级插桩本身也会改变运行状态。DiT 单次 profiler 的逐层合计为约 66 ms，而服务阶段计时约 83 ms/step，差额包含 layer profiler 未计入的调用和同步开销。Inspector 的 gemm、fusion、kgen 是 TensorRT 内部层类型。带 _gemm_mha_v2 的生成层按 Attention 聚合。[批量原始数据](evidence/trt-ops/layers-final.json) · [逐引擎文件](evidence/trt-ops/) · [Profiler 实现](../profiling/trt_layer_profile.py)

## Batch 1 算子分类

| Engine | Layer median 合计 | GEMM / Linear | Attention | Layout / cast | Normalization / reduction |
|---|---:|---:|---:|---:|---:|
| DiT 单步 | 65.56 ms | 35.82 ms（54.6%） | 14.75 ms（22.5%） | 7.21 ms（11.0%） | 3.40 ms（5.2%） |
| DINOv2 编码器 | 72.50 ms | 37.43 ms（51.6%） | 30.53 ms（42.1%） | 0.47 ms（0.6%） | 1.79 ms（2.5%） |
| 3D 场解码块 | 2.21 ms | 0.065 ms（2.9%） | 1.07 ms（48.3%） | 0.17 ms（7.5%） | 0.30 ms（13.7%） |

场解码块的 Attention 占比高，来自点查询对 latent tokens 的 cross-attention。批量场解码重复约 67 个块，所以它仍是端到端显著阶段。Marching Cubes 不在这个 TensorRT engine 内。

## 高耗时层

- **DiT Attention**：24 个 _gemm_mha_v2 层合计 14.75 ms。最高单层约 0.92 ms。这是 DiT engine 内最直接的插件候选，因为每层有规整的 Q/K/V shape。TensorRT 已将 MatMul → Softmax → MatMul 合成生成层。下一步可以比较对应 shape 的 FlashAttention/cuDNN SDPA plugin，并做数值及网格质量验收。
- **DiT GEMM**：有 110 个 GEMM/Linear 层，合计约 52.97 ms，最大单层约 1.36 ms。Engine Inspector 显示 QKV 和 FFN 使用 FP16 Tensor Core xmma tactic，并融合 bias Add。用相同矩阵 shape、FP16、bias 的 CUDA Graph/cuBLAS 做同进程前后夹测时，single_blocks.4/linear2 TensorRT 为 0.696 ms，cuBLAS graph 为 1.153 ms。double_blocks.0/qkv TensorRT 为 0.119 ms，cuBLAS graph 为 0.186 ms。当前 TensorRT tactic 比该 cuBLAS 对照快约 **1.66×** 和 **1.56×**，简单换成 cuBLAS 不是当前候选。[同进程对照](../runs/trt-detailed/gemm-bound-final.json)
- **编码器 GEMM 与 Attention**：分别占 51.6% 与 42.1%。这两类共同构成编码器的主要计算。值得以相同 batch/shape 比较不同注意力实现或更好的 encoder engine 构建参数。FP16 GEMM 已使用 Tensor Core tactic。当前没有硬件 counters 来量化 Tensor Core active、DRAM throughput 或实际带宽利用。
- **场解码 Attention、融合层和归一化**：在单个 engine 调用里约占 48%、27% 和 14%。Attention 的最大单层约 1.07 ms，已融合 GEMM 的层约 0.59 ms。因每个生成要执行大量查询块，优先验证 chunk size、QKV/MLP fusion 和模型允许的更少采样点，而不是手工重写孤立的归一化算子。

## 如何判断理论余量

Engine Inspector 中 DiT 和编码器的大部分矩阵乘使用 FP16 xmma Tensor Core tactics。对两个真实 DiT GEMM shape，独立的同 shape cuBLAS Graph 分别达到约 31.9 和 34.6 TFLOP/s。它们是单 kernel 软件对照，不是硬件峰值。现有 TensorRT GEMM tactic 已快约 1.5–1.7 倍，简单替换线性层的余量较小。

**目前还不能证明这些 TensorRT kernels 已接近理论 Roofline。** Nsight Compute 仍无法采到可用的硬件计数器，Notebook GPU 的标称峰值还受 TGP、时钟和 Tensor Core 指令 shape 影响。上述 TFLOP/s 从 GEMM 运算数和 CUDA Event 估算而来，无法说明 Tensor Core 或显存带宽利用率。避免把项目里早先估算的端到端 stage FLOPs 当作硬件计数器 Roofline。

## 优化空间排序

1. **Attention 引擎/plugin 对照**：先 DiT 的 24 层，其次编码器的 Attention。每个候选按同 shape、同精度、同一进程交错测量，完整模型再做 GLB 几何质量验收。
2. **场解码查询采样量和 chunk shape**：比单独融合小型逐元素操作更有端到端收益空间。场解码块的 Layer profile 约 2.2 ms，按每次生成约 67 块估算在 150 ms 量级，接近现有薄壳实现的全场引擎执行量级。
3. **TensorRT GEMM tactic/workspace 构建实验**：用 engine cache 隔离的重建 plan，在单进程相邻 A/B 下与当前 plan 对照。GEMM 已用 Tensor Core，先用实测验证 tactic 变化带来的收益，不预设改 tactic 会更快。
4. **Layouts、casts 与 norms 暂缓单独改写**：DiT 合计约 11% layout/cast 与 5% normalization，只有 profiler/Nsight 发现其中某个具体 kernel 的明显 stall 或过量访存后，再投入 plugin。

硬件余量仍需要可用的 Nsight Compute 采集来最终确认。[CUDA Graph/cuBLAS shape probe](../profiling/trt_gemm_bound.py) · [Detailed plan builder](../profiling/build_detailed_trt.py)

