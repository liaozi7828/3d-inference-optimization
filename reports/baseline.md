# 原始模型性能与显存分析

2026 年 12 月 7 日。设备 RTX 5060 Laptop GPU，驱动 573.22，WSL2，PyTorch 2.11.0+cu128。模型为官方 Hunyuan3D-2mini 图生几何权重，固定官方示例 `004.png`、seed 42、6 个扩散步、分辨率 64、每块 4096 查询点。端到端时间从内存中的已解码 RGBA 输入到 GLB 写盘，模型加载单独计时。FP16 模型常驻 GPU，预热后测 3 次。 [运行参数](../configs/model.yaml) · [原始数据](evidence/baseline.json)

## 基线与 TOP 3

端到端 P50 **1.520 s**、P95 **1.988 s**。三个样本分别为 2.040、1.510、1.520 s。P95 是小样本描述值，服务报告另有 HTTP 延迟。PyTorch 峰值 allocated **4039 MiB**，峰值 reserved **4284 MiB**。分段测量显式同步以覆盖 GPU 延迟。

| 阶段 | P50 ms | 峰值 allocated MiB | 阶段作用 |
|---|---:|---:|---|
| 预处理 | 24.24 | 3860.71 | 读取前景、加边框、统一大小和归一化 |
| DINOv2 图像 Encoder | 154.76 | 3941.33 | 将图像转为条件 token |
| 扩散 DiT | 964.23 | 4039.12 | 依条件迭代去噪，使用条件及无条件分支 |
| Shape VAE Transformer | 12.73 | 3890.30 | 将去噪 latent 转为形状特征 |
| 3D 场采样与 Marching Cubes | 334.49 | 3969.76 | 按块预测连续场，提取表面网格 |

三个主要阶段是 **扩散 DiT、3D 场采样与提网格、图像编码**。前三个阶段合计约占所列中位数之和的 97%。显存记录的是 PyTorch allocator 值，整卡显示占用和驱动开销独立于该口径。峰值 inactive split 为 **167.65 MiB**，此样本没有 allocator retry 或 OOM。 [分阶段与 PyTorch trace 汇总](evidence/profile-summary.json)

## 关键张量

| 张量 | 单请求形状 | dtype / 位置 |
|---|---|---|
| 图像预处理输出 | `[1,3,512,512]` | FP32 / CPU |
| 图像条件（含 CFG 两分支） | `[2,1370,1536]` | FP16 / CUDA |
| 初始噪声及去噪后 latent | `[1,512,64]` | FP16 / CUDA |
| Shape VAE 形状特征 | `[1,512,1024]` | FP16 / CUDA |
| 交给表面提取的连续场 | `[1,65,65,65]` | FP32 / CUDA，表面提取时转 CPU |

生成的 GLB 含 **12,438 个顶点、24,876 个三角面**，封闭且坐标有限。 [基线 GLB](evidence/baseline.glb) · [实物预览](evidence/preview.png)

## Profiling 证据和边界

- PyTorch Profiler 记录了 CPU op、形状及 allocator 事件。一次 trace 里有 1095 个 `aten::copy_` 和 1695 个 `aten::to`；CPU 时间与显存流量要结合 trace 使用，例如 CPU 调用次数包含视图、转换和同步。 [PyTorch trace](evidence/trace.json) · [算子表](evidence/ops.txt)
- 原 Nsight Systems 生成了 `.nsys-rep` 与 NVTX 阶段统计，`cuda_gpu_kern_sum` 和 `cuda_api_sum` 缺 CUDA 事件。PyTorch CUPTI 返回 `CUPTI_ERROR_INVALID_DEVICE`。补测改用 Nsight Systems 2026.6.1，WSL 采集退出 139，Windows 原生采集超时。原生 Windows 的 PyTorch CUPTI 也报告同一错误。 [原报告](evidence/baseline.nsys-rep) · [WSL 独立重试日志](evidence/gpu-followup/linux-standalone.log) · [Windows Nsight Systems 日志](evidence/gpu-followup/nsys-win.log) · [Windows PyTorch 日志](evidence/gpu-followup/torch-win.log)
- 朴素 attention 的分数矩阵、AdaLN 中间结果和稀疏 gather 的不连续访问，分别在算子报告拆成独立对照。当前固定模型使用稠密 3D 场采样，因此稀疏聚合只在独立基准中验证。 [算子报告](kernel_optimization.md)

## CUDA 流事件补测

在本机同一模型上，对实际 ATen GPU 调用记录 host dispatch 和 CUDA stream 前后事件。固定样本的 FP16 路径捕获 **3,973** 次算子调用。按已捕获区间合计，Linear 1585 次、2031.73 ms，SDPA 268 次、492.78 ms，LayerNorm 847 次、117.49 ms。这些区间包含事件标记和提交间隙，不能与无插桩基线一一相加。FP8 路径观察到 **192 次 `aten::_scaled_mm`**，与 6 步 × 16 块 × 2 个线性投影一致。 [FP16 时间线](evidence/gpu-followup/events-baseline/timeline.json) · [FP16 汇总](evidence/gpu-followup/events-baseline/summary.json) · [FP8 汇总](evidence/gpu-followup/events-fp8/summary.json)
