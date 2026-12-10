# 引擎路径对照：原生 FP16、TensorRT、torch.compile

`reports/baseline.md` 与 `reports/kernel_optimization.md` 里记录过的优化（Triton 融合、子图 CUDA Graph、坐标与 K/V 复用、INT8 权重、原生 FP8）都停在同一个位置：**DiT 的 964 ms 没有被真正换掉**。这份报告补三条新路径，回答一个此前没有证据的问题：把扩散 Transformer 整段交给推理引擎或编译器，能拿回多少。

## 口径

同一台机器（RTX 5060 Laptop 8 GB、26 SM）、同一个容器镜像、同一张输入图、同一次固定种子 `42`、6 步、网格分辨率 64、每块 4096 查询点、FP16。每个配置 1 次预热 + 3 次计时，计时窗口只含 `Generator.generate`，不含模型加载。TensorRT 的 ONNX 导出与引擎构建在窗口外完成（`tools/build_engine.py`），否则一次构建的 56 秒会掩盖所有结论。

```bash
# 只建一次引擎（复用缓存时约 8 秒返回）
bash run.sh trt tools.build_engine
# 三条路径各三次
bash run.sh benchmarks.inference_benchmark --variant baseline --output assets/runs/dit-engine/baseline
bash run.sh trt benchmarks.inference_benchmark --variant trt --output assets/runs/dit-engine/trt
bash run.sh benchmarks.inference_benchmark --variant compile --output assets/runs/dit-engine/compile
```

`trt` 与 `compile` 只替换 DiT 前向，conditioner、VAE 解码、3D 场采样与 Marching Cubes 保持不变，所以对照的是同一个瓶颈段。

## 结果

| 路径 | 端到端三次（ms） | P50（ms） | 相对基线 | 峰值显存（MiB） | 面数 | 网格封闭 |
|---|---|---|---|---|---|---|
| 原生 FP16 | 1245.6 / 1232.7 / 1238.8 | **1238.8** | 1.00× | 4039.1 | 24876 | 是 |
| **TensorRT** | 1151.3 / 897.0 / 873.6 | **897.0** | **1.38×** | 3977.9 | 24860 | 是 |
| **torch.compile** | 1086.6 / 1087.5 / 1090.0 | **1087.5** | **1.14×** | 3969.6 | 24906 | 是 |

- TensorRT 三次里第一次 1151 ms 是引擎首次反序列化与显存池热身，稳态是 873–897 ms，所以 1.38 倍取三次中位数。
- `torch.compile` 首次调用付 **25.0 秒**编译（inductor），三次稳态差 3 ms，编译时间不计入上表。
- 两者都有 `Not enough SMs to use max_autotune_gemm mode` 这类提示：26 SM 的笔记本卡不足以让模板搜索挑到最优 gemm，换大卡收益只会更大，不会更小。

## 提升落在哪一段

同一批运行里 `inspect=True` 记录的五阶段（毫秒，括号内是该段占自己端到端的比例）：

| 阶段 | 原生 FP16 | TensorRT | torch.compile |
|---|---|---|---|
| 预处理 | 24.63（2.0%） | 18.19（2.1%） | 24.63（2.3%） |
| DINOv2 图像编码 | 124.58（10.1%） | 125.90（14.4%） | 127.08（11.7%） |
| **扩散 Transformer** | **771.18（62.3%）** | **410.43（47.0%）** | **603.46（55.4%）** |
| Shape VAE 解码 | 12.15（1.0%） | 11.25（1.3%） | 11.48（1.1%） |
| 3D 场采样与 Marching Cubes | 275.69（22.3%） | 271.39（31.1%） | 295.05（27.1%） |
| 阶段合计 | 1208.23（97.5%） | 837.16（95.8%） | 1061.70（97.4%） |

- TensorRT 那 **1.38 倍全部来自 DiT 一段**：771.18 → 410.43 毫秒（**1.88 倍**），其余四段在噪声内不变。
- torch.compile 只把 DiT 压到 603.46（1.28 倍），所以端到端只有 1.14 倍。
- 换完之后 DiT 占比从 62% 掉到 47%，瓶颈开始向 **3D 场采样与 Marching Cubes（271 毫秒，31%）** 和图像编码（126 毫秒，14%）转移。下一步该动的是分块采样与坐标复用，不是继续在 DiT 上抠。

### 再拆一层：那 271 毫秒里 97% 不是 Marching Cubes

「3D 场采样与 Marching Cubes」这个名字容易让人以为瓶颈在几何算法上，其实它包了两件完全不同的事。`profiling/stage_split.py` 在实例层把 `vae.volume_decoder` 与 `vae.surface_extractor` 分别包起来（不动 `hy3dgen` 源码），`--variant trt`、五次平均：

| 半边 | 毫秒 | 占该阶段 | 每次生成里被调用的次数 |
|---|---|---|---|
| volume decoding（逐点 MLP） | 399.3 | 97.0% | 1 次（内部 67 个 chunk） |
| surface extraction（Marching Cubes） | 7.5 | 1.8% | 1 次 |
| 其他（转 trimesh） | 5.1 | 1.2% | — |

- **「Marching Cubes 慢」是错觉**：MC 本体只占 1.8%，真正的代价是把 geo_decoder 的 MLP 跑在 65³ 个查询点上——按每块 4096 点切成 67 块，单块约 5.96 毫秒，串行跑满。
- 这一半的形状在一轮生成里是固定的（`octree_resolution=64`、`chunks=4096`），所以它和 DiT 属于同一类「形状固定、调用多」，区别只是块小、调用次数是 67 而不是 6。
- 口径提醒：本节绝对值测于一次 SM 频率只有约 1560 MHz（上限 3090）的会话，五段整体比上面那张表慢 1.5 倍（编码 126→190、DiT 410→610、场采样 271→411），**比例稳定、绝对值不要跨会话对比**。

### volume decoding：启动占 4%，计算占 96%

它是逐块调用 `geo_decoder`，块大小（`chunks`）只改调用次数、不改总点数（65³ = 274,625），所以扫块大小就能把「每次调用的固定成本」和「每个点的计算成本」分开。`profiling/volume_chunks.py`：

| 每块点数 | 调用次数 | volume decoding 毫秒 |
|---|---|---|
| 1024 | 269 | 907.1 |
| 2048 | 135 | 837.1 |
| 4096（默认） | 68 | 800.4 |
| 8192 | 34 | 803.8 |
| 16384 | 17 | 835.9 |
| 65536 | 5 | 4617.0 |

- 每次调用跑 **35 个 ATen op**，按微基准 **12.7 微秒/op** 算是 0.44 毫秒；默认 68 次调用合计 **30.2 毫秒，只占 800 毫秒的 3.8%**。
- 实测边际成本也印证这一点：从 135 次到 269 次多出 134 次调用、多花 70 毫秒，折合 **0.52 毫秒/次**，与「35 个 op 的派发成本」几乎重合。
- 所以这一半是**计算受限，不是派发受限**：CUDA Graph 在这里最多值 4%，要动它只能让算术本身变便宜（换引擎、降精度、或者少算点）。
- 块大小只到 8192 就饱和（804 毫秒与 800 毫秒持平），再大反而变慢（16384 回涨到 836），**65536 直接崩到 4.6 秒**——单块 65536 × 1370 的交叉注意力中间量把显存挤爆，退化成不划算的慢路径。
- 由此看，真正的下一步不是调块大小，而是**少算点**：上游已经实现了 `HierarchicalVolumeDecoding`（自适应八叉树，只对可能穿过表面的格子求值），本项目用的是逐格求值的 `VanillaVolumeDecoder`。

## 几何质量

以原生 FP16 的网格为参考，用 `benchmarks/quality.py` 比较（10,000 个表面采样点、归一化到包围盒、阈值 2%）：

| 候选 | 归一化对称表面距离 | F-score@2% | 网格封闭 | 面数 |
|---|---|---|---|---|
| TensorRT 三次 | 0.00519 / 0.00519 / 0.00519 | **1.0000** | 是 | 24860 |
| torch.compile 三次 | 0.00516 | **1.0000** | 是 | 24906 |

对照项目里的两次失败：FP8 的 F-score 最低 0.9173 且出现封闭网格变开放网格，INT8 权重+反量化端到端反而慢了 4%。所以「FP16 数值路径上的引擎替换」是这批实验里唯一**既提速、又没让步质量**的一项。

## 实现要点

- `models/engine.py::denoiser_forward` 把 `models/optimized.py::StaticDenoiser.forward` 的算术闭式复刻一遍（时间嵌入、双流 16 块、单流 32 块、最终层），三条路径共享同一份前向，避免"改了这个忘了那个"。
- `CompiledDenoiser` 用 `torch.compile(mode="reduce-overhead")`，按输入形状与 dtype 做键缓存，形状变了直接回退 eager，这样 inductor 的重编译时间不会混进计时。
- `TensorRTDenoiser` 懒构建：第一次拿到真实输入才导出 ONNX、建引擎，然后把输入输出张量地址固定，用 `execute_async_v3` 在自己的流上执行；形状不匹配同样回退 eager。
- ONNX 里没有 `scaled_dot_product_attention` 算子，导出前把 `hunyuan3ddit.scaled_dot_product_attention` 临时换成等价的手写实现（`(q·d^-0.5) @ k^T` → softmax → `@ v`），导出后恢复，`try/finally` 保证不泄漏。
- 引擎用强类型 + 静态 profile（min = opt = max），因为 DiT 在固定步数、固定分辨率下形状完全确定，动态形状只会让引擎挑更保守的内核。

## 四个踩过的坑

1. **`docker commit` 会连 `--entrypoint sleep` 一起存进镜像。** 用 `sleep 3600` 的容器装完包再 commit，镜像的入口点就成了 sleep，之后 `docker run IMG tools.build_engine.py` 会报 `sleep: invalid time interval`。正解是用 `printf 'FROM ...\nENTRYPOINT ["python","-m"]' | docker build -` 重新声明入口点。
2. **TensorRT 的 wheel 和 `libnvinfer.so` 要分开处理。** wheel 只有 Python 绑定，运行时还得把宿主的 `TensorRT/lib` 挂进容器并设 `LD_LIBRARY_PATH`（WSL 上还要在前面加 `/usr/lib/wsl/lib`），否则 `import tensorrt` 成功、建引擎时报找不到 `libnvinfer.so.11`。
3. **`Generator.generate()` 返回的字典里没有 `e2e_ms`。** 它只有 `wall_ms/stages/memory/tensors/settings/dtype/variant`；`e2e_ms` 是 benchmark 自己补的字段。第一次写 `tools/build_engine.py` 时按 benchmark 的字段名取值，直接 `KeyError`。
4. **引擎缓存不能放在宿主目录上。** 镜像里的 app 用户是 `uid 10001`，宿主 `~/engine-cache` 属 `uid 1000`，容器里 `mkdir` 直接 `PermissionError`；换 `--user 1000` 又会因为 python 的用户级 site 被禁用而 `ModuleNotFoundError: No module named 'PIL'`（`--user` 装的包全掉出 `sys.path`）。最后把缓存放在项目内的 `.engine-cache/3d-dit`（`/project` 是 drvfs，谁都能写），并加进 `.gitignore`。实测：第一次 84.3 秒（含 56 秒构建），第二次 **7.6 秒**（反序列化 + 一次生成），缓存真的复用。

## 与既有结论的关系

项目此前测过子图 CUDA Graph，端到端反而慢 2%。这两个结果不矛盾：**图只省启动，引擎还融合算子**。这条 DiT 前向一次要发约 3973 个 ATen 调用，图把 3973 次启动压成 1 次却没减少任何一个 kernel；TensorRT 把 LayerNorm、残差、SiLU、GEMM 的边界重新切了一遍，kernel 数量本身变少。同一个判据在别的项目上验过：LLM decode 单步 1800 多个算子、每步读 942 MB 权重，图能拿 3.2 倍，而 Triton 的 prefill 融合只能拿 1.1 倍——**省启动与省 kernel 是两笔账，不能互相替代**。

### 这条判据的量化：`profiling/kernel_vs_launch.py`

判据本身是「每次调用的平均 GPU 时间 ÷ 一次启动的 CPU 开销」，两个量分开测：

| 量 | 怎么测 | 实测 |
|---|---|---|
| 一次启动的 CPU 开销 | 无 sync 连发 `x.add_(1.0)` 1000 次，减空循环，3 轮取最小 | **10.7–14.9 µs** |
| 每次调用的 GPU 时间 | profiler 的 CUDA event 区间跨度，只取 host 发起、不递归 | p50 **97.89 µs**，p90 2306.27 µs |
| 一次前向的调用数 | 同一份 profiler 数据按算子名计数 | **3973 次** |

于是 CPU 侧总成本 = 3973 × 11–15 µs = **43–60 ms**，占一次生成的 1484–1497 ms 的 **2.9–4.0%**；换成图把这个成本压到 0，上限也只有 **1.03–1.04 倍**——而实测子图 CUDA Graph 是 0.98 倍（更慢），说明真正的瓶颈在 kernel 本体，不在启动。

![为什么图没用](evidence/kernel-vs-launch/kernel_vs_launch.png)

图里两个面板分别是「每次调用的 GPU 时间分布」与「累计时间份额」。关键读数是左边那条红线：**13.5% 的调用比一次启动还便宜，但它们合起来只占总时间的 0.07%**——省这些启动换不来任何东西。这也解释了为什么只有换内核（TensorRT 1.88 倍，DiT 771.18 → 410.43 ms）才有效。

口径说明（避免过度解读）：
- 容器内 **CUPTI 不可用**（`CUPTI_ERROR_INVALID_DEVICE`，采样到 0 个 kernel），所以「每次调用的 GPU 时间」只能取 CUDA event 区间跨度；它含同流上前后 kernel 之间的提交间隙，是**上界**。
- 这个上界对判据是**不利方向**：真实 kernel 时间只会更短，于是「每次调用 GPU 时间 ÷ 启动成本」这个比值只会更小，余量更紧，而不是更宽。（早先这里写成「结论只会更稳」，方向写反了，已改。）
- 判据本身不靠这个比值，靠的是另一笔不受跨度影响的账：**CPU 侧总成本 = 3973 × 11–15 µs = 43–60 ms，分母是一次生成的 wall 时间 1484–1497 ms，占 2.9–4.0%**。图能抹掉的只有这 2.9–4.0%，所以上限 1.03–1.04 倍；即使真实 kernel 时间比跨度短一半，这个百分比也不变（它只用到次数、启动成本和 wall 时间）。跨度只用来支持「大头在长 kernel 上」这条直觉：p50 也有 97.89 µs，是启动成本的 7 倍。
- `time.process_time` 不能用来交叉校验：本机 `cudaDeviceSynchronize` 是自旋等待，CPU 时间被等待吃满（实测 1542 ms / wall 1487 ms = 103.6%）。
- 3973 次里有 1585 次 `aten::linear`（总 2031.7 ms）、268 次 `scaled_dot_product_attention`（492.8 ms）、847 次 `layer_norm`（117.5 ms）、1272 次 `aten::to`（61.2 ms）。

## DiT 还能压多少：注意力的上限只有 72 毫秒

引擎之外还有一条路是「给 DiT 加 flash attention，再叠一层融合 kernel」。实测这条路
在这张卡上走不通，而且上限很小。

`profiling/dit_attention.py` 直接用真实的注意力形状（`2×16` 头、`512×64`、FP16）计时：

| 实现 | 微秒/次 | 说明 |
|---|---|---|
| `F.scaled_dot_product_attention`（默认后端） | **1471.50** | runtime 把 flash 与 efficient 两个后端都禁用了，退到 math |
| 手写 `(q k^T)·scale → softmax → ·v` | **265.83** | 就是 ONNX 导出时替换上去的那份 |

- **flash 与 efficient 后端在本机不可用**：`UserWarning: Flash attention has been runtime disabled`、
  `cuDNN attention has been runtime disabled`；显式指定 `flash` 会直接
  `RuntimeError: No available kernel. Aborting execution.`（sm_120 + 当前 torch 的组合）。
- 有意思的是：默认路径退到 math 之后比手写慢 **5.5 倍**，而 ONNX 导出必须手写（ONNX 没有 SDPA
  算子），所以「导出到引擎」这一步顺带把注意力换成了更快的那个。
- 上限：六步、每步 45 次注意力，手写版合计约 **72 毫秒**，占 DiT 段（约 590 毫秒）的 **12%**、
  端到端的 7%。要把这 72 毫秒也吃掉，只能写一个注意力 plugin 塞进引擎；Triton kernel 进不了
  引擎，也就不在这条链路上。
- 剩下的时间在 GEMM 里，而 GEMM 已经被 TRT 的 tactic 选择与 epilogue 融合吃掉了
  （见 `reports/volume_engine.md` 的 roofline：引擎 27 到 36 TFLOP/s，高于同机稠密 GEMM 的 19.64）。

## 后续：场解码器也进了引擎

DiT 之外的第二个大头是 `field_and_marching_cubes`（占 31%）。把它按同一套办法接进
TensorRT 之后：**该段 1.69 倍**（363 到 214 毫秒）、**端到端 1.16 倍**（1109 到 958 毫秒），
代价是三个样本里有一个网格不再封闭。完整记录见 `reports/volume_engine.md`。

## 现在谁到了算力上限：三个阶段都到了

DINOv2 编码器也接进引擎之后（`models/encoder_engine.py`，该段 165.8 到 95.3 毫秒，
1.74 倍，输出与 torch 路径相对误差 0.51%、余弦相似度 0.99998），三个阶段可以用同一把
尺子量：**算出来的 FLOPs 除以实测毫秒**，再和这张卡的 fp16 矩阵乘上限比。

`profiling/roofline_check.py` 的结论（上限取 2048 与 4096 两个尺寸的最好值，因为
8192 尺寸只能跑到 26.7 TFLOP/s，用它会把每个阶段都算成"超过上限"）：

| 阶段 | FLOPs | 引擎前 | 引擎后 | 达成率 |
|---|---|---|---|---|
| DINOv2 编码器 | 3.57 TFLOP | 171.1 毫秒（20.8 TFLOP/s） | **95.9 毫秒（37.2）** | 110% |
| 扩散 DiT（6 步） | 17.88 TFLOP | 1071.6 毫秒（16.7） | **532.8 毫秒（33.6）** | 99.4% |
| 场解码（68 块） | 6.60 TFLOP | 354.8 毫秒（18.6） | **206.5 毫秒（32.0）** | 94.7% |

上限本身：fp16 矩阵乘 **33.7 TFLOP/s**、D2D 拷贝 **314.2 GB/s**、机器平衡点 107 FLOP/byte。
超过 100% 的那个（编码器）说明 FLOP 计数偏高（注意力按 padding 后的形状计），实际也贴着上限。

结论很硬：**TRT 已经把三个阶段都推到算力上限，再往这三个引擎里加融合 kernel 不会更快**。
剩下的时间在引擎之外，按 `trtfull` 一次运行（917 毫秒）拆：

| 部分 | 毫秒 | 占比 |
|---|---|---|
| 扩散 DiT（引擎） | 535.9 | 58.4% |
| 场采样与 Marching Cubes（引擎 + CPU） | 214.9 | 23.4% |
| DINOv2 编码器（引擎） | 95.3 | 10.4% |
| 预处理 | 31.1 | 3.4% |
| VAE 解码 | 15.5 | 1.7% |
| 阶段之外的开销 | 24.3 | 2.6% |

## 场解码还有 3.6 倍是"算在没人看的地方"

场解码虽然 94.7% 贴着算力上限，但它算的点里大部分白算：65³ 的网格里，Marching Cubes
只用到符号变化那一层薄壳。`profiling/field_band.py` 把真实网格抓下来量了一遍：

- 网格 274,625 个点，68 块；
- **贴着表面的壳只有 37,438 个点 = 13.6%，折 10 块**；
- 两级方案：33³ 粗网格先过一遍（9 块）拿到整场的符号，再只在壳上跑全分辨率（10 块）；
- 合计 **19 块对 68 块 = 27.9% 的计算量，3.58 倍**；按实测的 5.28 毫秒每块，场解码
  359 毫秒可降到约 100 毫秒（换到引擎侧按 3.07 毫秒每块，约 208 降到 58 毫秒）。

这是目前唯一还有两位数收益的方向：**14% 到 16% 的端到端时间**。它不改精度假设——
壳的定义带一格膨胀，保证 Marching Cubes 的插值顶点仍落在壳内。

上面这组数是**估计**。做出来之后实测是 **28 块对 77 块、2.2 倍**，比估计的 3.58 倍保守，
原因是实现选择了更严的选点规则，见下一节。

## 两级场解码：做出来了，2.2 倍，判据全过

`models/banded_decoder.py` 把上一节的估计变成了实现，接口与 `VanillaVolumeDecoder`
完全一致（`(latents, geo_decoder, bounds, num_chunks, octree_resolution)` 进，
`[B, R+1, R+1, R+1]` 出），所以它既能单独用，也能包在引擎外面。

选点规则比估计时更严，这是两条刻意的保守：

1. **触格即选**：一个细点只要落在某个粗格上（含边界与角点，最多 8 个格），而该格是
   跨号格，就选它。估计时用的是"6 邻域符号差"，那假设场是光滑的；真的网格上斜着
   穿过的面会让 6 邻域漏点。
2. **跨号格先膨胀一格**：面可能只穿过相邻两格之间，膨胀一格保证壳连续。

代价是选中的点从 13.6% 涨到 **27.9%**（76,630 / 274,625），块数从 77 降到 28；收益仍在。

| 口径 | 全量 | 两级 | 倍数 |
|---|---|---|---|
| 只量解码器（`profiling/band_split.py`，同一份 latents，3 次取最小） | 187.42 ms | 83.08 ms | **2.26** |
| `latents2mesh` 全段（`profiling/band_check.py`，同一份 latents，3 次取最小） | 197.86 ms | 90.04 ms | **2.20** |
| 整条管线里这一阶段（`profiling/band_ab.py`，交替 3 轮取中位） | 202.49 ms | 94.49 ms | **2.14** |
| 端到端墙钟（同上） | 871.93 ms | 771.03 ms | **1.13** |

正确的对照只可能是前两行：**同一份 `features` 张量喂给两个解码器**。第三行换着法子
跑整条管线，DiT 自己的输出会不一样（引擎路径不是逐位可复现，见下一节），所以它只能
说明"这一阶段确实快了一倍"，端到端那 13% 才是它能兑现的部分。

### 质量：同一份 latents 下与全量几乎同网格

`profiling/band_check.py` 把捕获到的 `features` 分别喂给两个解码器，用
`benchmarks.quality` 比网格：

- 全量 12,463 顶点 / 24,926 面，两级 12,487 顶点 / 24,974 面，两者都 watertight；
- 归一化对称表面距离 **0.00533**，F-score@2% **1.0000**；
- 网格逐点比：**274,625 个点里 512 个符号不同（0.19%）**，平均绝对差 0.0041。

0.19% 的符号差就是质量账的全部来源：被填充的点原本取最近粗值，而真实值在极少数位置
符号相反，于是 Marching Cubes 在那些格子里多切出 48 个面。0.00533 这个距离和
"引擎 vs torch 全量"的 0.00523 是同一量级，也就是说**两级解码引入的误差不超过引擎本身
的误差**。

### 一个自己踩的坑：单次计时会得出"没有加速"

`band_check` 第一版每个解码器只量一次，得到 197.6 ms 对 202.2 ms（**0.98 倍**），
和 `band_split` 的 2.26 倍直接矛盾。原因是那一次两级解码正好撞上降频：这台机器跨调用
漂移能到 20% 到 35%，单次测量不可用。改成两端同步、量 3 次取最小之后回到 2.20 倍。
**凡是"没加速"的反常结论，先看是不是只量了一次。**

## 还能压 DiT 的三条路，都不便宜

1. **步数**：6 步是模型设定，少步要蒸馏，属于换模型不属换引擎。
2. **FP8**：引擎侧换精度预计 1.5 到 1.8 倍（DiT 段约 320 到 360 毫秒），但项目此前的
   原生 FP8 实验已经把 `075-123` 从封闭网格变成开放，质量判据过不去。
3. **注意力 plugin**：上限只有 72 毫秒（占 DiT 段 12%、端到端 7%），因为 flash/efficient
   后端在本机被 runtime 禁用、手写版已经在用。

