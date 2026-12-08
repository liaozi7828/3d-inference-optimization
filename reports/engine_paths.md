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
