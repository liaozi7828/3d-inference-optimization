# 场解码器进 TensorRT：1.69 倍，以及为什么上面不能再叠一层融合

`reports/engine_paths.md` 把一次生成拆成五段之后，`field_and_marching_cubes` 是 DiT 之外
唯一没被动过的大段：占端到端 31%，其中 97% 是逐点 MLP（`volume decoding`），
Marching Cubes 只占 1.8%。`profiling/volume_chunks.py` 又证明这段是**计算受限**
（每次调用 35 个 ATen op，派发只占 3.8%），所以能动的只有算术本身。

这一节记录把它接进 TensorRT 的结果：**单块解码 1.81 到 1.88 倍，整段 1.69 倍，
端到端 1.16 倍**，以及一个必须一起说清的代价（三个样本里有一个网格不再封闭）。

## 口径

| 项 | 值 |
|---|---|
| 模型 | Hunyuan3D-2mini 图生几何，FP16 |
| 输入 | `assets/reference.png`，seed 42 |
| 步数 / 分辨率 / 块大小 | 6 / 64 / 4096（就是 `DEFAULTS`） |
| 引擎 | 每个查询块一张，输入 `queries (1,4096,3)`、`latents (1,512,1024)` |
| 对照 | 同一会话内先跑 `trtvol` 再跑 `trt`，各三次，两次都是独立进程 |
| 计时 | `benchmarks/inference_benchmark.py` 的 `wall_ms` 与分段 `ms` |

注意这张卡会降频（见 `engine_paths.md` 的口径提醒），所以下面只比同一会话内的比值，
绝对值不要和半小时前的数字横比。

## 数值对照：先证明没接错线

`profiling/volume_engine_check.py` 抓一个真实的查询块，把同一份 `queries` 和
`latents` 分别喂给 PyTorch 解码器和引擎：

| 指标 | 值 |
|---|---|
| 参考输出均值 | 0.999955 |
| 最大绝对差 | 1.953e-03 |
| 平均绝对差 | 5.308e-04 |
| 相对误差 | 0.0531% |
| 余弦相似度 | 1.00000000 |

判据是「相对误差 < 1% 且余弦 > 0.999」，实测离阈值还有一个数量级。这点差异来自
FP16 的累加顺序不同，不是接线错误——接线错误的量级是 `engine_paths.md` 里记的那次
85% 相对误差。

## 几何对照

`benchmarks/quality.py`，以 `trt` 的网格为参考（同一 seed、同一次会话），比较
`trtvol` 的网格：

| 指标 | trt（参考） | trtvol |
|---|---|---|
| 归一化对称表面距离 | — | 0.005736 |
| F-score@2% | — | **0.99935** |
| 面数 | 24986 | 24956 |
| 封闭（trimesh 判定） | 是 | 是（该样本） |

`trtvol` 相对 `trt` 的偏差（0.0057）与 `trt` 相对 PyTorch 基线的偏差（0.0051）是同一量级，
也就是说引擎带来的几何差落在原路径自身的噪声里。

## 性能

同一会话、两次独立进程、各三次：

| 变体 | 端到端（三次） | 中位 | field 段（三次） | 中位 |
|---|---|---|---|---|
| `trt`（DiT 进引擎） | 1128.1 / 1098.9 / 1108.6 | **1108.6 ms** | 358.4 / 362.8 / 370.2 | **362.8 ms** |
| `trtvol`（再加场解码引擎） | 975.2 / 952.1 / 957.9 | **957.9 ms** | 213.5 / 210.8 / 222.0 | **213.5 ms** |

- **field 段 1.69 倍**（363 → 214 毫秒），**端到端 1.16 倍**（1109 → 958 毫秒）。
- 这是**跨运行**数字（两个变体各一次进程）。同一进程内配对量到的是 `trtvol` 对基线 **1.622 倍**（每轮 1.654 / 1.622 / 1.571），见 `reports/engine_paths.md` 的「把倍数钉死」一节；1.16 倍只表示"在 DiT 引擎之上再加场解码引擎"这一段单独的贡献。
- 同一份 DiT 段两边都是 535 到 565 毫秒，说明场解码引擎没有扰动前面的段。
- 单块看更清楚（`profiling/volume_engine_check.py` 的交替计时）：

| 路径 | 毫秒/块 | TFLOP/s |
|---|---|---|
| PyTorch | 5.07 到 6.51 | 14.9 到 19.2 |
| 引擎 | 2.70 到 3.60 | 27.0 到 36.0 |

  单块 **1.81 到 1.88 倍**；67 次调用从 340 到 436 毫秒降到 181 到 241 毫秒。

## 为什么上面不能再叠一层 kernel 融合

用户的原始要求是「接进 TRT 之后再叠 kernel 融合」。这一条在这段上做不到，理由不是
"麻烦"，而是算过账：

- 每次调用的算术是 **97.1 GFLOP**（`torch.utils.flop_counter` 在 PyTorch 路径上数出来的，
  不是按公式估的）。
- 引擎跑到 **27.0 到 36.0 TFLOP/s**；同一会话里 `4096³` 的稠密 FP16 GEMM 只有
  **19.64 TFLOP/s**。引擎比朴素 GEMM 还快，说明 TRT 的 tactic 选择与 epilogue 融合
  已经吃到这部分算术的上限。
- 派发只占 3.8%（`volume_chunks.py`），所以「融合掉几个 kernel」的收益上限就是这 3.8%，
  而 Triton 手写一个多算子融合核要先把 GEMM 做到 27 TFLOP/s 以上才不亏——在这张
  降频的 26 SM 卡上不现实。
- 结论：这段的下一步不是融合，而是**少算点**（上游的 `HierarchicalVolumeDecoding`
  自适应八叉树只对可能穿过表面的格子求值）或**降精度**（FP8 在 DiT 上测过，掉封闭性）。

## 实现要点

- `models/volume_engine.py` 的 `GeoDecoderEngine` 是 `nn.Module`，替换 `pipe.vae.geo_decoder`；
  形状不匹配时回退 PyTorch（最后一块点数不满 4096 就会走回退，实测 68 次调用里 1 次）。
- **latents 每次生成只拷一次**：67 个块共用同一份隐变量，绑定一次地址即可。
- 输出必须 `.clone()`：调用方把 68 块的 logits 收集起来最后 `torch.cat`，直接返回引擎的
  输出缓冲会让 68 项全部别名到最后一块。
- 引擎跑在自己的流上，用 `wait_stream` 与当前流对接，67 次调用之间不同步。

## 三个坑（每个都真实出现过）

1. **用 `data_ptr` 判断「还是同一份 latents」是错的**：缓存分配器会把刚释放的地址发给
   下一轮的张量，地址相同而内容变了，引擎就会一直用上一轮的隐变量。症状是**不同 seed
   生成出逐顶点完全相同的网格**（22452 个面，三次一模一样）。改成持有张量引用、
   比较对象身份之后消失。
2. **引擎缓存放 `/home/app` 等于没缓存**：容器是 `--rm` 的，下一次运行找不到引擎，
   每轮重编 23.4 秒，这 23 秒还会被算进 `field_and_marching_cubes`（实测 24.6 秒）。
   改成跟 DiT 一样放 `/project/.engine-cache/`（已进 `.gitignore`）。
3. **返回同一个输出缓冲**：见上，症状是 Marching Cubes 报
   `ValueError: Surface level must be within volume data range.` 然后空网格。

## 已知代价：三个样本里有一个网格不封闭

`--variant trtvol --repeats 3` 三个样本的 `watertight` 是 `True / True / False`，
而 `trt` 三个都是 `True`。引擎的 1e-3 量级数值差落在 Marching Cubes 的临界格上，
会翻掉少数三角形，于是 trimesh 判定不封闭。F-score 仍是 0.999，说明形状没错，
但这个代价对下游（打印、布尔运算）是实的。

要消掉它，可选的两条路（都还没做）：

- 引擎改用 FP32 输入输出、内部 FP16（精度更高，速度会掉到接近 PyTorch）；
- 保留 FP16 引擎，但加一道「不封闭就用 PyTorch 路径重算这一块」的回退（用一个可判定的
  指标触发，而不是每次都重算）。

## 复现

```bash
# 建一次引擎（复用缓存时约 8 秒返回）
bash run.sh trt tools.build_volume_engine

# 数值对照（引擎 vs PyTorch，同一块真实输入）
bash run.sh trt profiling.volume_engine_check

# 几何对照（两个变体各生成一次，再算表面距离）
bash run.sh trt benchmarks.inference_benchmark --variant trtvol \
  --output reports/evidence/engine-paths/trtvol2.json --repeats 3 --warmup 1
bash run.sh trt benchmarks.inference_benchmark --variant trt \
  --output reports/evidence/engine-paths/trt2.json --repeats 3 --warmup 1
bash run.sh trt benchmarks.quality \
  reports/evidence/engine-paths/trt2.json/mesh-0.glb \
  reports/evidence/engine-paths/trtvol2.json/mesh-0.glb \
  --output reports/evidence/volume-engine/quality-vs-trt.json
```
