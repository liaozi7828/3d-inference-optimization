# 服务调度与 CPU/GPU 流水线优化

## 实现

- `inference/scheduler.py`：默认 Batch 1，立即派发满批。配置允许更大 Batch 时，等待窗口内新请求到达会唤醒调度器，达到上限立即派发。接近排队截止时间的请求直接派发。保留有界队列、优先级和 aging。
- `inference/worker.py`：将一次任务拆为 `infer()` 和 `persist()`，GPU 执行线程负责前者，CPU 线程负责 GLB 导出及原子重命名。调度任务可以与前一批导出重叠。最多一个导出批次与一个推理批次在途，写盘速度下降时产生背压。HTTP 响应在资产写完后返回。
- `serving/api.py`、`run.sh`：新增 `serve-trt` 启动入口，默认使用三段 TensorRT 引擎的 `trtfull` 变体，并在 HTTP 就绪前完成真实模型预热。DiT 的 PyTorch 权重驻留 CPU，GPU 保留 TensorRT engine。真实服务固定 Batch 1，与静态引擎形状相匹配。
- 响应新增 `export_ms`。原有 `gpu_ms` 仍表示生成流水线墙钟耗时（包含 CPU 工作），`queue_ms` 表示等待派发的时间。

## 同进程 HTTP 对照

固定参考图、6 步、分辨率 64、seed 从 42 开始。实验启动一个 Uvicorn 进程和一个 GPU Worker，预热后切换调度策略。每个并发档重复 4 轮，交替 A/B 和 B/A。每轮发出相同数量的在线与批处理请求，等待全部完成后切换策略。正式采样窗口前后检查 GPU 计算进程。旧策略为 Batch 1、固定等待 15 ms、同步写盘，新策略为 Batch 1、即时派发、导出与下一批推理重叠。所有计时覆盖 HTTP POST 到 JSON 响应，资产下载单独在预热时验证。

模型路径均为 `trtfull`，引擎初始化和预热不计入稳态测量。吞吐取逐轮中位数，加速百分比取每轮新旧 goodput 比值的中位数。P50/P95 从对应并发档所有成功请求计算。

| 并发 | 旧吞吐（资产/s） | 新吞吐（资产/s） | 配对吞吐提升 | 旧 P95 | 新 P95 |
|---:|---:|---:|---:|---:|---:|
| 1 | 1.124 | 1.148 | +2.23% | 899 ms | 879 ms |
| 2 | 1.122 | 1.148 | +2.24% | 1798 ms | 1750 ms |
| 4 | 1.115 | 1.152 | +3.17% | 3590 ms | 3476 ms |
| 8 | 1.112 | 1.149 | +3.32% | 7188 ms | 6961 ms |

新旧各 60 个请求，均返回 HTTP 200。并发 1 时排队 P50 从 15.28 ms 降至 0.095 ms。并发 8 时排队 P50 从 3152 ms 降至 3031 ms。单资产导出约耗时 28–31 ms，重叠可减少 GPU Worker 等待写盘的时间，但 CPU 导出本身仍消耗时间。吞吐仍在约 1.15 资产/s 形成平台，说明队列优化和 CPU 写盘流水线只释放了少量固定开销。

[最终逐轮数据](evidence/service-policy-trtfull-overlap/rows.json) · [汇总](evidence/service-policy-trtfull-overlap/summary.json) · [Prometheus](evidence/service-policy-trtfull-overlap/metrics.txt)

## 前置调度实验

在另一个独立原生 FP16 服务进程内，使用三轮 A/B 对照原先 Batch 2 固定 15 ms 等待与 Batch 1 即时派发，尚未改动导出流水线。并发 2 的 P50 从 2407 降至 1755 ms，吞吐配对提升中位数 2.91%。这次策略对照说明请求能更早逐个返回。排队时间 P50 反而从 15.5 ms 升到 581.6 ms，因为第二个请求在队列中等待第一个生成完成。此处的优化依据是客户可见延迟和成功吞吐，单看 queue_ms 会误判。

早期 TensorRT 服务的 Batch 1 对照只调整即时派发，三档并发吞吐配对提升中位数约 0.55%–1.61%。以上两项实验分别在各自进程内比较，不将不同进程的绝对时间直接相除。

[原生 FP16 逐轮结果](evidence/service-policy-baseline/summary.json) · [TensorRT 即时派发对照](evidence/service-policy-trtfull/summary.json)

## 服务功能验收

启动实际 `bash run.sh serve-trt`，在 WSL 终端通过 `python3 -m serving.client` 生成并下载 449480 字节有效 GLB，包含 24926 个面，网格封闭。该请求排队 0 ms、生成流水线 836.86 ms、导出 26.90 ms。生产入口的额外 HTTP 测试中，并发 1/2/4 共 14 个普通请求全部返回 200。短截止时间的 14 个突发请求返回 1 个 200、8 个 504、5 个 429；其后的在线恢复请求返回 200。调度、截止时间、显存准入、OOM 拆批以及导出重叠共 7 个自动测试通过。

[HTTP 功能验收数据](evidence/service-trt-acceptance/result.json) · [功能验收 GLB](evidence/service-trt-acceptance/api-mesh.glb)

## 复现

```bash
bash run.sh serve-trt
# 另一个终端
python3 -m serving.client
```

停止服务后独立执行配对测试，防止同卡其他推理进程影响测量。

```bash
bash run.sh trt benchmarks.paired_service --variant trtfull --legacy-batch 1 \
  --rounds 4 --concurrency 1 2 4 8 --exclusive-gpu --output runs/service-paired
```
