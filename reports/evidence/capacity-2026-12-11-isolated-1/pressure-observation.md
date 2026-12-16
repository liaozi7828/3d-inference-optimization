# FP16 Batch 12 压力探测

同一容器、同一进程中，Batch 8 生成 8 个资产用时 11202.3 ms，整卡显存采样峰值 7426 MiB。Batch 12 于北京时间 16:12:18 左右开始。16:17:42 仍未返回结果或抛出 CUDA OOM，本次压力探测随后由操作者结束。

等待期间 NVML 采样记录 7770 MiB / 8151 MiB，GPU 活跃率 100%，SM 频率 457 MHz。终止前 Windows GPU Adapter Memory 计数器对应高占用适配器的 Dedicated Usage 为 8,139,792,384 B，Shared Usage 为 1,414,451,200 B。Windows 计数器覆盖整张适配器。

这个结果记录了 WDDM 下的显存压力和吞吐失速。压力探测没有返回完整批次，Batch 12 没有稳定吞吐，也没有观测到 CUDA OOM。
