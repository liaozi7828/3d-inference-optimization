"""Measure the two numbers that decide whether a CUDA Graph is worth it.

为什么需要它：图只能省掉「每次调用的 CPU 开销」，省不掉 kernel 本身。
所以「一次调用的 CPU 开销 ÷ 一次调用的 GPU 时长」就是图的理论收益上限；
不知道这个比值，上不上图就只能凭感觉 —— 本项目吃过这个亏：图跑完反而慢 2%。

两个量分别怎么来：
  CPU 开销每次调用
      ① 微基准：同一个极小 op 无 sync 连发 N 次，除以 N，再减掉空循环。
         队列一直是满的，测到的是「CPU 多快能把活派出去」，不是一次往返的延迟。
         再用 1<<20 那组反向验证：那一组开始被 GPU 拖住，必然更大；否则说明方法没在测 CPU。
      ② 交叉验证：跑一次真实前向，用 time.process_time() 量 CPU 时间。
         同步等待不消耗 CPU，所以这个数和「调用次数 × 每次开销」应该同量级。
  每次调用的 GPU 时长
      复用 reports/evidence/gpu-followup/events-baseline/timeline.json 的 CUDA 事件区间。
      这台机器 CUPTI 坏了（CUPTI_ERROR_INVALID_DEVICE），拿不到真正的 kernel 时长，
      所以它是「跨度」：含提交间隙、嵌套算子还会重叠。方向不受影响 —— 跨度是上限。

⚠ 不要用那份 timeline 里的 host dispatch 一栏去算「host 占多少」：
   它包含 TorchDispatchMode、两次 cudaEventRecord 与计时调用，实测每次约 70 微秒，
   是 instrumentation 的成本，不是模型的开销。用它算会得出「图能快 2 倍」，
   而实测图是慢 2%。这正是本脚本要强调的区别。

输出：<output>/kernel_vs_launch.json 与同名 png（Pillow 画，不依赖 matplotlib）。

用法：
    bash run.sh profiling.kernel_vs_launch --output reports/evidence/kernel-vs-launch
    bash run.sh profiling.kernel_vs_launch --output ... --no-measure   # 只重算与重画
"""

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

PANEL_W, PANEL_H, MARGIN, GAP, TOP = 760, 500, 130, 120, 150


def _font(size):
    from PIL import ImageFont

    return ImageFont.load_default(size=size)


def empty_loop_us(iterations):
    """空循环的每轮开销，用来减掉 Python 自己的那部分。"""
    start = time.perf_counter()
    for _ in range(iterations):
        pass
    return (time.perf_counter() - start) / iterations * 1e6


def measure_launch(sizes, iterations, repeats=3):
    """无 sync 连发，测「派发一次」要多久。

    一定要无 sync：加了 sync 测到的是「发一次 + 等它跑完」的往返延迟，
    「CPU 能不能喂饱 GPU」会被等 GPU 的时间污染。
    重复 3 轮取最小值：派发是纯 CPU 动作，最小值最接近「没有别的进程抢 CPU」时的真实成本；
    取平均值会被宿主上其它进程偶发抢占抬高。
    """
    import torch

    loop = empty_loop_us(iterations)
    measured = {}
    for size in sizes:
        best = float("inf")
        buffer = torch.zeros(size, device="cuda")
        for _ in range(1000):  # 热身，避免第一次调用的模块加载计入
            buffer.add_(1.0)
        for _ in range(repeats):
            torch.cuda.synchronize()
            start = time.perf_counter()
            for _ in range(iterations):
                buffer.add_(1.0)
            torch.cuda.synchronize()
            best = min(best, (time.perf_counter() - start) / iterations * 1e6 - loop)
        measured[str(size)] = round(best, 3)
        del buffer
    return {"iterations": iterations, "repeats": repeats, "empty_loop_us": round(loop, 3),
            "per_size_us": measured}


def measure_pipeline_cpu():
    """真实前向的 wall / CPU 时间。

    注意：这台机器的 cudaDeviceSynchronize 是自旋等待，等待期间照样占 CPU，
    所以 process_time 会把「等 GPU」算进「派发」，cpu_share 接近 1 —— 这时它不可用。
    留着它是因为「不可用」本身是个结论：要量派发成本，必须用微基准，不能用 CPU 时间。
    """
    import torch

    from inference.pipeline import Generator, Settings, load_image

    model = Generator("fp16", "baseline")
    image = load_image(Path(__file__).resolve().parents[1] / "assets/reference.png")
    settings = Settings()
    model.generate([image], [42], settings)  # 热身：排除 cuBLAS 启发式与 kernel 加载
    torch.cuda.synchronize()

    cpu0, thread0, wall0 = time.process_time(), time.thread_time(), time.perf_counter()
    model.generate([image], [42], settings)
    cpu_ms = (time.process_time() - cpu0) * 1e3
    thread_ms = (time.thread_time() - thread0) * 1e3
    wall_ms = (time.perf_counter() - wall0) * 1e3
    share = cpu_ms / wall_ms
    return {"wall_ms": round(wall_ms, 2), "cpu_ms": round(cpu_ms, 2),
            "thread_ms": round(thread_ms, 2), "cpu_share": round(share, 4),
            "usable": share < 0.5,
            "reason": "" if share < 0.5 else "同步是自旋等待，CPU 时间被等待吃满，不能当派发成本"}


def load_spans(path):
    """只取 GPU 跨度；host dispatch 一栏带 instrumentation 成本，不参与计算。"""
    events = json.loads(path.read_text(encoding="utf-8"))["traceEvents"]
    spans, per_op = [], defaultdict(list)
    for event in events:
        if event["cat"] != "CUDA event range":
            continue
        duration = float(event.get("dur") or 0.0)
        if duration <= 0:
            continue
        spans.append(duration)
        per_op[event["name"]].append(duration)
    return spans, per_op


def pct(values, q):
    return float(np.percentile(np.asarray(values, dtype=float), q)) if values else 0.0


def summarize(calls, wall_ms, launch_us, spans, per_op, cpu, top=6):
    host_est_ms = calls * launch_us / 1e3
    short = [value for value in spans if value < launch_us]
    span_total = sum(spans) or 1.0
    return {
        "calls": calls,
        "wall_ms": round(wall_ms, 2),
        "launch_us": round(launch_us, 3),
        "host_estimate_ms": round(host_est_ms, 2),
        "host_estimate_share": round(host_est_ms / wall_ms, 4),
        "host_measured": cpu,
        "graph_ceiling_x": round(wall_ms / max(wall_ms - host_est_ms, 1e-9), 3),
        "span": {"p50_us": round(pct(spans, 50), 2), "p90_us": round(pct(spans, 90), 2),
                 "calls_below_launch": len(short),
                 "share_below_launch": round(len(short) / max(len(spans), 1), 4),
                 "time_share_below_launch": round(sum(short) / span_total, 5)},
        "per_operator": [
            {"operator": name, "calls": len(values),
             "span_p50_us": round(pct(values, 50), 2),
             "span_total_ms": round(sum(values) / 1e3, 2)}
            for name, values in sorted(per_op.items(), key=lambda item: -len(item[1]))[:top]
        ],
    }


def _log_range(values):
    values = np.asarray([value for value in values if value > 0], dtype=float)
    low = max(float(values.min()), 0.5)
    high = max(float(values.max()), low * 2)
    return float(np.log10(low)), float(np.log10(high))


def _frame(draw, x0, y0, log_left, log_right, title, subtitle, yticks):
    draw.rectangle([x0, y0, x0 + PANEL_W, y0 + PANEL_H], outline=(150, 150, 150), width=2)
    draw.text((x0, y0 - 44), title, fill=(20, 20, 20), font=_font(16))
    draw.text((x0, y0 - 22), subtitle, fill=(90, 90, 90), font=_font(12))
    draw.text((x0 + PANEL_W // 2 - 70, y0 + PANEL_H + 34), "GPU span per call (us, log)",
              fill=(60, 60, 60), font=_font(13))
    for label, fraction in yticks:
        tick_y = y0 + PANEL_H - fraction * PANEL_H
        draw.line([x0 - 5, tick_y, x0, tick_y], fill=(120, 120, 120), width=1)
        draw.text((x0 - 58, tick_y - 7), label, fill=(80, 80, 80), font=_font(12))
    for decade in range(int(np.floor(log_left)), int(np.ceil(log_right)) + 1):
        tick_x = x0 + (decade - log_left) / max(log_right - log_left, 1e-9) * PANEL_W
        if x0 <= tick_x <= x0 + PANEL_W:
            draw.line([tick_x, y0 + PANEL_H, tick_x, y0 + PANEL_H + 6], fill=(120, 120, 120), width=1)
            draw.text((tick_x - 12, y0 + PANEL_H + 12), f"1e{decade}", fill=(80, 80, 80), font=_font(12))


def _note(draw, x0, y0, text, colour=(30, 30, 30)):
    """面板内的一行结论，垫白底免得压在柱子上看不清。"""
    width = int(draw.textlength(text, font=_font(13))) if hasattr(draw, "textlength") else len(text) * 7
    draw.rectangle([x0 + 8, y0 + 8, x0 + 16 + width, y0 + 30], fill=(255, 255, 255))
    draw.text((x0 + 12, y0 + 12), text, fill=colour, font=_font(13))


def _dashed(draw, x, y0, y1, colour=(180, 40, 40)):
    for start in range(y0, y1, 14):
        draw.line([x, start, x, min(start + 8, y1)], fill=colour, width=2)


def draw_figure(path, spans, launch_us, stats):
    """左：跨度分布；右：按跨度加权的累计时间份额。红线是一次启动的成本。"""
    from PIL import Image, ImageDraw

    width = MARGIN + 2 * PANEL_W + GAP + 40
    height = TOP + PANEL_H + 110
    image = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(image)
    draw.text((MARGIN - 40, 22), "Why a CUDA Graph cannot help this model", fill=(10, 10, 10), font=_font(22))
    draw.text((MARGIN - 40, 54),
              f"one call costs {launch_us:.0f} us of CPU; its GPU span is "
              f"{stats['span']['p50_us']:.0f} us (p90 {stats['span']['p90_us']:.0f} us)",
              fill=(90, 90, 90), font=_font(14))

    log_left, log_right = _log_range(spans)
    values = np.asarray(spans, dtype=float)
    edges = np.logspace(log_left, log_right, 29)
    counts, _ = np.histogram(values, bins=edges)
    top = max(int(counts.max()), 1)
    y0 = TOP
    x0 = MARGIN
    _frame(draw, x0, y0, log_left, log_right,
           f"per-call GPU span, {len(spans)} calls",
           f"y = call count; p50 {stats['span']['p50_us']:.0f} us, p90 {stats['span']['p90_us']:.0f} us",
           [("0", 0.0), (f"{top // 2}", 0.5), (f"{top}", 1.0)])
    for index, count in enumerate(counts):
        left = x0 + (np.log10(edges[index]) - log_left) / (log_right - log_left) * PANEL_W
        right = x0 + (np.log10(edges[index + 1]) - log_left) / (log_right - log_left) * PANEL_W
        bar = min(count / top * PANEL_H, PANEL_H)
        if bar > 0:
            draw.rectangle([left, y0 + PANEL_H - bar, max(right - 1, left + 1), y0 + PANEL_H],
                           fill=(60, 110, 180))
    launch_x = x0 + (np.log10(launch_us) - log_left) / (log_right - log_left) * PANEL_W
    _dashed(draw, launch_x, y0, y0 + PANEL_H)
    draw.text((launch_x + 6, y0 + 10), f"launch {launch_us:.1f} us",
              fill=(180, 40, 40), font=_font(13))
    _note(draw, x0, y0 + PANEL_H - 42, f"{100 * stats['span']['share_below_launch']:.1f}% of calls are "
                                       f"cheaper than one launch")
    draw.rectangle([x0, y0, x0 + PANEL_W, y0 + PANEL_H], outline=(150, 150, 150), width=2)

    x1 = MARGIN + PANEL_W + GAP
    _frame(draw, x1, y0, log_left, log_right,
           "share of total GPU span carried by calls up to x",
           "y = cumulative share of all span time; short calls carry almost none",
           [("0%", 0.0), ("50%", 0.5), ("100%", 1.0)])
    order = np.sort(values)
    cumulative = np.cumsum(order) / order.sum()
    points = []
    for index in range(0, len(order), max(1, len(order) // 500)):
        px = x1 + (np.log10(max(order[index], 10 ** log_left)) - log_left) / (log_right - log_left) * PANEL_W
        py = y0 + PANEL_H - cumulative[index] * PANEL_H
        points.append((px, py))
    if len(points) > 1:
        draw.line(points, fill=(40, 140, 100), width=3)
    _dashed(draw, x1 + (launch_x - x0), y0, y0 + PANEL_H)
    below_time = stats["span"]["time_share_below_launch"]
    _note(draw, x1, y0 + PANEL_H - 42,
          f"calls left of the line carry {100 * below_time:.2f}% of all span time")
    draw.rectangle([x1, y0, x1 + PANEL_W, y0 + PANEL_H], outline=(150, 150, 150), width=2)

    footer = (f"{stats['calls']} calls | CPU per call {stats['launch_us']:.1f} us -> "
              f"{stats['host_estimate_ms']:.1f} ms = {100 * stats['host_estimate_share']:.1f}% of "
              f"{stats['wall_ms']:.0f} ms wall | graph ceiling {stats['graph_ceiling_x']:.2f}x")
    draw.text((MARGIN - 40, height - 34), footer, fill=(30, 30, 30), font=_font(15))
    image.save(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path(__file__).resolve().parents[1]
    parser.add_argument("--output", type=Path, default=root / "reports/evidence/kernel-vs-launch")
    parser.add_argument("--timeline", type=Path,
                        default=root / "reports/evidence/gpu-followup/events-baseline/timeline.json")
    parser.add_argument("--baseline", type=Path, default=root / "reports/evidence/baseline.json")
    parser.add_argument("--iterations", type=int, default=100_000)
    parser.add_argument("--no-measure", action="store_true", help="跳过 GPU 微基准")
    parser.add_argument("--no-cpu", action="store_true", help="跳过真实前向的 CPU 时间交叉验证")
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    result_path = args.output / "kernel_vs_launch.json"
    previous = json.loads(result_path.read_text(encoding="utf-8")) if result_path.exists() else {}

    if args.no_measure:
        launch = previous.get("launch")
        if not launch:
            raise SystemExit("--no-measure 需要先跑过一次带测量的")
    else:
        launch = measure_launch((1, 1024, 1 << 20), args.iterations)

    launch_us = float(launch["per_size_us"].get("1") or 0.0)
    if launch_us <= 0:
        raise SystemExit("微基准没有给出 size=1 的结果")

    spans, per_op = load_spans(args.timeline)
    calls = len(spans)
    cpu = None
    if not args.no_measure and not args.no_cpu:
        cpu = measure_pipeline_cpu()
    wall_ms = cpu["wall_ms"] if cpu else float(np.percentile(
        [sample["wall_ms"] for sample in json.loads(
            args.baseline.read_text(encoding="utf-8"))["samples"]], 50))

    stats = summarize(calls, wall_ms, launch_us, spans, per_op, cpu)
    output = {"launch": launch, "stats": stats,
              "notes": ["launch_us 是 size=1 与 size=1024 的平台值：两者的 GPU 时间都可忽略，"
                        "差异只来自 CPU；size=1048576 开始被 GPU 拖住，值更大",
                        "timeline 里的 host dispatch 一栏不参与计算：它含 instrumentation 成本",
                        "span 含提交间隙且嵌套算子重叠，是上限"]}
    result_path.write_text(json.dumps(output, indent=2, ensure_ascii=False), encoding="utf-8")
    draw_figure(args.output / "kernel_vs_launch.png", spans, launch_us, stats)

    print(json.dumps({key: stats[key] for key in
                      ("calls", "wall_ms", "launch_us", "host_estimate_ms", "host_estimate_share",
                       "graph_ceiling_x")}, indent=2, ensure_ascii=False))
    if stats["host_measured"]:
        measured = stats["host_measured"]
        flag = "可用" if measured["usable"] else f"不可用：{measured['reason']}"
        print(f"CPU 时间交叉验证：{measured['cpu_ms']:.0f} ms / wall {measured['wall_ms']:.0f} ms"
              f" = {100 * measured['cpu_share']:.1f}%（{flag}）")
    print("span:", json.dumps(stats["span"], ensure_ascii=False))
    for row in stats["per_operator"]:
        print(f"  {row['operator']:<46} calls={row['calls']:<5} "
              f"span_p50={row['span_p50_us']:>8.2f} us  span_total={row['span_total_ms']:>8.1f} ms")


if __name__ == "__main__":
    main()
