#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
image=${PROJECT_IMAGE:-codex-3d-inference:local}
gpu=(--gpus all)
if [[ -e /dev/dxg ]]; then
  gpu=(--device /dev/dxg -v /usr/lib/wsl:/usr/lib/wsl:ro -e LD_LIBRARY_PATH=/usr/lib/wsl/lib)
fi
mkdir -p runs/nsight
case ${1:-systems} in
  systems)
    host=${NSYS_HOME:-/opt/nvidia/nsight-systems/2024.6.2}
    docker run --rm "${gpu[@]}" --cap-add SYS_PTRACE -v "$PWD:/project" -v "$host:/profiler:ro" \
      --entrypoint /profiler/target-linux-x64/nsys "$image" profile --trace cuda,nvtx,osrt --sample none --cpuctxsw none \
      --force-overwrite true -o runs/nsight/baseline python -m benchmarks.inference_benchmark \
      --warmup 0 --repeats 1 --output runs/nsight/inference ;;
  compute)
    host=${NCU_HOME:-/opt/nvidia/nsight-compute/2025.1.1}
    docker run --rm "${gpu[@]}" -v "$PWD:/project" -v "$host:/profiler:ro" \
      --entrypoint /profiler/ncu "$image" --target-processes all --launch-count 1 \
      --kernel-name 'regex:(_online_attention|_ada_layernorm|_gather_mean)' \
      --section SpeedOfLight --section SpeedOfLight_RooflineChart \
      --force-overwrite -o runs/nsight/kernels python -m benchmarks.kernel_benchmark \
      --sizes 512 --repeats 6 --output runs/nsight/kernel-benchmark.csv ;;
  *) exit 2 ;;
esac
