#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
image=${PROJECT_IMAGE:-codex-3d-inference:local}
gpu=(--gpus all)
if [[ -e /dev/dxg && -d /usr/lib/wsl ]]; then
  gpu=(--device /dev/dxg -v /usr/lib/wsl:/usr/lib/wsl:ro -e LD_LIBRARY_PATH=/usr/lib/wsl/lib)
fi
case ${1:-serve} in
  build)
    base=${BASE_IMAGE:-pytorch/pytorch:2.11.0-cuda12.8-cudnn9-runtime}
    if [[ -z ${BASE_IMAGE:-} ]] && docker image inspect p6-serving:gpu >/dev/null 2>&1; then
      base=p6-serving:gpu
    fi
    exec docker build --build-arg "BASE_IMAGE=$base" \
      --build-arg "PIP_INDEX_URL=${PIP_INDEX_URL:-https://pypi.org/simple}" -t "$image" -f docker/Dockerfile . ;;
  serve) exec docker run --rm --name codex-3d-inference -p 127.0.0.1:18200:8000 \
    "${gpu[@]}" -e MODEL_VARIANT -e GPU_BUDGET_MIB -e MAX_BATCH_SIZE -e QUEUE_LIMIT -e BATCH_WAIT_MS \
    -v "$PWD:/project" "$image" uvicorn serving.api:app --host 0.0.0.0 --port 8000 ;;
  serve-trt)
    export MODEL_VARIANT=${MODEL_VARIANT:-trtfull}
    export MAX_BATCH_SIZE=${MAX_BATCH_SIZE:-1}
    exec bash ./run.sh trt uvicorn serving.api:app --host 127.0.0.1 --port 18200 ;;
  trt)
    # TensorRT 路径要另一个镜像（多装 tensorrt/onnx wheel）和宿主机的 libnvinfer。
    # wheel 只有 Python 绑定，so 还得从 $TRT_ROOT/lib 挂进来，见 reports/engine_paths.md。
    trt_root=${TRT_ROOT:-$HOME/tools/TensorRT-11.4.0.106}
    trt_image=${PROJECT_IMAGE:-codex-3d-inference:trt}
    libs=/opt/trt/lib
    profile_env=()
    if [[ -n ${PROFILE_LD_PRELOAD:-} ]]; then
      profile_env=(-e "LD_PRELOAD=$PROFILE_LD_PRELOAD")
    fi
    [[ -e /dev/dxg && -d /usr/lib/wsl ]] && libs=/usr/lib/wsl/lib:$libs
    shift
    # 镜像里的 app 用户是 uid 10001，宿主挂进来的目录写不进去；换 uid 又会让
    # --user 装的包掉出 sys.path（PIL 就没了）。所以缓存放进 /project（drvfs 谁都能写），
    # 位置在 .engine-cache/3d-dit，已加入 .gitignore。
    exec docker run --rm --network host "${gpu[@]}" \
      "${profile_env[@]}" \
      -v "$trt_root:/opt/trt:ro" -e LD_LIBRARY_PATH="$libs" -e TRT_ROOT=/opt/trt \
      -e ENGINE_DIR=/project/.engine-cache/3d-dit -e VARIANT -e TRT_DETERMINISTIC \
      -e MODEL_VARIANT -e GPU_BUDGET_MIB -e MAX_BATCH_SIZE -e QUEUE_LIMIT -e BATCH_WAIT_MS -e MESH_OUTPUT \
      -v "$PWD:/project" -w /project "$trt_image" "$@" ;;
  *) exec docker run --rm --network host "${gpu[@]}" -v "$PWD:/project" "$image" "$@" ;;
esac
