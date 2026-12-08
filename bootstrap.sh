#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
source_rev=f8db63096c8282cb27354314d896feba5ba6ff8a
weight_rev=f90a0f7df7d5e6f71109cf333f6a95a0ae3194a6
hf_base=${HF_ENDPOINT:-https://hf-mirror.com}
weight_base="$hf_base/tencent/Hunyuan3D-2mini/resolve/$weight_rev/hunyuan3d-dit-v2-mini"
mkdir -p .assets/upstream .assets/weights assets
fetch() {
  if [[ ! -s "$2" ]]; then
    curl -fLsS --retry 2 --connect-timeout 12 "$1" -o "$2.part"
    mv "$2.part" "$2"
  fi
}
python3 tools/fetch_source.py "$source_rev" .assets/upstream
cp .assets/upstream/assets/example_images/004.png assets/reference.png
fetch "$weight_base/config.yaml" .assets/weights/config.yaml
if [[ -n ${WEIGHTS_FILE:-} ]]; then
  cp "$WEIGHTS_FILE" .assets/weights/model.fp16.safetensors.part
  mv .assets/weights/model.fp16.safetensors.part .assets/weights/model.fp16.safetensors
else
  fetch "$weight_base/model.fp16.safetensors?download=true" .assets/weights/model.fp16.safetensors
fi
printf '%s  %s\n' 3cc66f3bea33e4062b7dbc875ffe1d70c4888914aec3e91b60f94e9bd01b522b \
  .assets/weights/model.fp16.safetensors | sha256sum --check
