#!/usr/bin/env bash
# Reproduce every paired ratio in reports/engine_paths.md.
#
# Each run loads the pipeline once and alternates two arms inside that one
# process, so every number it prints is a ratio measured on the same GPU state
# (see the docstring of paired_bench.py for why cross-run ratios are not used).
#
# Cost, roughly: 2 to 4 minutes per pair on a 5060 Laptop. Engine arms rebuild
# from the on-disk cache on every switch (8 to 20 s, outside the timed cell).
set -eu
cd "$(dirname "$0")/.."

run() {
  local name=$1 variants=$2 rounds=$3
  echo "== $name"
  bash run.sh trt profiling.paired_bench --variants "$variants" --rounds "$rounds" --discard 1 \
    --output "reports/evidence/paired/$name"
}

run dit     baseline,trt     4
run compile baseline,compile 4
run vol     baseline,trtvol  3
run full    baseline,trtfull 3
run band    baseline,trtband 3
