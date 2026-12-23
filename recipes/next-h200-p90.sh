#!/usr/bin/env bash
set -euo pipefail
vllm serve /home/weight/Qwen3.8-Flash-Next-FP8 \
  --host 127.0.0.1 --port 18268 --served-model-name qwen38-flash-next-fp8 --tensor-parallel-size 2 \
  --data-parallel-size 1 --max-model-len 133120 --enable-prefix-caching --pipeline-parallel-size 4 \
  --enable-expert-parallel --api-server-count 1 --max-num-batched-tokens 18432 \
  --gpu-memory-utilization 0.85 --prefix-match-unit 64
