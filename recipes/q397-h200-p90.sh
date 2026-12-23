#!/usr/bin/env bash
set -euo pipefail
vllm serve /home/weight/Qwen3.5-397B-A17B-FP8 \
  --host 127.0.0.1 --port 18257 --served-model-name qwen35-397b-fp8 --tensor-parallel-size 2 \
  --data-parallel-size 1 --max-model-len 133120 --enable-prefix-caching --pipeline-parallel-size 4 \
  --enable-expert-parallel --api-server-count 1 --max-num-batched-tokens 26368 --prefix-match-unit 64
