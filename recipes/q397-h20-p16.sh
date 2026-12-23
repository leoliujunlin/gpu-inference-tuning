#!/usr/bin/env bash
set -euo pipefail
vllm serve /home/weight/Qwen3.5-397B-A17B-FP8 \
  --host 127.0.0.1 --port 28439 --served-model-name qwen35-397b --tensor-parallel-size 4 \
  --data-parallel-size 1 --max-model-len 133120 --no-enable-prefix-caching --enable-expert-parallel \
  --api-server-count 1 --pipeline-parallel-size 2 --language-model-only --max-num-batched-tokens 16384 \
  --gpu-memory-utilization 0.92 --moe-backend deep_gemm --max-num-seqs 32
