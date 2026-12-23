#!/usr/bin/env bash
set -euo pipefail
VLLM_PP_LAYER_PARTITION=24,25,25,18 \
  vllm serve /home/weight/Step-5-Preview \
  --host 127.0.0.1 --port 18250 --served-model-name step5 --api-server-count 1 --trust-remote-code \
  --prefix-cache-retention-interval 2048 --pipeline-parallel-size 4 --enforce-eager \
  --tensor-parallel-size 2 --data-parallel-size 1 --enable-expert-parallel --data-parallel-backend mp \
  --distributed-executor-backend mp --max-model-len 1048576 --max-num-batched-tokens 13120 \
  --max-num-seqs 256 --gpu-memory-utilization 0.90 --enable-prefix-caching
