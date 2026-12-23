#!/usr/bin/env bash
set -euo pipefail
vllm serve /home/weight/Step-5-Preview \
  --host 127.0.0.1 --port 18250 --served-model-name step5 --api-server-count 1 \
  --tensor-parallel-size 4 --data-parallel-size 2 --enable-expert-parallel --data-parallel-backend mp \
  --distributed-executor-backend mp --disable-custom-all-reduce --max-model-len 133120 \
  --max-num-batched-tokens 32768 --max-num-seqs 64 --gpu-memory-utilization 0.96 \
  --no-enable-prefix-caching
