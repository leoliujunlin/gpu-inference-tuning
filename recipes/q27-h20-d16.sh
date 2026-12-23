#!/usr/bin/env bash
set -euo pipefail
OMP_NUM_THREADS=4 MAX_JOBS=4 TORCHINDUCTOR_COMPILE_THREADS=3 \
  vllm serve /home/weight/Qwen3.8-27B-FP8 \
  --host 127.0.0.1 --port 28445 --served-model-name qwen38-27b --tensor-parallel-size 1 \
  --data-parallel-size 1 --max-model-len 18432 --enable-prefix-caching \
  --speculative-config '{"method": "mtp", "num_speculative_tokens": 4}' --language-model-only \
  --max-num-batched-tokens 8192 --gpu-memory-utilization 0.94 --prefix-match-unit 32 \
  --kv-cache-dtype fp8 --max-num-seqs 160 --attention-backend FLASHINFER
