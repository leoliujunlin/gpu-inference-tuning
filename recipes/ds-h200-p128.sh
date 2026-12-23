#!/usr/bin/env bash
set -euo pipefail
VLLM_USE_V2_MODEL_RUNNER=1 VLLM_USE_DEEP_GEMM=1 VLLM_MOE_USE_DEEP_GEMM=1 \
  VLLM_ENGINE_READY_TIMEOUT_S=7200 \
  vllm serve /models/model \
  --served-model-name deepseek-v4.1-flash --host 127.0.0.1 --port 18133 --trust-remote-code \
  --language-model-only --tokenizer-mode deepseek_v41 --data-parallel-size 8 --tensor-parallel-size 1 \
  --enable-expert-parallel --all2all-backend allgather_reducescatter --kv-cache-dtype fp8 \
  --gpu-memory-utilization 0.82 --max-model-len 1048576 --max-num-batched-tokens 32768 \
  --max-num-seqs 32 --enable-chunked-prefill --async-scheduling --swa-bounded-replay \
  --no-enable-prefix-caching --compilation-config '{"cudagraph_mode":"FULL_AND_PIECEWISE"}'
