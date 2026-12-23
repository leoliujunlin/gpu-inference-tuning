#!/usr/bin/env bash
set -euo pipefail
VLLM_USE_V2_MODEL_RUNNER=1 VLLM_ENGINE_READY_TIMEOUT_S=2700 \
  vllm serve /models/model \
  --served-model-name v41 --host 127.0.0.1 --port 28419 --trust-remote-code --language-model-only \
  --tokenizer-mode deepseek_v41 --tensor-parallel-size 8 --data-parallel-size 1 \
  --enable-expert-parallel --all2all-backend allgather_reducescatter --kv-cache-dtype fp8 \
  --gpu-memory-utilization 0.92 --max-model-len 133120 --max-num-batched-tokens 24576 \
  --max-num-seqs 32 --enable-chunked-prefill --async-scheduling --no-enable-prefix-caching \
  --swa-bounded-replay --compilation-config '{"cudagraph_mode": "FULL_AND_PIECEWISE"}'
