#!/usr/bin/env bash
set -euo pipefail
VLLM_USE_V2_MODEL_RUNNER=1 VLLM_ENGINE_READY_TIMEOUT_S=2700 VLLM_HUMMING_MOE_GEMM_TYPE=indexed \
  VLLM_DEEPEP_V2_ALLOW_HYBRID_MODE=0 EP_DISABLE_GIN=1 \
  vllm serve /models/model \
  --served-model-name v41 --host 127.0.0.1 --port 28419 --trust-remote-code --language-model-only \
  --tokenizer-mode deepseek_v41 --tensor-parallel-size 1 --data-parallel-size 8 \
  --enable-expert-parallel --all2all-backend deepep_v2 --kv-cache-dtype fp8 \
  --gpu-memory-utilization 0.965 --max-model-len 133120 --max-num-batched-tokens 1024 \
  --max-num-seqs 80 --enable-chunked-prefill --async-scheduling --enable-prefix-caching \
  --no-swa-bounded-replay --compilation-config '{"cudagraph_mode": "FULL_AND_PIECEWISE"}' \
  --renderer-num-workers 4 --attention-backend FLASHMLA_SPARSE_DSV41 --reasoning-parser deepseek_v41 \
  --tool-call-parser deepseek_v41 --enable-auto-tool-choice \
  --speculative-config '{"method": "dspark", "num_speculative_tokens": 3, "draft_sample_method": "probabilistic", "rejection_sample_method": "block", "enable_adaptive_verification": false}'
