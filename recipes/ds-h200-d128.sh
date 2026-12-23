#!/usr/bin/env bash
set -euo pipefail
VLLM_USE_V2_MODEL_RUNNER=1 VLLM_USE_DEEP_GEMM=1 VLLM_MOE_USE_DEEP_GEMM=1 \
  VLLM_ENGINE_READY_TIMEOUT_S=7200 VLLM_HUMMING_MOE_GEMM_TYPE=indexed EP_DISABLE_GIN=1 \
  vllm serve /models/model \
  --served-model-name deepseek-v4.1-flash --host 127.0.0.1 --port 18133 --trust-remote-code \
  --language-model-only --tokenizer-mode deepseek_v41 --data-parallel-size 8 --tensor-parallel-size 1 \
  --enable-expert-parallel --all2all-backend deepep_v2 --kv-cache-dtype fp8 \
  --gpu-memory-utilization 0.96 --max-model-len 1048576 --max-num-batched-tokens 1024 \
  --max-num-seqs 42 --enable-chunked-prefill --async-scheduling --no-swa-bounded-replay \
  --enable-prefix-caching --reasoning-parser deepseek_v41 --tool-call-parser deepseek_v41 \
  --enable-auto-tool-choice \
  --speculative-config '{"method":"dspark","num_speculative_tokens":5,"draft_sample_method":"probabilistic","rejection_sample_method":"block","enable_adaptive_verification":false}' \
  --compilation-config '{"cudagraph_mode":"FULL_AND_PIECEWISE"}' \
  --attention-backend FLASHMLA_SPARSE_DSV41 --renderer-num-workers 4
