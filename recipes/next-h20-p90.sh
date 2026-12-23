#!/usr/bin/env bash
set -euo pipefail
VLLM_ENGINE_READY_TIMEOUT_S=1800 VLLM_USE_RUST_FRONTEND=1 OMP_NUM_THREADS=8 \
  vllm serve /home/weight/Qwen3.8-Flash-Next-FP8 \
  --served-model-name qwen38-flash-next --host 127.0.0.1 --port 28448 --tensor-parallel-size 2 \
  --data-parallel-size 2 --enable-expert-parallel --moe-backend deep_gemm \
  --gpu-memory-utilization 0.85 --kv-cache-dtype fp8 --attention-config.indexer_kv_dtype fp8 \
  --max-model-len 133120 --max-num-seqs 64 --max-num-batched-tokens 28672 --enable-auto-tool-choice \
  --tool-call-parser qwen3_coder --reasoning-parser qwen3 \
  --limit-mm-per-prompt '{"image":0,"video":0}' --enable-prefix-caching \
  --engram-config '{"cpu_offload":false,"embedding_across_dp":false}' --block-size 3200 \
  --prefix-match-unit 128
