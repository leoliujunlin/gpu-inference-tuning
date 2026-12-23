#!/usr/bin/env bash
set -euo pipefail
VLLM_HUMMING_MOE_GEMM_TYPE=indexed \
  vllm serve /home/weight/Qwen3.5-397B-A17B-FP8 \
  --host 127.0.0.1 --port 28438 --served-model-name qwen35-397b --tensor-parallel-size 1 \
  --data-parallel-size 8 --max-model-len 133120 --enable-prefix-caching --enable-expert-parallel \
  --api-server-count 4 \
  --speculative-config '{"method": "mtp", "num_speculative_tokens": 3, "use_local_argmax_reduction": true}' \
  --language-model-only --max-num-batched-tokens 2048 --gpu-memory-utilization 0.965 \
  --prefix-match-unit 64 --all2all-backend flashinfer_nvlink_one_sided --kv-cache-dtype fp8 \
  --moe-backend humming --max-num-seqs 64 --mamba-ssm-cache-dtype bfloat16 --renderer-num-workers 4 \
  --attention-backend FLASHINFER
