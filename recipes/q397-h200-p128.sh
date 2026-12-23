#!/usr/bin/env bash
set -euo pipefail
vllm serve /home/weight/Qwen3.5-397B-A17B-FP8 \
  --host 127.0.0.1 --port 18257 --served-model-name qwen35-397b-fp8 --tensor-parallel-size 2 \
  --data-parallel-size 4 --max-model-len 133120 --no-enable-prefix-caching --enable-expert-parallel \
  --api-server-count 1 --all2all-backend flashinfer_nvlink_one_sided
