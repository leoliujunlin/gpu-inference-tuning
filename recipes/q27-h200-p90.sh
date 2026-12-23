#!/usr/bin/env bash
set -euo pipefail
vllm serve /home/weight/Qwen3.8-27B \
  --host 127.0.0.1 --port 18259 --served-model-name qwen38-27b --tensor-parallel-size 1 \
  --data-parallel-size 1 --max-model-len 133120 --enable-prefix-caching --language-model-only \
  --max-num-batched-tokens 13184 --prefix-match-unit 64 --quantization fp8_per_block --enforce-eager
