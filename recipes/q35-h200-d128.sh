#!/usr/bin/env bash
set -euo pipefail
vllm serve /home/weight/Qwen3.6-35B-A3B-FP8 \
  --host 127.0.0.1 --port 18260 --served-model-name qwen36-35b-fp8 --tensor-parallel-size 1 \
  --data-parallel-size 1 --max-model-len 133120 --enable-prefix-caching --language-model-only \
  --prefix-match-unit 64
