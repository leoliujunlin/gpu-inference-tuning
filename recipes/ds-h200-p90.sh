#!/usr/bin/env bash
set -euo pipefail
VLLM_USE_V2_MODEL_RUNNER=1 VLLM_USE_DEEP_GEMM=1 VLLM_MOE_USE_DEEP_GEMM=1 \
  VLLM_ENGINE_READY_TIMEOUT_S=7200 VLLM_HUMMING_MOE_GEMM_TYPE=grouped \
  vllm serve /models/model \
  --served-model-name deepseek-v4.1-flash --host 127.0.0.1 --port 18133 --trust-remote-code \
  --language-model-only --tokenizer-mode deepseek_v41 --data-parallel-size 8 --tensor-parallel-size 1 \
  --enable-expert-parallel --all2all-backend allgather_reducescatter --kv-cache-dtype fp8 \
  --gpu-memory-utilization 0.88 --max-model-len 1048576 --max-num-batched-tokens 26624 \
  --max-num-seqs 32 --enable-chunked-prefill --async-scheduling --swa-bounded-replay \
  --enable-prefix-caching --compilation-config '{"cudagraph_mode":"FULL_AND_PIECEWISE"}' \
  --engram-config '{"cpu_offload":false,"embedding_across_dp":true,"dp_shared_memory":false}' \
  --renderer-num-workers 4 --enable-eplb \
  --eplb-config '{"num_redundant_experts":0,"window_size":12,"step_interval":128,"use_async":false,"communicator":"torch_nccl","log_balancedness":true,"log_balancedness_interval":8}'
