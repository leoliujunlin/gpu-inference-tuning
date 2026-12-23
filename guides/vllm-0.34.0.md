# vLLM 0.34.0 阶段 · H200 / H20 基础部署脚本

先选 P 或 D 节点，再按模型和卡型选用基础命令。128K 指输入长度。

- 默认使用 vLLM 0.34.0，例外随脚本标明。按命令中的路径挂载权重，按卡数分配可见 GPU，并检查监听地址和端口。
- 基础版无需自定义扩展。涉及扩展时选用原生配置或去掉观测模块，复现实测推荐请用对应的完整启动环境。
- 每条脚本启动一个独立实例。跨节点 PD 需配置 KV 传输和路由，单机混部需另行验证。

## P 节点 · 128K 90% cache纯P

开启前缀缓存。约 90% 命中需要共享前缀和预热。

### DeepSeek-V4.1-Flash-1017

**H200 × 8** · TP1/DP8/EP8 · 共享内存 64 GiB · 待继续调优后更新

```bash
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
```

**H20 × 8** · TP1/DP8/EP8

```bash
VLLM_USE_V2_MODEL_RUNNER=1 VLLM_ENGINE_READY_TIMEOUT_S=2700 \
  vllm serve /models/model \
  --served-model-name v41 --host 127.0.0.1 --port 28419 --trust-remote-code --language-model-only \
  --tokenizer-mode deepseek_v41 --tensor-parallel-size 1 --data-parallel-size 8 \
  --enable-expert-parallel --all2all-backend allgather_reducescatter --kv-cache-dtype fp8 \
  --gpu-memory-utilization 0.92 --max-model-len 133120 --max-num-batched-tokens 28672 \
  --max-num-seqs 32 --enable-chunked-prefill --async-scheduling --enable-prefix-caching \
  --swa-bounded-replay --compilation-config '{"cudagraph_mode": "FULL_AND_PIECEWISE"}'
```

### Qwen3.5-397B-A17B

**H200 × 8** · TP2/PP4/EP2

```bash
vllm serve /home/weight/Qwen3.5-397B-A17B-FP8 \
  --host 127.0.0.1 --port 18257 --served-model-name qwen35-397b-fp8 --tensor-parallel-size 2 \
  --data-parallel-size 1 --max-model-len 133120 --enable-prefix-caching --pipeline-parallel-size 4 \
  --enable-expert-parallel --api-server-count 1 --max-num-batched-tokens 26368 --prefix-match-unit 64
```

**H20 × 8** · TP8

```bash
vllm serve /home/weight/Qwen3.5-397B-A17B-FP8 \
  --host 127.0.0.1 --port 28439 --served-model-name qwen35-397b --tensor-parallel-size 8 \
  --data-parallel-size 1 --max-model-len 133120 --enable-prefix-caching --language-model-only \
  --max-num-batched-tokens 32768 --gpu-memory-utilization 0.92 --prefix-match-unit 32 \
  --kv-cache-dtype fp8 --moe-backend deep_gemm --max-num-seqs 32
```

### Qwen3.6-35B-A3B

**H200 × 1** · TP1 · 待继续调优后更新

```bash
vllm serve /home/weight/Qwen3.6-35B-A3B-FP8 \
  --host 127.0.0.1 --port 18260 --served-model-name qwen36-35b-fp8 --tensor-parallel-size 1 \
  --data-parallel-size 1 --max-model-len 133120 --enable-prefix-caching --language-model-only \
  --prefix-match-unit 64
```

**H20 × 1** · TP1

```bash
OMP_NUM_THREADS=4 MAX_JOBS=4 TORCHINDUCTOR_COMPILE_THREADS=3 \
  vllm serve /home/weight/Qwen3.6-35B-A3B-FP8 \
  --host 127.0.0.1 --port 28443 --served-model-name qwen36-35b --tensor-parallel-size 1 \
  --data-parallel-size 1 --max-model-len 133120 --enable-prefix-caching --language-model-only \
  --max-num-batched-tokens 32768 --gpu-memory-utilization 0.94 --prefix-match-unit 32 \
  --kv-cache-dtype fp8 --max-num-seqs 96 --attention-backend FLASHINFER
```

### Qwen3.8-27B

**H200 × 1** · TP1 · 待继续调优后更新

```bash
vllm serve /home/weight/Qwen3.8-27B \
  --host 127.0.0.1 --port 18259 --served-model-name qwen38-27b --tensor-parallel-size 1 \
  --data-parallel-size 1 --max-model-len 133120 --enable-prefix-caching --language-model-only \
  --max-num-batched-tokens 13184 --prefix-match-unit 64 --quantization fp8_per_block --enforce-eager
```

**H20 × 1** · TP1

```bash
OMP_NUM_THREADS=4 MAX_JOBS=4 TORCHINDUCTOR_COMPILE_THREADS=3 \
  vllm serve /home/weight/Qwen3.8-27B-FP8 \
  --host 127.0.0.1 --port 28447 --served-model-name qwen38-27b --tensor-parallel-size 1 \
  --data-parallel-size 1 --max-model-len 133120 --enable-prefix-caching --language-model-only \
  --max-num-batched-tokens 32768 --gpu-memory-utilization 0.94 --prefix-match-unit 32 \
  --kv-cache-dtype fp8 --max-num-seqs 96 --attention-backend FLASHINFER
```

### Qwen3.8-Flash-Next

**H200 × 8** · TP2/PP4/EP2

```bash
vllm serve /home/weight/Qwen3.8-Flash-Next-FP8 \
  --host 127.0.0.1 --port 18268 --served-model-name qwen38-flash-next-fp8 --tensor-parallel-size 2 \
  --data-parallel-size 1 --max-model-len 133120 --enable-prefix-caching --pipeline-parallel-size 4 \
  --enable-expert-parallel --api-server-count 1 --max-num-batched-tokens 18432 \
  --gpu-memory-utilization 0.85 --prefix-match-unit 64
```

**H200 × 4** · TP2/DP2/EP4 · vLLM 0.33.0 · 四卡历史实测

```bash
VLLM_USE_RUST_FRONTEND=1 OMP_NUM_THREADS=8 \
  vllm serve /home/weight/Qwen3.8-Flash-Next-FP8 \
  --served-model-name qwen38-flash-next --host 127.0.0.1 --port 18190 --tensor-parallel-size 2 \
  --data-parallel-size 2 --enable-expert-parallel --moe-backend triton --gpu-memory-utilization 0.85 \
  --kv-cache-dtype fp8 --attention-config.indexer_kv_dtype fp8 --max-model-len 133120 \
  --max-num-seqs 64 --max-num-batched-tokens 18432 --enable-auto-tool-choice \
  --tool-call-parser qwen3_coder --reasoning-parser qwen3 \
  --limit-mm-per-prompt '{"image":0,"video":0}' --enable-prefix-caching
```

同一套 H200 四卡环境下，其余纯P 场景只需替换以下参数。

- **128K 纯P**　将 `--enable-prefix-caching` 换成 `--no-enable-prefix-caching`，批预算保留 `18432`。
- **16K 纯P**　同样关闭前缀缓存，再改用 `--max-num-batched-tokens 8192`。

**H20 × 4** · TP2/DP2/EP4

```bash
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
```

### Step-5-Preview

**H200 × 8** · TP2/PP4/EP2

```bash
VLLM_PP_LAYER_PARTITION=24,25,25,18 \
  vllm serve /home/weight/Step-5-Preview \
  --host 127.0.0.1 --port 18250 --served-model-name step5 --api-server-count 1 --trust-remote-code \
  --prefix-cache-retention-interval 2048 --pipeline-parallel-size 4 --enforce-eager \
  --tensor-parallel-size 2 --data-parallel-size 1 --enable-expert-parallel --data-parallel-backend mp \
  --distributed-executor-backend mp --max-model-len 1048576 --max-num-batched-tokens 13120 \
  --max-num-seqs 256 --gpu-memory-utilization 0.90 --enable-prefix-caching
```

## D 节点 · 128K 纯D

开启前缀缓存。按近全命中的输入预热，按各实例的实际 KV 容量设置并发。

### DeepSeek-V4.1-Flash-1017

**H200 × 8** · TP1/DP8/EP8 · 共享内存 64 GiB · 待继续调优后更新

```bash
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
```

**H20 × 8** · TP1/DP8/EP8

```bash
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
```

### Qwen3.5-397B-A17B

**H200 × 8** · TP2/DP4/EP8

```bash
vllm serve /home/weight/Qwen3.5-397B-A17B-FP8 \
  --host 127.0.0.1 --port 18257 --served-model-name qwen35-397b-fp8 --tensor-parallel-size 2 \
  --data-parallel-size 4 --max-model-len 133120 --enable-prefix-caching --enable-expert-parallel \
  --api-server-count 4 \
  --speculative-config '{"method": "mtp", "num_speculative_tokens": 3, "use_local_argmax_reduction": true}' \
  --language-model-only --max-num-batched-tokens 2048 --max-num-seqs 64 --prefix-match-unit 64 \
  --all2all-backend flashinfer_nvlink_one_sided --kv-cache-dtype fp8 --mamba-ssm-cache-dtype bfloat16 \
  --renderer-num-workers 4 --attention-backend FLASHINFER
```

**H20 × 8** · TP1/DP8/EP8

```bash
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
```

### Qwen3.6-35B-A3B

**H200 × 1** · TP1

```bash
vllm serve /home/weight/Qwen3.6-35B-A3B-FP8 \
  --host 127.0.0.1 --port 18260 --served-model-name qwen36-35b-fp8 --tensor-parallel-size 1 \
  --data-parallel-size 1 --max-model-len 133120 --enable-prefix-caching --language-model-only \
  --prefix-match-unit 64
```

**H20 × 1** · TP1

```bash
OMP_NUM_THREADS=4 MAX_JOBS=4 TORCHINDUCTOR_COMPILE_THREADS=3 \
  vllm serve /home/weight/Qwen3.6-35B-A3B-FP8 \
  --host 127.0.0.1 --port 28442 --served-model-name qwen36-35b --tensor-parallel-size 1 \
  --data-parallel-size 1 --max-model-len 133120 --enable-prefix-caching \
  --speculative-config '{"method": "mtp", "num_speculative_tokens": 4}' --language-model-only \
  --max-num-batched-tokens 8192 --gpu-memory-utilization 0.94 --prefix-match-unit 32 \
  --kv-cache-dtype fp8 --max-num-seqs 64 --attention-backend FLASHINFER
```

### Qwen3.8-27B

**H200 × 1** · TP1

```bash
vllm serve /home/weight/Qwen3.8-27B \
  --host 127.0.0.1 --port 18259 --served-model-name qwen38-27b --tensor-parallel-size 1 \
  --data-parallel-size 1 --max-model-len 133120 --enable-prefix-caching \
  --speculative-config '{"method": "mtp", "num_speculative_tokens": 2}' --language-model-only \
  --prefix-match-unit 64
```

**H20 × 1** · TP1

```bash
OMP_NUM_THREADS=4 MAX_JOBS=4 TORCHINDUCTOR_COMPILE_THREADS=3 \
  vllm serve /home/weight/Qwen3.8-27B-FP8 \
  --host 127.0.0.1 --port 28446 --served-model-name qwen38-27b --tensor-parallel-size 1 \
  --data-parallel-size 1 --max-model-len 133120 --enable-prefix-caching \
  --speculative-config '{"method": "mtp", "num_speculative_tokens": 4}' --language-model-only \
  --max-num-batched-tokens 8192 --gpu-memory-utilization 0.94 --prefix-match-unit 32 \
  --kv-cache-dtype fp8 --max-num-seqs 64 --attention-backend FLASHINFER
```

### Qwen3.8-Flash-Next

**H200 × 4** · TP2/DP2/EP4 · vLLM 0.33.0 · 四卡历史实测

```bash
VLLM_USE_RUST_FRONTEND=1 OMP_NUM_THREADS=8 \
  vllm serve /home/weight/Qwen3.8-Flash-Next-FP8 \
  --served-model-name qwen38-flash-next --host 127.0.0.1 --port 18190 --tensor-parallel-size 2 \
  --data-parallel-size 2 --enable-expert-parallel --moe-backend triton --gpu-memory-utilization 0.85 \
  --kv-cache-dtype fp8 --attention-config.indexer_kv_dtype fp8 --max-model-len 133120 \
  --max-num-seqs 64 --max-num-batched-tokens 8192 --enable-auto-tool-choice \
  --tool-call-parser qwen3_coder --reasoning-parser qwen3 \
  --limit-mm-per-prompt '{"image":0,"video":0}' --enable-prefix-caching \
  --speculative-config '{"method":"mtp","num_speculative_tokens":3}' --block-size 3200 \
  --prefix-match-unit 128
```

**H200 四卡 16K 纯D**　将上方两项改为 `--max-model-len 18432` 和 `--max-num-seqs 128`，其余参数不变。

**H20 × 4** · TP2/DP2/EP4 · vLLM 0.33.0

```bash
VLLM_USE_RUST_FRONTEND=1 OMP_NUM_THREADS=8 \
  vllm serve /home/weight/Qwen3.8-Flash-Next-FP8 \
  --served-model-name qwen38-flash-next --host 127.0.0.1 --port 18182 --tensor-parallel-size 2 \
  --data-parallel-size 2 --enable-expert-parallel --moe-backend triton --gpu-memory-utilization 0.92 \
  --kv-cache-dtype fp8 --attention-config.indexer_kv_dtype fp8 --max-model-len 133120 \
  --max-num-seqs 64 --max-num-batched-tokens 8192 --enable-auto-tool-choice \
  --tool-call-parser qwen3_coder --reasoning-parser qwen3 \
  --limit-mm-per-prompt '{"image":0,"video":0}' --enable-prefix-caching \
  --speculative-config '{"method":"mtp","num_speculative_tokens":3}' --block-size 3200 \
  --prefix-match-unit 128
```

### Step-5-Preview

**H200 × 8** · TP4/DP2/EP8 · 专用镜像 `vllm/vllm-openai:step-5-preview`，vLLM `0.1.dev22912+g8224bb82f`

```bash
vllm serve /home/weight/Step-5-Preview \
  --host 127.0.0.1 --port 18250 --served-model-name step5 --api-server-count 1 \
  --tensor-parallel-size 4 --data-parallel-size 2 --enable-expert-parallel --data-parallel-backend mp \
  --distributed-executor-backend mp --disable-custom-all-reduce --max-model-len 133120 \
  --max-num-batched-tokens 2048 --max-num-seqs 16 --gpu-memory-utilization 0.96 \
  --enable-prefix-caching --speculative-config '{"method":"mtp","num_speculative_tokens":3}'
```
