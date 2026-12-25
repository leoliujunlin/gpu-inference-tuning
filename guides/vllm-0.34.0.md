# vLLM 0.34.0 · H200 / H20 推荐启动脚本

按模型、卡型、卡数和场景选取最高达标单卡吞吐对应的启动命令。下方列出 128K 的 P、D 节点脚本，完整场景见离线网页。

- 默认使用 vLLM 0.34.0，例外随脚本标明。按命令中的路径挂载权重，按卡数分配可见 GPU，并检查监听地址和端口。
- 标有 **†** 或含 `--worker-extension-cls` 的命令，请从网页下载对应包并执行 `start.sh`。有校准步骤时按提示完成。
- 未标 **†** 时，可省略仅用于观测的 `--worker-extension-cls` 及其值。观测开销未单独测量。
- 每条脚本启动一个独立实例。跨节点 PD 需配置 KV 传输和路由，单机混部需另行验证。

## 各场景单卡吞吐（TPS）

纯P 取全程输入，含命中的前缀。纯D 取稳态输出。**†** 表示需加载指定扩展。— 表示未收录。

| 模型 | GPU × 卡数 | 16K 纯P | 128K 纯P | 128K 90% cache纯P | 16K 纯D | 128K 纯D |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| DeepSeek-V4.1-Flash-1017 | H200 × 8 | 12,027.32 | 18,600.13 | 214,317.56 | 2,927.79 | 3,127.79 † |
| DeepSeek-V4.1-Flash-1017（对照） | H200 × 4 | — | — | 231,523.29 | — | — |
| DeepSeek-V4.1-Flash-1017 | H20 × 8 | 4,029.97 | 5,320.05 | 46,036.28 | 1,456.80 | 1,754.85 † |
| Qwen3.5-397B-A17B | H200 × 8 | 7,965.55 | 5,669.30 | 61,736.93 † | 1,945.09 | 1,582.30 |
| Qwen3.5-397B-A17B | H20 × 8 | 3,596.07 | 2,215.91 | 16,133.63 | 953.61 | 676.12 † |
| Qwen3.6-35B-A3B | H200 × 1 | 73,706.44 | — | 245,531.92 † | 13,585.28 | 1,396.35 |
| Qwen3.6-35B-A3B | H20 × 1 | 32,095.51 | 15,508.01 | 97,602.10 | 6,015.59 | 2,077.48 |
| Qwen3.8-27B | H200 × 1 | 11,343.30 | 10,792.00 | 80,778.89 † | 3,723.77 | 928.18 |
| Qwen3.8-27B | H20 × 1 | — | — | 26,033.72 | 2,169.54 | 681.56 |
| Qwen3.8-Flash-Next | H200 × 4 | 19,857.11 | 19,528.08 | 183,539.40 | 3,451.06 | 2,363.90 |
| Qwen3.8-Flash-Next | H200 × 8 | — | — | 148,628.06 | — | — |
| Qwen3.8-Flash-Next | H20 × 4 | 6,140.44 | 7,677.28 | 80,658.97 | 1,653.05 | 1,393.45 |
| Step-5-Preview | H200 × 8 | 5,211.94 † | 4,876.21 † | 43,757.29 † | 607.29 | 323.12 |

H200 使用官方 vLLM 0.34.0。H20 的 Flash-Next 纯D 沿用 0.33.0。DeepSeek H20 的 16K 纯P 取 TP8。

**128K 90% cache纯P 的整机输入 TPS**

- DeepSeek-V4.1-Flash-1017 · H200　4 卡 926,093.16，8 卡 1,714,540.49。
- Qwen3.8-Flash-Next · H200　4 卡 734,157.59，8 卡 1,189,024.48。

四卡和八卡分别选点，并行布局与并发均有变化。单卡吞吐用于看单卡效率，整机吞吐用于选部署规模。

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
  --max-num-seqs 32 --enable-chunked-prefill --async-scheduling \
  --worker-extension-cls h200_dec13_pe.PrefillWorker --swa-bounded-replay --enable-prefix-caching \
  --compilation-config '{"cudagraph_mode":"FULL_AND_PIECEWISE"}' \
  --engram-config '{"cpu_offload":false,"embedding_across_dp":true,"dp_shared_memory":false}' \
  --renderer-num-workers 4 --enable-eplb \
  --eplb-config '{"num_redundant_experts":0,"window_size":12,"step_interval":128,"use_async":false,"communicator":"torch_nccl","log_balancedness":true,"log_balancedness_interval":8}'
```

**H200 × 4** · TP1/DP4/EP4 · 共享内存 64 GiB · 四卡对照，Engram 每路约需 47.2 GiB 锁页主机内存

```bash
VLLM_USE_V2_MODEL_RUNNER=1 VLLM_USE_DEEP_GEMM=1 VLLM_MOE_USE_DEEP_GEMM=1 \
  VLLM_ENGINE_READY_TIMEOUT_S=7200 VLLM_HUMMING_MOE_GEMM_TYPE=grouped \
  vllm serve /models/model \
  --served-model-name deepseek-v4.1-flash --host 127.0.0.1 --port 18427 --trust-remote-code \
  --language-model-only --tokenizer-mode deepseek_v41 --data-parallel-size 4 --tensor-parallel-size 1 \
  --enable-expert-parallel --all2all-backend allgather_reducescatter --kv-cache-dtype fp8 \
  --gpu-memory-utilization 0.88 --max-model-len 1048576 --max-num-batched-tokens 26624 \
  --max-num-seqs 32 --enable-chunked-prefill --async-scheduling \
  --worker-extension-cls ds41_dp4_observer.HostPrefillWorker --swa-bounded-replay \
  --enable-prefix-caching --compilation-config '{"cudagraph_mode":"FULL_AND_PIECEWISE"}' \
  --engram-config '{"cpu_offload":true,"embedding_across_dp":true,"dp_shared_memory":false}' \
  --renderer-num-workers 4 --enable-eplb \
  --eplb-config '{"num_redundant_experts":0,"window_size":12,"step_interval":128,"use_async":false,"communicator":"torch_nccl","log_balancedness":true,"log_balancedness_interval":8}'
```

**H20 × 8** · TP1/DP8/EP8

```bash
VLLM_USE_V2_MODEL_RUNNER=1 VLLM_ENGINE_READY_TIMEOUT_S=2700 VLLM_DEEPEP_V2_ALLOW_HYBRID_MODE=1 \
  EP_DISABLE_GIN=1 \
  vllm serve /models/model \
  --served-model-name v41 --host 127.0.0.1 --port 28419 --trust-remote-code --language-model-only \
  --tokenizer-mode deepseek_v41 --tensor-parallel-size 1 --data-parallel-size 8 \
  --enable-expert-parallel --all2all-backend deepep_v2 --kv-cache-dtype fp8 \
  --gpu-memory-utilization 0.92 --max-model-len 133120 --max-num-batched-tokens 28672 \
  --max-num-seqs 32 --enable-chunked-prefill --async-scheduling --enable-prefix-caching \
  --swa-bounded-replay --compilation-config '{"cudagraph_mode": "NONE"}' \
  --worker-extension-cls cache_p_probe.CachePObserver --enforce-eager
```

### Qwen3.5-397B-A17B

**H200 × 8** · TP1/PP8 · † 连续 BF16 KV 与 FA3

```bash
VLLM_DEEP_GEMM_WARMUP=skip \
  vllm serve /home/weight/Qwen3.5-397B-A17B-FP8 \
  --host 127.0.0.1 --port 18257 --served-model-name qwen35-397b-fp8 --tensor-parallel-size 1 \
  --data-parallel-size 1 --max-model-len 133120 --enable-prefix-caching --pipeline-parallel-size 8 \
  --language-model-only --worker-extension-cls p90_contiguous.ParallelWorker \
  --max-num-batched-tokens 13184 --gpu-memory-utilization 0.86 --prefix-match-unit 64 \
  --moe-backend deep_gemm --enforce-eager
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

**H200 × 1** · TP1 · † 连续 BF16 KV 与 FA3 · 待继续调优后更新

```bash
VLLM_DEEP_GEMM_WARMUP=skip \
  vllm serve /home/weight/Qwen3.6-35B-A3B-FP8 \
  --host 127.0.0.1 --port 18260 --served-model-name qwen36-35b-fp8 --tensor-parallel-size 1 \
  --data-parallel-size 1 --max-model-len 133120 --enable-prefix-caching --language-model-only \
  --worker-extension-cls p90_contiguous.SingleWorker --max-num-batched-tokens 13184 \
  --gpu-memory-utilization 0.86 --prefix-match-unit 64 --moe-backend deep_gemm --enforce-eager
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

**H200 × 1** · TP1 · † 连续 BF16 KV 与 FA3 · 待继续调优后更新

```bash
vllm serve /home/weight/Qwen3.8-27B \
  --host 127.0.0.1 --port 18259 --served-model-name qwen38-27b --tensor-parallel-size 1 \
  --data-parallel-size 1 --max-model-len 133120 --enable-prefix-caching --language-model-only \
  --worker-extension-cls p90_contiguous.SingleWorker --max-num-batched-tokens 13184 \
  --gpu-memory-utilization 0.86 --prefix-match-unit 64 --quantization fp8_per_block --enforce-eager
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

**H200 × 4** · TP2/DP2/EP4

```bash
OMP_NUM_THREADS=8 \
  vllm serve /home/weight/Qwen3.8-Flash-Next-FP8 \
  --host 127.0.0.1 --port 18425 --served-model-name qwen38-flash-next-fp8 --tensor-parallel-size 2 \
  --data-parallel-size 2 --max-model-len 133120 --enable-prefix-caching --enable-expert-parallel \
  --api-server-count 1 --worker-extension-cls parallel_observer.KVObserver \
  --max-num-batched-tokens 18432 --max-num-seqs 64 --gpu-memory-utilization 0.85 \
  --prefix-match-unit 64 --kv-cache-dtype fp8 --data-parallel-rpc-port 19225 --moe-backend triton \
  --attention-config.indexer_kv_dtype fp8
```

- **H200 四卡 128K 纯P**　移除 `--enable-prefix-caching`，移除 `--worker-extension-cls`，移除 `--prefix-match-unit`，添加 `--no-enable-prefix-caching`，其余参数不变。
- **H200 四卡 16K 纯P**　移除 `--enable-prefix-caching`，移除 `--worker-extension-cls`，移除 `--prefix-match-unit`，添加 `--no-enable-prefix-caching`，其余参数不变。

**H200 × 8** · TP2/PP4/EP2

```bash
vllm serve /home/weight/Qwen3.8-Flash-Next-FP8 \
  --host 127.0.0.1 --port 18268 --served-model-name qwen38-flash-next-fp8 --tensor-parallel-size 2 \
  --data-parallel-size 1 --max-model-len 133120 --enable-prefix-caching --pipeline-parallel-size 4 \
  --enable-expert-parallel --api-server-count 1 --worker-extension-cls parallel_observer.KVObserver \
  --max-num-batched-tokens 18432 --gpu-memory-utilization 0.85 --prefix-match-unit 64
```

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

**H200 × 8** · TP2/PP4/EP2 · † SM90 合并打分内核

```bash
VLLM_PP_LAYER_PARTITION=23,23,23,23 \
  vllm serve /home/weight/Step-5-Preview \
  --host 127.0.0.1 --port 18250 --served-model-name step5 --api-server-count 1 --trust-remote-code \
  --prefix-cache-retention-interval 2048 --pipeline-parallel-size 4 --enforce-eager \
  --tensor-parallel-size 2 --data-parallel-size 1 --enable-expert-parallel --data-parallel-backend mp \
  --distributed-executor-backend mp --max-model-len 1048576 --max-num-batched-tokens 16384 \
  --max-num-seqs 256 --gpu-memory-utilization 0.90 --enable-prefix-caching
```

## D 节点 · 128K 纯D

开启前缀缓存。按近全命中的输入预热，按各实例的实际 KV 容量设置并发。

### DeepSeek-V4.1-Flash-1017

**H200 × 8** · TP1/DP8/EP8 · † 静态专家布局与逐行掩码 · 共享内存 64 GiB · 待继续调优后更新

```bash
VLLM_USE_V2_MODEL_RUNNER=1 VLLM_USE_DEEP_GEMM=1 VLLM_MOE_USE_DEEP_GEMM=1 \
  VLLM_ENGINE_READY_TIMEOUT_S=7200 VLLM_HUMMING_MOE_GEMM_TYPE=indexed EP_DISABLE_GIN=1 \
  vllm serve /models/model \
  --served-model-name deepseek-v4.1-flash --host 127.0.0.1 --port 18133 --trust-remote-code \
  --language-model-only --tokenizer-mode deepseek_v41 --data-parallel-size 8 --tensor-parallel-size 1 \
  --enable-expert-parallel --all2all-backend deepep_v2 --kv-cache-dtype fp8 \
  --gpu-memory-utilization 0.965 --max-model-len 1048576 --max-num-batched-tokens 1024 \
  --max-num-seqs 42 --enable-chunked-prefill --async-scheduling \
  --worker-extension-cls h200_d21_mask.MaskObserver --no-swa-bounded-replay --enable-prefix-caching \
  --reasoning-parser deepseek_v41 --tool-call-parser deepseek_v41 --enable-auto-tool-choice \
  --speculative-config '{"method":"dspark","num_speculative_tokens":5,"draft_sample_method":"probabilistic","rejection_sample_method":"block","enable_adaptive_verification":false}' \
  --compilation-config '{"cudagraph_mode":"FULL_AND_PIECEWISE"}' \
  --attention-backend FLASHMLA_SPARSE_DSV41 --renderer-num-workers 4 --enable-eplb \
  --eplb-config '{"num_redundant_experts":0,"window_size":128,"step_interval":65536,"use_async":true,"log_balancedness":false,"log_balancedness_interval":128,"communicator":"symm_mem"}'
```

**H20 × 8** · TP1/DP8/EP8 · † 校准后重排专家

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
  --enable-eplb \
  --eplb-config '{"num_redundant_experts": 0, "window_size": 768, "step_interval": 65536, "use_async": false, "communicator": "pynccl", "log_balancedness": true, "log_balancedness_interval": 768}' \
  --renderer-num-workers 4 --attention-backend FLASHMLA_SPARSE_DSV41 \
  --worker-extension-cls d22_bal_worker.BalanceWorker --reasoning-parser deepseek_v41 \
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
  --language-model-only --worker-extension-cls kv_observer.KVObserver --max-num-batched-tokens 2048 \
  --max-num-seqs 64 --prefix-match-unit 64 --all2all-backend flashinfer_nvlink_one_sided \
  --kv-cache-dtype fp8 --mamba-ssm-cache-dtype bfloat16 --renderer-num-workers 4 \
  --attention-backend FLASHINFER
```

**H20 × 8** · TP2/DP4/EP8 · † 专家重排与布局冻结

```bash
VLLM_HUMMING_MOE_GEMM_TYPE=indexed \
  vllm serve /home/weight/Qwen3.5-397B-A17B-FP8 \
  --host 127.0.0.1 --port 28438 --served-model-name qwen35-397b --tensor-parallel-size 2 \
  --data-parallel-size 4 --max-model-len 133120 --enable-prefix-caching --enable-expert-parallel \
  --api-server-count 4 \
  --speculative-config '{"method": "mtp", "num_speculative_tokens": 3, "use_local_argmax_reduction": true}' \
  --language-model-only --worker-extension-cls d22c_freeze.FixedLayout --max-num-batched-tokens 1024 \
  --gpu-memory-utilization 0.98 --prefix-match-unit 64 --all2all-backend flashinfer_nvlink_one_sided \
  --kv-cache-dtype fp8 --moe-backend humming --max-num-seqs 24 --mamba-ssm-cache-dtype bfloat16 \
  --renderer-num-workers 4 --attention-backend FLASHINFER --enable-eplb \
  --eplb-config '{"num_redundant_experts": 0, "window_size": 768, "step_interval": 65536, "use_async": false, "communicator": "symm_mem", "log_balancedness": true, "log_balancedness_interval": 768}'
```

### Qwen3.6-35B-A3B

**H200 × 1** · TP1

```bash
vllm serve /home/weight/Qwen3.6-35B-A3B-FP8 \
  --host 127.0.0.1 --port 18260 --served-model-name qwen36-35b-fp8 --tensor-parallel-size 1 \
  --data-parallel-size 1 --max-model-len 133120 --enable-prefix-caching --language-model-only \
  --worker-extension-cls kv_observer.KVObserver --prefix-match-unit 64
```

**H20 × 1** · TP1

```bash
OMP_NUM_THREADS=4 MAX_JOBS=4 TORCHINDUCTOR_COMPILE_THREADS=3 \
  vllm serve /home/weight/Qwen3.6-35B-A3B-FP8 \
  --host 127.0.0.1 --port 28442 --served-model-name qwen36-35b --tensor-parallel-size 1 \
  --data-parallel-size 1 --max-model-len 133120 --enable-prefix-caching \
  --speculative-config '{"method": "mtp", "num_speculative_tokens": 4}' --language-model-only \
  --worker-extension-cls kv_observer.KVObserver --max-num-batched-tokens 8192 \
  --gpu-memory-utilization 0.94 --prefix-match-unit 32 --kv-cache-dtype fp8 --max-num-seqs 64 \
  --attention-backend FLASHINFER
```

### Qwen3.8-27B

**H200 × 1** · TP1

```bash
vllm serve /home/weight/Qwen3.8-27B \
  --host 127.0.0.1 --port 18259 --served-model-name qwen38-27b --tensor-parallel-size 1 \
  --data-parallel-size 1 --max-model-len 133120 --enable-prefix-caching \
  --speculative-config '{"method": "mtp", "num_speculative_tokens": 2}' --language-model-only \
  --worker-extension-cls kv_observer.KVObserver --prefix-match-unit 64
```

**H20 × 1** · TP1

```bash
OMP_NUM_THREADS=4 MAX_JOBS=4 TORCHINDUCTOR_COMPILE_THREADS=3 \
  vllm serve /home/weight/Qwen3.8-27B-FP8 \
  --host 127.0.0.1 --port 28446 --served-model-name qwen38-27b --tensor-parallel-size 1 \
  --data-parallel-size 1 --max-model-len 133120 --enable-prefix-caching \
  --speculative-config '{"method": "mtp", "num_speculative_tokens": 4}' --language-model-only \
  --worker-extension-cls kv_observer.KVObserver --max-num-batched-tokens 8192 \
  --gpu-memory-utilization 0.94 --prefix-match-unit 32 --kv-cache-dtype fp8 --max-num-seqs 64 \
  --attention-backend FLASHINFER
```

### Qwen3.8-Flash-Next

**H200 × 4** · TP2/DP2/EP4 · 各路实测准入 54 / 54，总并发上限 108，换环境须复核

```bash
OMP_NUM_THREADS=8 \
  vllm serve /home/weight/Qwen3.8-Flash-Next-FP8 \
  --host 127.0.0.1 --port 18424 --served-model-name qwen38-flash-next-fp8 --tensor-parallel-size 2 \
  --data-parallel-size 2 --max-model-len 133120 --enable-prefix-caching --enable-expert-parallel \
  --api-server-count 1 --speculative-config '{"method": "mtp", "num_speculative_tokens": 3}' \
  --worker-extension-cls parallel_observer.KVObserver --max-num-batched-tokens 8192 --max-num-seqs 64 \
  --gpu-memory-utilization 0.85 --prefix-match-unit 128 --kv-cache-dtype fp8 \
  --data-parallel-rpc-port 19224 --moe-backend triton --attention-config.indexer_kv_dtype fp8 \
  --block-size 3200
```

- **H200 四卡 16K 纯D**　改用 `--max-model-len 18432`，改用 `--max-num-seqs 128`，其余参数不变。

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
  --prefix-match-unit 128 --worker-extension-cls kv_observer.KVObserver
```

### Step-5-Preview

**H200 × 8** · TP4/DP2/EP8 · 各路实测准入 16 / 16，总并发上限 32，换环境须复核

```bash
vllm serve /home/weight/Step-5-Preview \
  --host 127.0.0.1 --port 18426 --served-model-name step5 --tensor-parallel-size 4 \
  --data-parallel-size 2 --max-model-len 133120 --enable-prefix-caching --enable-expert-parallel \
  --api-server-count 1 --speculative-config '{"method": "mtp", "num_speculative_tokens": 3}' \
  --worker-extension-cls parallel_observer.KVObserver --max-num-batched-tokens 2048 --max-num-seqs 16 \
  --gpu-memory-utilization 0.96 --data-parallel-rpc-port 19226 --data-parallel-backend mp \
  --distributed-executor-backend mp --disable-custom-all-reduce
```
