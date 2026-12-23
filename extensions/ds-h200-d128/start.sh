#!/usr/bin/env bash
set -euo pipefail
umask 077
KIT="$(cd -- "$(dirname -- "$0")" && pwd -P)"
cd "$KIT"
python3 - <<'PY'
import hashlib, importlib.metadata, json, pathlib, socket, sys
if not __debug__:
    raise SystemExit("Run Python without -O or PYTHONOPTIMIZE")
for f, expected in json.loads(pathlib.Path("checksums.json").read_text()).items():
    assert hashlib.sha256(pathlib.Path(f).read_bytes()).hexdigest() == expected, f
version = importlib.metadata.version("vllm")
assert version == "0.34.0" or version.startswith("0.34.0+"), version
with socket.socket() as sock:
    if sock.connect_ex(("127.0.0.1", 18133)) == 0:
        raise SystemExit("Port 18133 is in use")
print("vLLM", version, "files verified")
PY
RUN="$(mktemp -d "${TMPDIR:-/tmp}/vllm-XXXXXXXX")"
echo "RUN=$RUN"
export PYTHONPATH="$KIT${PYTHONPATH:+:$PYTHONPATH}"
export KV_GROUP_OBSERVER_DIR="$RUN"
export KV_GROUP_OBSERVER_PORT=18133
python3 - <<'PY'
from h200_d21_mask import MaskObserver
print('Worker ready:', MaskObserver.__name__)
PY

exec env VLLM_USE_V2_MODEL_RUNNER=1 VLLM_USE_DEEP_GEMM=1 VLLM_MOE_USE_DEEP_GEMM=1 \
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
