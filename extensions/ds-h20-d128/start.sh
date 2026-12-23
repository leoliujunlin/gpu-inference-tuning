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
    if sock.connect_ex(("127.0.0.1", 28419)) == 0:
        raise SystemExit("Port 28419 is in use")
print("vLLM", version, "files verified")
PY
RUN="$(mktemp -d "${TMPDIR:-/tmp}/ds_h20_calibration_XXXXXXXX")"
echo "RUN=$RUN"
export PYTHONPATH="$KIT${PYTHONPATH:+:$PYTHONPATH}"
export GPU_BENCH_KV_DIR="$RUN"
export GPU_BENCH_VLLM_PORT=28419
python3 - <<'PY'
from d22_bal_worker import BalanceWorker
print('Worker ready:', BalanceWorker.__name__)
PY
export VLLM_SERVER_DEV_MODE=1
echo "$$" > "$RUN/launch.pid"
printf 'After calibration, in another terminal run: python3 "%s/after_calibration.py" "%s"\n' "$KIT" "$RUN"

exec env VLLM_USE_V2_MODEL_RUNNER=1 VLLM_ENGINE_READY_TIMEOUT_S=2700 VLLM_HUMMING_MOE_GEMM_TYPE=indexed \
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
