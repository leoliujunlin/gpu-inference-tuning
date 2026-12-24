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
    if sock.connect_ex(("127.0.0.1", 18427)) == 0:
        raise SystemExit("Port 18427 is in use")
print("vLLM", version, "files verified")
PY
RUN="$(mktemp -d "${TMPDIR:-/tmp}/vllm-XXXXXXXX")"
echo "RUN=$RUN"
export PYTHONPATH="$KIT${PYTHONPATH:+:$PYTHONPATH}"
export KERNEL_OBSERVER_DIR="$RUN"
export KERNEL_OBSERVER_PORT=18427
python3 - <<'PY'
from ds41_dp4_observer import HostPrefillWorker
print('Worker ready:', HostPrefillWorker.__name__)
PY

exec env VLLM_USE_V2_MODEL_RUNNER=1 VLLM_USE_DEEP_GEMM=1 VLLM_MOE_USE_DEEP_GEMM=1 \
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
