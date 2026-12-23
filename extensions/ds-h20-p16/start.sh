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
RUN="$(mktemp -d "${TMPDIR:-/tmp}/vllm-XXXXXXXX")"
echo "RUN=$RUN"
export PYTHONPATH="$KIT${PYTHONPATH:+:$PYTHONPATH}"
export GPU_BENCH_KV_DIR="$RUN"
export GPU_BENCH_VLLM_PORT=28419
python3 - <<'PY'
from service_setup import PrefillObserver
print('Worker ready:', PrefillObserver.__name__)
PY

exec env VLLM_USE_V2_MODEL_RUNNER=1 VLLM_ENGINE_READY_TIMEOUT_S=2700 \
  vllm serve /models/model \
  --served-model-name v41 --host 127.0.0.1 --port 28419 --trust-remote-code --language-model-only \
  --tokenizer-mode deepseek_v41 --tensor-parallel-size 1 --data-parallel-size 8 \
  --enable-expert-parallel --all2all-backend allgather_reducescatter --kv-cache-dtype fp8 \
  --gpu-memory-utilization 0.97 --max-model-len 133120 --max-num-batched-tokens 8192 --max-num-seqs 32 \
  --enable-chunked-prefill --async-scheduling --no-enable-prefix-caching --swa-bounded-replay \
  --compilation-config '{"cudagraph_mode": "NONE"}' \
  --worker-extension-cls service_setup.PrefillObserver \
  --engram-config '{"cpu_offload": false, "embedding_across_dp": true}'
