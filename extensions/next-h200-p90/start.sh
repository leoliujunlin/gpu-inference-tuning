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
    if sock.connect_ex(("127.0.0.1", 18268)) == 0:
        raise SystemExit("Port 18268 is in use")
print("vLLM", version, "files verified")
PY
RUN="$(mktemp -d "${TMPDIR:-/tmp}/vllm-XXXXXXXX")"
echo "RUN=$RUN"
export PYTHONPATH="$KIT${PYTHONPATH:+:$PYTHONPATH}"
export GPU_BENCH_KV_DIR="$RUN"
export GPU_BENCH_VLLM_PORT=18268
python3 - <<'PY'
from parallel_observer import KVObserver
print('Worker ready:', KVObserver.__name__)
PY

exec env vllm serve /home/weight/Qwen3.8-Flash-Next-FP8 \
  --host 127.0.0.1 --port 18268 --served-model-name qwen38-flash-next-fp8 --tensor-parallel-size 2 \
  --data-parallel-size 1 --max-model-len 133120 --enable-prefix-caching --pipeline-parallel-size 4 \
  --enable-expert-parallel --api-server-count 1 --worker-extension-cls parallel_observer.KVObserver \
  --max-num-batched-tokens 18432 --gpu-memory-utilization 0.85 --prefix-match-unit 64
