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
    if sock.connect_ex(("127.0.0.1", 18426)) == 0:
        raise SystemExit("Port 18426 is in use")
print("vLLM", version, "files verified")
PY
RUN="$(mktemp -d "${TMPDIR:-/tmp}/vllm-XXXXXXXX")"
echo "RUN=$RUN"
export PYTHONPATH="$KIT${PYTHONPATH:+:$PYTHONPATH}"
export GPU_BENCH_KV_DIR="$RUN"
export GPU_BENCH_VLLM_PORT=18426
python3 - <<'PY'
from parallel_observer import KVObserver
print('Worker ready:', KVObserver.__name__)
PY

exec env vllm serve /home/weight/Step-5-Preview \
  --host 127.0.0.1 --port 18426 --served-model-name step5 --tensor-parallel-size 4 \
  --data-parallel-size 2 --max-model-len 133120 --enable-prefix-caching --enable-expert-parallel \
  --api-server-count 1 --speculative-config '{"method": "mtp", "num_speculative_tokens": 3}' \
  --worker-extension-cls parallel_observer.KVObserver --max-num-batched-tokens 2048 --max-num-seqs 16 \
  --gpu-memory-utilization 0.96 --data-parallel-rpc-port 19226 --data-parallel-backend mp \
  --distributed-executor-backend mp --disable-custom-all-reduce
