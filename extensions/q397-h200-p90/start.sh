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
    if sock.connect_ex(("127.0.0.1", 18257)) == 0:
        raise SystemExit("Port 18257 is in use")
print("vLLM", version, "files verified")
PY
RUN="$(mktemp -d "${TMPDIR:-/tmp}/vllm_p21-XXXXXXXX")"
echo "RUN=$RUN"
export PYTHONPATH="$KIT${PYTHONPATH:+:$PYTHONPATH}"
export GPU_BENCH_KV_DIR="$RUN"
export GPU_BENCH_VLLM_PORT=18257
python3 - <<'PY'
from p90_contiguous import ParallelWorker
print('Worker ready:', ParallelWorker.__name__)
PY

exec env VLLM_DEEP_GEMM_WARMUP=skip \
  vllm serve /home/weight/Qwen3.5-397B-A17B-FP8 \
  --host 127.0.0.1 --port 18257 --served-model-name qwen35-397b-fp8 --tensor-parallel-size 1 \
  --data-parallel-size 1 --max-model-len 133120 --enable-prefix-caching --pipeline-parallel-size 8 \
  --language-model-only --worker-extension-cls p90_contiguous.ParallelWorker \
  --max-num-batched-tokens 13184 --gpu-memory-utilization 0.86 --prefix-match-unit 64 \
  --moe-backend deep_gemm --enforce-eager
