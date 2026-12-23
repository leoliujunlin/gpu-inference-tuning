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
RUN="$(mktemp -d "${TMPDIR:-/tmp}/vllm-XXXXXXXX")"
echo "RUN=$RUN"
export PYTHONPATH="$KIT${PYTHONPATH:+:$PYTHONPATH}"
export GPU_BENCH_KV_DIR="$RUN"
export GPU_BENCH_VLLM_PORT=18257
python3 - <<'PY'
from kv_observer import KVObserver
print('Worker ready:', KVObserver.__name__)
PY

exec env vllm serve /home/weight/Qwen3.5-397B-A17B-FP8 \
  --host 127.0.0.1 --port 18257 --served-model-name qwen35-397b-fp8 --tensor-parallel-size 2 \
  --data-parallel-size 4 --max-model-len 133120 --enable-prefix-caching --enable-expert-parallel \
  --api-server-count 4 \
  --speculative-config '{"method": "mtp", "num_speculative_tokens": 3, "use_local_argmax_reduction": true}' \
  --language-model-only --worker-extension-cls kv_observer.KVObserver --max-num-batched-tokens 2048 \
  --max-num-seqs 64 --prefix-match-unit 64 --all2all-backend flashinfer_nvlink_one_sided \
  --kv-cache-dtype fp8 --mamba-ssm-cache-dtype bfloat16 --renderer-num-workers 4 \
  --attention-backend FLASHINFER
