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
assert version == "0.33.0" or version.startswith("0.33.0+"), version
with socket.socket() as sock:
    if sock.connect_ex(("127.0.0.1", 18190)) == 0:
        raise SystemExit("Port 18190 is in use")
print("vLLM", version, "files verified")
PY
RUN="$(mktemp -d "${TMPDIR:-/tmp}/vllm-XXXXXXXX")"
echo "RUN=$RUN"
export PYTHONPATH="$KIT${PYTHONPATH:+:$PYTHONPATH}"
export KV_GROUP_OBSERVER_DIR="$RUN"
python3 - <<'PY'
from kv_observer import KVObserver
print('Worker ready:', KVObserver.__name__)
PY

exec env VLLM_USE_RUST_FRONTEND=1 OMP_NUM_THREADS=8 \
  vllm serve /home/weight/Qwen3.8-Flash-Next-FP8 \
  --served-model-name qwen38-flash-next --host 127.0.0.1 --port 18190 --tensor-parallel-size 2 \
  --data-parallel-size 2 --enable-expert-parallel --moe-backend triton --gpu-memory-utilization 0.85 \
  --kv-cache-dtype fp8 --attention-config.indexer_kv_dtype fp8 --max-model-len 133120 \
  --max-num-seqs 64 --max-num-batched-tokens 8192 --enable-auto-tool-choice \
  --tool-call-parser qwen3_coder --reasoning-parser qwen3 \
  --limit-mm-per-prompt '{"image":0,"video":0}' --enable-prefix-caching \
  --speculative-config '{"method":"mtp","num_speculative_tokens":3}' --block-size 3200 \
  --prefix-match-unit 128 --worker-extension-cls kv_observer.KVObserver
