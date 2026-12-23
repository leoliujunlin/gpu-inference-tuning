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
    if sock.connect_ex(("127.0.0.1", 28438)) == 0:
        raise SystemExit("Port 28438 is in use")
print("vLLM", version, "files verified")
PY
mkdir -p /work/results
RUN="$(mktemp -d /work/results/q397.XXXXXXXX-bal)"
echo "RUN=$RUN"
export PYTHONPATH="$KIT${PYTHONPATH:+:$PYTHONPATH}"
export GPU_BENCH_KV_DIR="$RUN"
export GPU_BENCH_VLLM_PORT=28438
python3 - <<'PY'
from d22c_freeze import FixedLayout
print('Worker ready:', FixedLayout.__name__)
PY
export VLLM_SERVER_DEV_MODE=1
echo "$$" > "$RUN/launch.pid"
printf 'After calibration, in another terminal run: python3 "%s/after_calibration.py" "%s"\n' "$KIT" "$RUN"

exec env VLLM_HUMMING_MOE_GEMM_TYPE=indexed \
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
