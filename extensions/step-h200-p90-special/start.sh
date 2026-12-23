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
assert version == "0.1.dev22912+g8224bb82f" or version.startswith("0.1.dev22912+g8224bb82f+"), version
with socket.socket() as sock:
    if sock.connect_ex(("127.0.0.1", 18250)) == 0:
        raise SystemExit("Port 18250 is in use")
print("vLLM", version, "files verified")
PY
RUN="$(mktemp -d "${TMPDIR:-/tmp}/vllm-XXXXXXXX")"
echo "RUN=$RUN"
python3 prepare_sm90_overlay.py "$RUN"
export PYTHONPATH="$RUN${PYTHONPATH:+:$PYTHONPATH}"
python3 - <<'PY'
import importlib.util, pathlib, os
root = pathlib.Path(os.environ['PYTHONPATH'].split(':')[0]).resolve()
assert pathlib.Path(importlib.util.find_spec('vllm').origin).absolute().parent == root / 'vllm'
folder = root / 'vllm/models/step5/nvidia/ops'
assert all((folder/p).is_file() for p in ('sparse_indexer_scores.py', 'step5_sm90_scores.py'))
PY

exec env vllm serve /home/weight/Step-5-Preview \
  --host 127.0.0.1 --port 18250 --served-model-name step5 --api-server-count 1 \
  --pipeline-parallel-size 2 --tensor-parallel-size 4 --data-parallel-size 1 --enable-expert-parallel \
  --data-parallel-backend mp --distributed-executor-backend mp --disable-custom-all-reduce \
  --max-model-len 133120 --max-num-batched-tokens 16384 --max-num-seqs 64 \
  --gpu-memory-utilization 0.96 --enable-prefix-caching
