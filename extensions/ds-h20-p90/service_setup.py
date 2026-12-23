import json, os, re, time, urllib.request
from pathlib import Path
PORT = int(os.environ['GPU_BENCH_VLLM_PORT'])
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def save(path, value):
    tmp = path.with_suffix(".writing")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    tmp.replace(path)


def http(path, timeout=6):
    with OPENER.open(f"http://127.0.0.1:{PORT}/{path}", timeout=timeout) as response:
        return response.read().decode()
