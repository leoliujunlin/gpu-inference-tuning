"""Build an isolated Step-5 module tree in the current run directory."""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

here = Path(__file__).resolve().parent
candidate = here / "step5_sm90_scores.py"
evidence = json.loads((here / "overlay_manifest.json").read_bytes())
rows = evidence["rows"]
sha = lambda b: hashlib.sha256(b).hexdigest()
release = False
platform = "common" if release else "nvidia"
base = Path(importlib.util.find_spec("vllm").origin).parent / f"models/step5/{platform}/ops/sparse_indexer_scores.py"
native = base.read_bytes()
assert sha(native) == evidence["native_sha256"] and sha(candidate.read_bytes()) == evidence["candidate_sha256"]
source = native.decode()
needle = "    assert weights.shape == (batch * next_n, heads)\n    output = torch.empty("
assert source.count(needle) == 1
body = f'''    assert weights.shape == (batch * next_n, heads)
    if (next_n == 2 and heads == 4 and batch >= 4 and max_context_len >= 2048
            and kv_fused.shape[1] == 32 and weights.dtype == torch.float32):
        from .step5_sm90_scores import grouped_scores
        if not getattr(paged_mqa_logits_sm90, "_score_noted", False):
            print("STEP5_SM90_GROUPED_SCORE_ACTIVE rows={rows}", flush=True)
            paged_mqa_logits_sm90._score_noted = True
        return grouped_scores(q, kv_fused, weights, context_lens, block_table, max_context_len, rows={rows})
    output = torch.empty('''
if release:
    body = body.replace("max_context_len", "max_seq_len").replace("context_lens", "seq_lens").replace("block_table", "block_tables")
patched = source.replace(needle, body)
compile(patched, str(base), "exec")

assert __debug__ and sha(patched.encode()) == evidence["overlay_sha256"]
src = Path(importlib.util.find_spec("vllm").origin).parent.resolve()
dest = Path(sys.argv[1]).resolve() / "vllm"
# Mirror only the ancestors of the two overridden files. Leave the installed package intact.
for name in ("models", "step5", platform, "ops", None):
    dest.mkdir()
    for f in src.iterdir():
        if f.name in ("__pycache__", name):
            continue
        if name is None and f.name in ("sparse_indexer_scores.py", candidate.name):
            continue
        (dest / f.name).symlink_to(f.resolve(), target_is_directory=f.is_dir())
    if name:
        src, dest = src / name, dest / name
(dest / candidate.name).write_bytes(candidate.read_bytes())
(dest / "sparse_indexer_scores.py").write_bytes(patched.encode())
print("SM90 overlay verified", platform, rows)
