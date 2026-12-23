"""Build exact token-ID inputs from a local, pre-tokenized corpus, with no downloads."""
import argparse
import hashlib
from itertools import islice
import json
from pathlib import Path
import random

if __package__:
    from .workload import count
    from .plan import private, require, load, save, sha
else:
    from workload import count
    from plan import private, require, load, save, sha


def stream(path, seed):
    # Shuffle small groups of records deterministically. Do not repeat a short corpus to pad it.
    rng, pool = random.Random(seed), []
    with path.open(encoding="utf-8-sig") as source:
        for line in source:
            tokens = json.loads(line)["tokens"]
            require(isinstance(tokens, list) and tokens and all(type(t) is int and t >= 0 for t in tokens),
                    "需要非空 tokens 整数列表")
            pool.append(tokens)
            if len(pool) == 16:
                rng.shuffle(pool)
                for chunk in pool:
                    yield from chunk
                pool.clear()
        rng.shuffle(pool)
        for chunk in pool:
            yield from chunk


def generate(plan, corpus):
    parent = private(plan.parent)
    doc = json.loads(load(plan))
    require(doc["ready"] is True and sha(corpus) == doc["dataset_sha256"], "预检或语料指纹不匹配")
    n, k = doc["input_tokens"], doc["prefix_tokens"]
    require(0 <= k <= n and doc["requests"] == count(doc), "长度或样本量不合法")
    ids = stream(corpus, doc["seed"])
    prefix = list(islice(ids, k))
    seen, sig = set(), hashlib.sha256()
    path = parent / "prompts.jsonl"
    require(not (parent / "data.json").exists(), "请使用新轮次")
    with path.open("xb") as out:
        try:
            for _ in range(doc["requests"]):
                prompt = prefix + list(islice(ids, n - k))
                require(len(prompt) == n, f"数据量不足，至少需 {k+(n-k)*doc['requests']} tokens")
                line = (json.dumps({"prompt":prompt}, separators=(",", ":")) + "\n").encode()
                key = hashlib.sha256(line).digest()
                require(k == n or key not in seen, "发现重复输入，请更换去重语料")
                seen.add(key)
                sig.update(line)
                out.write(line)
            require(sha(corpus) == doc["dataset_sha256"], "生成期间语料发生改变")
        except BaseException:
            out.close()
            path.unlink()
            raise
    save(parent / "data.json", dict(data_sha256=sig.hexdigest(), plan_sha256=sha(plan),
                                    dataset_sha256=doc["dataset_sha256"], requests=doc["requests"]))
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--corpus", type=Path, required=True)
    args = parser.parse_args()
    print(generate(args.plan, args.corpus))
