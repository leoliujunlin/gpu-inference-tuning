"""Validate the release snapshot, list scripts and extract offline reproduction kits."""
import argparse
import base64
from hashlib import sha256
import io
import json
from pathlib import Path
import re
import zipfile

ROOT = Path(__file__).resolve().parents[1]
GUIDE = ROOT / "guides/vllm-0.34.0.html"
CATALOG = ROOT / "recipes/catalog.json"


def check(ok, message):
    if not ok:
        raise ValueError(str(message))


def guide_data():
    body = GUIDE.read_text(encoding="utf-8")
    raw = body.split('<script id="records" type="application/json">', 1)[1].split("</script>", 1)[0]
    return json.loads(raw)


def material():
    data = guide_data()
    entries, output = {}, {}
    for group in data["groups"]:
        for row in group["rows"]:
            key, extra = row["id"], row["extra"]
            check(re.fullmatch("[a-z0-9-]+", key) and key not in entries, key)
            entry = {k: row[k] for k in ("gpu", "cards", "scene", "version", "parallel", "path",
                                         "alias", "port", "notes", "pending")}
            kind = extra["kind"] if extra else None
            check(not extra or kind in {"observer", "custom"}, key)
            entry.update(model=data["models"][row["model"]], interface=row["result"]["interface"],
                         extension=extra["name"] if kind == "custom" else None,
                         baseline="separate" if row["alternate"] else "observer-removed" if extra else "measured")
            if kind == "observer":
                entry["observation"] = extra["name"]
            if kind == "custom" and not row["alternate"] and "step5_sm90_scores.py" in extra["files"]:
                entry["baseline"] = "native-scoring"
            if row["baseResult"]:
                entry["baseline"] = "measured"
                entry["observation"] = "仅 DP8 对照使用"
            entries[key] = entry
            check(isinstance(row["command"], str) and "vllm serve " in row["command"], key)
            if not extra:
                continue
            blob = base64.b64decode(extra["archive"], validate=True)
            check(sha256(blob).hexdigest() == extra["digest"] and len(blob) == extra["size"], key)
            with zipfile.ZipFile(io.BytesIO(blob)) as z:
                check(sorted(z.namelist()) == sorted(extra["files"]), key)
                sums = json.loads(z.read("checksums.json"))
                check(set(sums) == set(z.namelist()) - {"checksums.json"}, key)
                for name, ref in extra["files"].items():
                    check(re.fullmatch(r"[\w-]+\.(py|sh|json)", name), name)
                    value = z.read(name)
                    check(sha256(value).hexdigest().startswith(ref) and value.decode() == data["sources"][ref], name)
                    if name in sums:
                        check(sha256(value).hexdigest() == sums[name], name)
                    if name == "start.sh":
                        check(value.decode("utf-8").rstrip().endswith(extra["command"].rstrip()),
                              f"启动器与实测命令不一致 {key}")
                    if name.endswith(".py"):
                        compile(value, name, "exec")
                    output[f"extensions/{key}/{name}"] = value
    output["recipes/catalog.json"] = (json.dumps(entries, ensure_ascii=False, indent=2) + "\n").encode()
    return output


def sync(write=False):
    files = material()
    for name, value in files.items():
        dest = ROOT / name
        if write and not dest.exists():
            dest.parent.mkdir(exist_ok=True, parents=True)
            dest.write_bytes(value)
        check(dest.is_file() and dest.read_bytes() == value, f"与离线指南不一致 {name}")
    print(f"OK  {len(files)} files")


def catalog():
    result = json.loads(CATALOG.read_text(encoding="utf-8"))
    for entry in sorted((ROOT / "recipes/additions").glob("*.json")):
        key = entry.stem
        check(re.fullmatch("[a-z0-9-]+", key) and key not in result and entry.with_suffix(".sh").is_file(), entry)
        result[key] = json.loads(entry.read_text(encoding="utf-8"))
    return result


def launches(*, baseline=False, measured=False):
    """Use the tuned command without optional instrumentation unless requested."""
    def select(row):
        extra = row["extra"]
        if baseline or row["baseResult"] or not extra:
            return row
        return extra if measured or extra["kind"] == "custom" else row

    return {row["id"]: select(row) for group in guide_data()["groups"] for row in group["rows"]}


def lookup(key, *, baseline=False, measured=False):
    meta = catalog().get(key)
    check(meta is not None, f"未知配方 {key}")
    selected = launches(baseline=baseline, measured=measured).get(key)
    if selected is None:
        addition = ROOT / "recipes/additions" / (key + ".sh")
        check(addition.is_file(), f"指南中找不到 {key}，请核对索引")
        return addition.read_text(encoding="utf-8"), meta
    if not baseline:
        meta.pop("baseline", None)
        if not measured or selected.get("baseResult"):
            meta.pop("observation", None)
        if selected.get("kind"):
            meta.update({k: selected[k] for k in ("parallel", "alias", "port", "path")})
            meta["launcher"] = f"extensions/{key}/start.sh"
            if selected["steps"]:
                meta["steps"] = selected["steps"]
    script = selected["command"]
    if not measured and "launcher" in meta:
        script = "bash " + meta["launcher"]
    return "#!/usr/bin/env bash\nset -euo pipefail\n" + script + "\n", meta


def command(key):
    """Keep the standalone baseline for the fixed-workload planner."""
    return lookup(key, baseline=True)[0]


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="action", required=True)
    ls = sub.add_parser("list")
    for field in ("gpu", "model", "version", "scene", "cards"):
        ls.add_argument("--" + field)
    show = sub.add_parser("show")
    show.add_argument("id")
    variant = show.add_mutually_exclusive_group()
    variant.add_argument("--baseline", action="store_true", help="取不加载自定义优化的独立基线")
    variant.add_argument("--measured", action="store_true", help="查看原测 vllm serve 命令，包含当时的观测参数")
    sub.add_parser("verify")
    sub.add_parser("extract", help="仅补齐索引和扩展包，不创建基础脚本或覆盖已有文件")
    opts = cli.parse_args()
    if opts.action in {"verify", "extract"}:
        sync(opts.action == "extract")
    elif opts.action == "show":
        import sys
        script, meta = lookup(opts.id, baseline=opts.baseline, measured=opts.measured)
        if meta.get("interface") == "/v1/chat/completions":
            meta["usage"] = "历史测量使用 Chat。定长工具只支持 /v1/completions，切换接口需重测基线。见 docs/aisbench.md"
        elif meta.get("baseline") == "native-scoring":
            meta["usage"] = "基础命令使用原生打分。复现实测推荐需加载 SM90 合并打分内核，见 extensions/README.md"
        print(json.dumps(meta, ensure_ascii=False, indent=2), file=sys.stderr)
        print(script, end="")
    else:
        selected = launches()
        for key, row in catalog().items():
            if opts.model and opts.model.lower() not in row["model"].lower():
                continue
            if all(getattr(opts, k) is None or str(row[k]).lower() == getattr(opts, k).lower()
                   for k in ("scene", "gpu", "version", "cards")):
                parallel = selected.get(key, row)["parallel"]
                extra = f"自定义代码 · {row['extension']}" if row.get("extension") else ""
                print(f"{key:28} {row['model']:26} {row['gpu']} × {row['cards']}   "
                      f"{row['version']}  {parallel}  {extra}  {' '.join(row['notes'])}".rstrip())


if __name__ == "__main__":
    main()
