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


def material():
    body = GUIDE.read_text(encoding="utf-8")
    raw = body.split('<script id="records" type="application/json">', 1)[1].split("</script>", 1)[0]
    data = json.loads(raw)
    entries, output = {}, {}
    for group in data["groups"]:
        for row in group["rows"]:
            key, extra = row["id"], row["extra"]
            check(re.fullmatch("[a-z0-9-]+", key) and key not in entries, key)
            entry = {k: row[k] for k in ("gpu", "cards", "scene", "version", "parallel", "path",
                                         "alias", "port", "notes", "pending")}
            entry.update(model=data["models"][row["model"]], interface=row["result"]["interface"],
                         extension=extra["name"] if extra else None,
                         baseline="separate" if row["alternate"] else "observer-removed" if extra else "measured")
            if row["baseResult"]:
                entry["baseline"] = "measured"
                entry["extension"] = "DP8 专项"
            entries[key] = entry
            output[f"recipes/{key}.sh"] = ("#!/usr/bin/env bash\nset -euo pipefail\n" + row["command"] + "\n").encode()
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


def script(key):
    check(key in catalog(), f"未知配方 {key}")
    name = key + ".sh"
    path = ROOT / "recipes" / name
    return path if path.exists() else ROOT / "recipes/additions" / name


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="action", required=True)
    ls = sub.add_parser("list")
    for field in ("gpu", "model", "version", "scene", "cards"):
        ls.add_argument("--" + field)
    show = sub.add_parser("show")
    show.add_argument("id")
    sub.add_parser("verify")
    sub.add_parser("extract", help="仅从快照补齐缺失文件，不覆盖已有文件")
    opts = cli.parse_args()
    if opts.action in {"verify", "extract"}:
        sync(opts.action == "extract")
    elif opts.action == "show":
        import sys
        path = script(opts.id)
        print(json.dumps(catalog()[opts.id], ensure_ascii=False, indent=2), file=sys.stderr)
        print(path.read_text(encoding="utf-8"), end="")
    else:
        for key, row in catalog().items():
            if opts.model and opts.model.lower() not in row["model"].lower():
                continue
            if all(getattr(opts, k) is None or str(row[k]).lower() == getattr(opts, k).lower()
                   for k in ("scene", "gpu", "version", "cards")):
                print(f"{key:28} {row['model']:26} {row['gpu']} × {row['cards']}   "
                      f"{row['version']}  {row['parallel']}  {' '.join(row['notes'])}")


if __name__ == "__main__":
    main()
