"""Probe ModelScope for candidate ECom-Stream-CN image sources.

Usage:
    python code/00_probe_sources.py

Prints dataset metadata (namespace/name/size/license/downloads) and, for the
top candidates, the file listing so we can judge whether the layout is usable.
"""
from __future__ import annotations

import json
import sys
import urllib.parse
import urllib.request

SEARCH = "https://www.modelscope.cn/api/v1/dolphin/datasets?Query={q}&PageSize=10&PageNumber=1"
FILES = "https://www.modelscope.cn/api/v1/datasets/{ns}/{name}/repo/files?Revision=master&Root="

QUERIES = ["RPC", "retail product", "电商", "fashion", "商品", "product", "淘宝"]
INTERESTING = {"rpc", "www2025-train", "fashion-1k", "h-and-m-fashion-caption",
               "deepfashion2", "clip_training_caption_dataset", "multi-cpr-ecom"}


def get_json(url: str, timeout: int = 40):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 research-probe"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8", "replace"))


def search(q: str) -> list[dict]:
    data = get_json(SEARCH.format(q=urllib.parse.quote(q)))
    return data.get("Data") or []


def list_files(ns: str, name: str):
    try:
        data = get_json(FILES.format(ns=ns, name=name))
    except Exception as e:  # noqa: BLE001
        return f"<error {type(e).__name__}: {e}>"
    if data.get("Code") != 200:
        return f"<api Code={data.get('Code')} {data.get('Message')}>"
    files = (data.get("Data") or {}).get("Files") or []
    if not files:
        return "<no files at Root=; dataset may use a different layout>"
    out = []
    for f in files[:40]:
        size_mb = (f.get("Size") or 0) / 1024**2
        out.append(f"  {f.get('Name'):<60} {size_mb:10.1f} MB")
    if len(files) > 40:
        out.append(f"  ... {len(files) - 40} more")
    return "\n".join(out)


def main() -> int:
    seen: dict[str, dict] = {}
    for q in QUERIES:
        print(f"\n{'='*100}\nQUERY: {q}\n{'='*100}")
        try:
            rows = search(q)
        except Exception as e:  # noqa: BLE001
            print(f"  search failed: {type(e).__name__}: {e}")
            continue
        for d in rows:
            key = f"{d.get('Namespace')}/{d.get('Name')}"
            seen[key] = d
            size_gb = (d.get("StorageSize") or 0) / 1024**3
            print(f"  {key:<55} {size_gb:8.2f} GB  dl={d.get('Downloads', 0):<8} "
                  f"{d.get('License', '')}")
            print(f"      {(d.get('Description') or d.get('ChineseName') or '')[:150]}")

    print(f"\n\n{'='*100}\nCANDIDATE FILE LISTINGS\n{'='*100}")
    for key, d in seen.items():
        short = d.get("Name", "").lower()
        if short in INTERESTING:
            print(f"\n--- {key}  [{d.get('License','')}]")
            print(list_files(d["Namespace"], d["Name"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
