"""Acquire the source datasets for ECom-Stream-CN, reproducibly and idempotently.

Everything comes from ModelScope rather than HuggingFace: from this network
HuggingFace (and hf-mirror) are unreachable while ModelScope sustains several MB/s.

Sources
-------
OpenDataLab/RPC                     12.8 GB  CC BY-NC-SA 4.0   main image source
Codatta/Fashion-1K                   0.15 GB openrail          small fashion set (sanity tests)
AI-ModelScope/h-and-m-fashion-caption 5.9 GB Apache-2.0         optional fashion caption pairs

Qwen/Qwen2.5-VL-3B-Instruct          7.2 GB  Apache-2.0        local annotator

Skipped by `--check` if already present, so re-running is cheap. Raw files are
never modified after download.

Usage
-----
    python code/01_download_sources.py --check              # report only
    python code/01_download_sources.py --only rpc
    python code/01_download_sources.py --only model
    python code/01_download_sources.py --all
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import common as C

SOURCES = {
    "rpc": {
        "repo_type": "dataset", "repo": "OpenDataLab/RPC",
        "dest": C.RAW / "RPC", "license": "CC BY-NC-SA 4.0",
        "marker": "retail/instances_train2019.json",
        "used_for": "main streaming cross-modal hashing benchmark",
    },
    "fashion1k": {
        "repo_type": "dataset", "repo": "Codatta/Fashion-1K",
        "dest": C.RAW / "Fashion-1K", "license": "openrail",
        "marker": "",
        "used_for": "small fashion set for pipeline sanity checks",
    },
    "hmcaption": {
        "repo_type": "dataset", "repo": "AI-ModelScope/h-and-m-fashion-caption",
        "dest": C.RAW / "h-and-m-fashion-caption", "license": "Apache License 2.0",
        "marker": "",
        "used_for": "optional fashion image-caption pairs",
    },
    "model": {
        "repo_type": "model", "repo": "Qwen/Qwen2.5-VL-3B-Instruct",
        "dest": C.QWEN_DIR, "license": "Apache License 2.0",
        "marker": "model.safetensors.index.json",
        "used_for": "local Chinese annotation model",
    },
    # ---- M0/M1 external benchmarks + frozen teachers ----
    "mir": {
        "repo_type": "dataset", "repo": "yangkq/MIR-FLICKR25K",
        "dest": C.RAW / "MIR-FLICKR25K", "license": "Apache License 2.0",
        "markers": ["FLICKR-25K_DCMH.mat"],
        "used_for": "MIRFLICKR-25K benchmark; the .mat holds IAll images (20015x3x224x224), "
                    "LAll labels (24 classes) and YAll tags (1386) - no separate image download",
    },
    "coco": {
        "repo_type": "dataset", "repo": "OmniData/COCO_2014",
        "dest": C.RAW / "COCO_2014", "license": "CC BY 4.0",
        "markers": ["raw/train2014.zip", "raw/val2014.zip", "raw/annotations_trainval2014.zip"],
        "files": ["raw/train2014.zip", "raw/val2014.zip", "raw/annotations_trainval2014.zip"],
        "used_for": "MS-COCO 2014 benchmark (train+val images, 80 concepts); test2014 omitted",
    },
    "clip_en": {
        "repo_type": "model", "repo": "openai-mirror/clip-vit-base-patch16",
        "dest": C.MODELS / "clip-vit-base-patch16", "license": "MIT",
        "marker": "pytorch_model.bin",
        "used_for": "frozen English CLIP ViT-B/16 teacher for MIRFLICKR / MS-COCO",
    },
    "clip_zh": {
        "repo_type": "model", "repo": "AI-ModelScope/chinese-clip-vit-base-patch16",
        "dest": C.MODELS / "chinese-clip-vit-base-patch16", "license": "Apache License 2.0",
        "marker": "pytorch_model.bin",
        "used_for": "frozen Chinese-CLIP ViT-B/16 teacher for ECom-Stream-CN",
    },
}


def is_present(key: str) -> bool:
    src = SOURCES[key]
    dest = Path(src["dest"])
    if not dest.exists():
        return False
    markers = src.get("markers") or ([src["marker"]] if src.get("marker") else [])
    if markers:
        return all((dest / m).exists() for m in markers)
    return any(dest.rglob("*"))


def download(key: str) -> int:
    """Fetch a source through the ModelScope Python API.

    The CLI (`modelscope download --repo ...`) broke in modelscope 1.40: `--repo`
    is now ambiguous against `--repo-type`/`--repo_type`, so every CLI download
    exits 2 with an argparse error. Calling snapshot_download directly sidesteps
    the argparse layer and also lets us select individual files.
    """
    src = SOURCES[key]
    dest = Path(src["dest"])
    dest.mkdir(parents=True, exist_ok=True)
    try:
        from modelscope.hub.snapshot_download import snapshot_download
    except Exception as exc:  # noqa: BLE001
        print(f"modelscope SDK unavailable: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    patterns = list(src.get("files") or []) or None
    print(f"+ snapshot_download(repo_id={src['repo']!r}, repo_type={src['repo_type']!r}, "
          f"local_dir={str(dest)!r}, allow_patterns={patterns})", flush=True)
    try:
        snapshot_download(repo_id=src["repo"], repo_type=src["repo_type"],
                          local_dir=str(dest), allow_patterns=patterns)
        return 0
    except Exception as exc:  # noqa: BLE001
        print(f"download failed for {key}: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=sorted(SOURCES), default=None)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    C.set_utf8_stdout()
    keys = [args.only] if args.only else (sorted(SOURCES) if args.all else [])
    if not keys and not args.check:
        ap.print_help()
        return 0
    if args.check:
        keys = sorted(SOURCES)

    rc = 0
    for key in keys:
        src = SOURCES[key]
        present = is_present(key)
        size_gb = 0.0
        if present:
            try:
                size_gb = sum(p.stat().st_size for p in Path(src["dest"]).rglob("*")
                              if p.is_file()) / 1024**3
            except Exception:
                pass
        status = "PRESENT" if present else "MISSING"
        print(f"{key:<12} {status:<8} {size_gb:6.2f} GB  {src['repo']:<42} {src['license']}")
        if args.check or (present and not args.force):
            if present:
                C.append_manifest(C.Source(
                    key=key, repo=src["repo"],
                    url=f"https://www.modelscope.cn/{src['repo_type']}s/{src['repo']}",
                    license=src["license"], local_dir=str(src["dest"]),
                    used_for=src["used_for"],
                    notes=f"{size_gb:.2f} GB on disk",
                ))
            continue
        rc |= download(key)

    if args.check:
        print("\nUse --all to fetch everything, or --only <key> for one source.")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
