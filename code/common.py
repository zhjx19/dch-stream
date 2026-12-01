"""Shared paths, IO helpers and manifest utilities for the ECom-Stream-CN build.

Layout (relative to the project root):
    data/raw/            immutable downloads          (never edited by hand)
    data/interim/        VLM annotations              (jsonl, append-only, resumable)
    data/processed/      final dataset (parquet/jsonl + images manifest)
    data/meta/           category maps, task splits, stats
    models/              local model weights
    refine-logs/         experiment plan, tracker and run logs
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from dataclasses import dataclass, field, asdict
from datetime import date
from pathlib import Path
from typing import Any, Iterable, Iterator

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RAW = DATA / "raw"
INTERIM = DATA / "interim"
PROCESSED = DATA / "processed"
META = DATA / "meta"
MODELS = ROOT / "models"
LOGS = ROOT / "refine-logs"

for _d in (RAW, INTERIM, PROCESSED, META, MODELS, LOGS):
    _d.mkdir(parents=True, exist_ok=True)

QWEN_DIR = MODELS / "Qwen2.5-VL-3B-Instruct"
CAPTIONS_JSONL = INTERIM / "captions.jsonl"

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def set_utf8_stdout() -> None:
    """Force UTF-8 so Chinese logs survive the Windows console codepage."""
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass


def stable_id(*parts: str) -> str:
    """Deterministic short id, so re-running the build never renames items."""
    h = hashlib.sha1("\x1f".join(parts).encode("utf-8")).hexdigest()[:12]
    return h


def slug(text: str, maxlen: int = 40) -> str:
    s = re.sub(r"[^\w\u4e00-\u9fff]+", "-", str(text).strip().lower())
    return s.strip("-")[:maxlen] or "na"


def iter_images(root: Path) -> Iterator[Path]:
    for p in sorted(root.rglob("*")):
        if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES:
            yield p


def write_jsonl(path: Path, rows: Iterable[dict], append: bool = False) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    mode = "a" if append else "w"
    n = 0
    with path.open(mode, encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
    return n


def read_jsonl(path: Path) -> Iterator[dict]:
    if not path.exists():
        return
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                yield json.loads(line)


def read_done_ids(path: Path) -> set[str]:
    """Ids already annotated, so a killed run can resume instead of restarting."""
    done: set[str] = set()
    for row in read_jsonl(path):
        iid = row.get("item_id")
        if iid:
            done.add(iid)
    return done


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


@dataclass
class Source:
    """One acquired dataset, recorded in data/manifest.md for provenance."""
    key: str
    repo: str
    url: str
    license: str
    collected: str = field(default_factory=lambda: date.today().isoformat())
    n_items: int = 0
    n_images: int = 0
    local_dir: str = ""
    used_for: str = ""
    notes: str = ""

    def as_row(self) -> dict:
        return asdict(self)


MANIFEST = DATA / "manifest.md"
_HEADER = (
    "# Data Manifest\n\n"
    "Every acquired dataset is recorded here: source, license, collection date and\n"
    "how it is used. Raw files under `data/raw/` are never edited by hand.\n\n"
    "| Key | Repo | URL | License | Collected | Items | Images | Local dir | Used for | Notes |\n"
    "|---|---|---|---|---|---|---|---|---|---|\n"
)


def append_manifest(src: Source) -> None:
    if not MANIFEST.exists():
        MANIFEST.write_text(_HEADER, encoding="utf-8")
    text = MANIFEST.read_text(encoding="utf-8")
    if f"| {src.key} |" in text:
        return
    row = (f"| {src.key} | {src.repo} | {src.url} | {src.license} | {src.collected} "
           f"| {src.n_items} | {src.n_images} | `{src.local_dir}` | {src.used_for} | {src.notes} |\n")
    with MANIFEST.open("a", encoding="utf-8") as fh:
        fh.write(row)


def log(msg: str) -> None:
    print(f"[{date.today().isoformat()}] {msg}", flush=True)
