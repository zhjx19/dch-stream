"""Assemble ECom-Stream-CN from RPC metadata + VLM annotations into a finished dataset.

Produces
--------
data/processed/items.parquet     final item table (one row per image)
data/meta/tasks.json             streaming task definitions, two protocols
data/meta/stats.json             dataset statistics
data/processed/DATASET_CARD.md   human-readable card (for the paper appendix)
data/manifest.md                 provenance entry (appended)

Streaming protocols
-------------------
CI (class-incremental)
    The 200 product SKUs are partitioned into 20 tasks of 10 SKUs. Later tasks
    introduce SKUs never seen before -> tests catastrophic forgetting.
    Two orderings are emitted so task-order sensitivity can be ablated:
      ci_random     SKUs shuffled
      ci_semantic   SKUs grouped by supercategory (a task introduces a whole family)

DI (data/domain-incremental)
    The domain (not the label set) changes: train2019 images are clean studio shots
    of a single product, while test/val2019 are cluttered checkout scenes holding
    many products. Train on studio shots, then stream in checkout scenes -> a
    realistic supplier/photography shift, and the same bed later used for the
    retrieval test-time-adaptation paper.

Usage
-----
    python code/03_build_stream.py --per-sku 100
    python code/03_build_stream.py --per-sku 100 --n-tasks 20
"""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import common as C


def load_joined(captions_path: Path, per_sku: int | None) -> list[dict]:
    """Captions are the source of truth: an item only exists once annotated.

    Attributes are re-normalised on load so datasets built from older annotation
    files (before type unification) still serialise to parquet.
    """
    import importlib
    cap = importlib.import_module("02_caption_qwen")

    rows: list[dict] = []
    for row in C.read_jsonl(captions_path):
        row["attributes"] = cap.normalise_attrs(row.get("attributes") or {})
        rows.append(row)
    if not rows:
        raise SystemExit(f"no captions at {captions_path}; run 02_caption_qwen.py first")

    if per_sku:
        buckets: dict[int, list[dict]] = defaultdict(list)
        for r in rows:
            buckets[int(r["sku_id"])].append(r)
        trimmed: list[dict] = []
        for sku in sorted(buckets):
            bucket = sorted(buckets[sku], key=lambda r: r["item_id"])
            trimmed.extend(bucket[:per_sku])
        rows = trimmed
    return rows


def even_chunks(seq: list, n_chunks: int) -> list[list]:
    """Split into n_chunks parts of near-equal size.

    Naive `range(0, len, len//n)` leaves a large remainder in the final chunk
    (observed: the last CI task collected 28 SKUs instead of 10), which would make the
    last streaming task three times heavier than the rest.
    """
    n_chunks = max(1, min(n_chunks, len(seq)))
    base, extra = divmod(len(seq), n_chunks)
    out: list[list] = []
    start = 0
    for i in range(n_chunks):
        size = base + (1 if i < extra else 0)
        out.append(seq[start:start + size])
        start += size
    return out


def build_ci_tasks(rows: list[dict], n_tasks: int, ordering: str, seed: int) -> list[dict]:
    skus = sorted({int(r["sku_id"]) for r in rows})
    rng = random.Random(seed)

    if ordering == "random":
        order = skus[:]
        rng.shuffle(order)
    elif ordering == "semantic":
        by_super: dict[str, list[int]] = defaultdict(list)
        for r in rows:
            by_super[str(r.get("supercategory") or "unknown")].append(int(r["sku_id"]))
        supers = sorted(by_super)
        rng.shuffle(supers)
        order = [s for sup in supers for s in sorted(set(by_super[sup]))]
    else:
        raise ValueError(f"unknown ordering: {ordering}")

    chunks = even_chunks(order, n_tasks)

    tasks = []
    for t, sku_chunk in enumerate(chunks):
        members = [r["item_id"] for r in rows if int(r["sku_id"]) in set(sku_chunk)]
        tasks.append({
            "task_id": t,
            "skus": sorted(sku_chunk),
            "supercategories": sorted({str(r.get("supercategory") or "")
                                       for r in rows if int(r["sku_id"]) in set(sku_chunk)}),
            "n_items": len(members),
            "n_new_skus": len(sku_chunk),
        })
    return tasks


def build_di_tasks(rows: list[dict], n_tasks: int, seed: int) -> list[dict]:
    """Domain-incremental: order by domain, keeping the label set growing steadily."""
    studio = [r for r in rows if r["split"] == "train2019"]
    checkout = [r for r in rows if r["split"] in ("test2019", "val2019")]
    rng = random.Random(seed)
    rng.shuffle(checkout)

    tasks: list[dict] = []
    if studio:
        tasks.append({
            "task_id": 0, "domain": "studio_single_product", "split": "train2019",
            "n_items": len(studio),
            "n_new_skus": len({int(r["sku_id"]) for r in studio}),
            "skus": sorted({int(r["sku_id"]) for r in studio}),
            "supercategories": sorted({str(r.get("supercategory") or "") for r in studio}),
        })
    if checkout:
        for t, chunk in enumerate(even_chunks(checkout, max(1, n_tasks - 1)), start=1):
            if not chunk:
                continue
            tasks.append({
                "task_id": t, "domain": "checkout_scene", "split": "test/val2019",
                "n_items": len(chunk),
                "n_new_skus": len({int(r["sku_id"]) for r in chunk}),
                "skus": sorted({int(r["sku_id"]) for r in chunk}),
                "supercategories": sorted({str(r.get("supercategory") or "") for r in chunk}),
            })
    return tasks


def compute_stats(rows: list[dict], ci_tasks: list[dict], di_tasks: list[dict]) -> dict:
    cap_len = [len(r.get("caption_clean") or "") for r in rows]
    title_len = [len(r.get("title_seller") or "") for r in rows]
    sku_counts = Counter(int(r["sku_id"]) for r in rows)
    return {
        "n_items": len(rows),
        "n_skus": len(sku_counts),
        "n_supercategories": len({r.get("supercategory") for r in rows}),
        "by_split": dict(Counter(r["split"] for r in rows)),
        "items_per_sku": {
            "min": min(sku_counts.values()), "median": sorted(sku_counts.values())[len(sku_counts)//2],
            "max": max(sku_counts.values()),
        },
        "caption_clean_len_chars": {"min": min(cap_len), "mean": round(sum(cap_len)/len(cap_len), 1),
                                    "max": max(cap_len)},
        "title_seller_len_chars": {"min": min(title_len), "mean": round(sum(title_len)/len(title_len), 1),
                                   "max": max(title_len)},
        "title_styles": dict(Counter((r.get("title_style") or "").split("：")[0] for r in rows)),
        "has_real_chinese_name": sum(1 for r in rows if r.get("cn_name")),
        "has_barcode": sum(1 for r in rows if r.get("barcode")),
        "n_ci_tasks": len(ci_tasks),
        "n_di_tasks": len(di_tasks),
        "ci_task_sizes": [t["n_items"] for t in ci_tasks],
        "di_task_sizes": [t["n_items"] for t in di_tasks],
        "annotation_model": sorted({r.get("vlm_model", "") for r in rows}),
        "prompt_version": sorted({r.get("prompt_version", "") for r in rows}),
    }


def write_card(stats: dict, args, out: Path) -> None:
    s = stats
    lines = [
        "# ECom-Stream-CN",
        "",
        f"Chinese e-commerce image-text retrieval dataset for **streaming / continual** "
        f"cross-modal hashing. Built from RPC (Retail Product Checkout) images plus "
        f"local Qwen2.5-VL-3B annotations.",
        "",
        "## Composition",
        f"- Items: **{s['n_items']}** images",
        f"- Product SKUs (classes): **{s['n_skus']}** across **{s['n_supercategories']}** supercategories",
        f"- Splits: `{s['by_split']}`",
        f"- Items per SKU: min {s['items_per_sku']['min']} / median {s['items_per_sku']['median']} "
        f"/ max {s['items_per_sku']['max']}",
        f"- Real Chinese product names: {s['has_real_chinese_name']} items; "
        f"barcodes: {s['has_barcode']} items",
        "",
        "## Text fields (three granularities, deliberately different difficulty)",
        "| field | origin | role |",
        "|---|---|---|",
        "| `cn_name` | RPC ground truth (`__raw_Chinese_name_df`) | authentic, terse, brand-bearing — **hardest text** |",
        "| `title_seller` | Qwen2.5-VL, persona-seeded | seller-style, noisy/incomplete — realistic |",
        "| `caption_clean` | Qwen2.5-VL, greedy | faithful description — easy text / upper bound |",
        "",
        f"`title_seller` personas: {json.dumps(s['title_styles'], ensure_ascii=False)}",
        f"Length: caption {s['caption_clean_len_chars']}, title {s['title_seller_len_chars']}",
        "",
        "## Streaming protocols",
        f"- **CI (class-incremental)**: {s['n_ci_tasks']} tasks, sizes {s['ci_task_sizes']}. "
        "Later tasks introduce SKUs never seen before.",
        "  Two orderings provided: `ci_random` and `ci_semantic` (SKUs grouped by supercategory).",
        f"- **DI (domain-incremental)**: {s['n_di_tasks']} tasks, sizes {s['di_task_sizes']}. "
        "Task 0 is clean single-product studio shots; later tasks are cluttered checkout scenes "
        "(natural domain shift).",
        "",
        "## Annotation provenance",
        f"- Model: {s['annotation_model']}, prompt `{s['prompt_version']}`, nf4 4-bit, greedy decoding",
        f"- Persona-seeded title generation gives text diversity without sampling-induced "
        f"factual instability (sampling at T=0.7 was observed to produce different brand reads "
        f"for the same image).",
        "",
        "## Known limitations (state these in the paper)",
        "- Captions are VLM-generated at 256x256 perceived resolution, matched to the CLIP input "
        "scale. Fine package text is therefore partially unreadable; `package_text` is best-effort.",
        "- The 3B annotator misclassifies some cluttered checkout scenes; a quality gate rejects "
        "malformed records (short title, missing category or colour) rather than keeping them.",
        "- RPC is a supermarket-product benchmark; category coverage is 17 food/household "
        "supercategories, not the full e-commerce taxonomy.",
        "",
        "## License",
        "RPC is distributed under CC BY-NC-SA 4.0. This derived dataset inherits that license "
        "and is **for non-commercial research use only**. Redistribution must carry the same terms.",
        "",
        f"Build arguments: `per_sku={args.per_sku}`, `n_tasks={args.n_tasks}`, `seed={args.seed}`",
    ]
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--captions", type=Path, default=C.CAPTIONS_JSONL)
    ap.add_argument("--per-sku", type=int, default=100)
    ap.add_argument("--n-tasks", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    C.set_utf8_stdout()
    rows = load_joined(args.captions, args.per_sku)
    C.log(f"joined items={len(rows)} from {args.captions}")

    ci_random = build_ci_tasks(rows, args.n_tasks, "random", args.seed)
    ci_semantic = build_ci_tasks(rows, args.n_tasks, "semantic", args.seed)
    di_tasks = build_di_tasks(rows, args.n_tasks, args.seed)

    sku_to_task = {}
    for t in ci_random:
        for s in t["skus"]:
            sku_to_task[int(s)] = t["task_id"]
    for r in rows:
        r["ci_task"] = sku_to_task.get(int(r["sku_id"]), -1)

    di_split_to_task = {}
    for t in di_tasks:
        key = t.get("domain")
        di_split_to_task.setdefault(key, []).append(t["task_id"])

    table = C.PROCESSED / "items.parquet"
    try:
        import pandas as pd
        df = pd.DataFrame(rows)
        df.to_parquet(table, index=False)
        written = f"{table} ({len(df)} rows)"
    except Exception as exc:  # noqa: BLE001
        table = C.PROCESSED / "items.jsonl"
        C.write_jsonl(table, rows)
        written = f"{table} ({len(rows)} rows)"
        C.log(f"WARNING parquet failed ({type(exc).__name__}: {str(exc)[:150]}); "
              f"fell back to jsonl")

    C.write_json(C.META / "tasks.json", {
        "protocols": {
            "ci_random": {"type": "class_incremental", "ordering": "random", "tasks": ci_random},
            "ci_semantic": {"type": "class_incremental", "ordering": "semantic", "tasks": ci_semantic},
            "di_domain": {"type": "domain_incremental", "ordering": "domain", "tasks": di_tasks},
        },
        "item_ci_task_field": "ci_task",
        "note": "ci_task in items.parquet follows ci_random; other orderings are in this file.",
    })

    stats = compute_stats(rows, ci_random, di_tasks)
    stats["parquet"] = written
    C.write_json(C.META / "stats.json", stats)
    write_card(stats, args, C.PROCESSED / "DATASET_CARD.md")

    C.append_manifest(C.Source(
        key="ecom_stream_cn",
        repo="derived from OpenDataLab/RPC",
        url="https://www.modelscope.cn/datasets/OpenDataLab/RPC",
        license="CC BY-NC-SA 4.0 (inherited)",
        n_items=len(rows),
        n_images=len(rows),
        local_dir=str(C.PROCESSED),
        used_for="main streaming cross-modal hashing benchmark",
        notes="images from RPC; text = RPC cn_name + Qwen2.5-VL title/caption; "
              f"per_sku={args.per_sku}",
    ))

    C.log(f"wrote {written}")
    C.log(f"wrote {C.META/'tasks.json'} | {C.META/'stats.json'} | {C.PROCESSED/'DATASET_CARD.md'}")
    print(json.dumps({k: v for k, v in stats.items()
                      if k in ("n_items", "n_skus", "by_split", "items_per_sku",
                               "ci_task_sizes", "di_task_sizes")},
                     ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
