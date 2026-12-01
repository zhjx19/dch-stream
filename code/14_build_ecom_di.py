"""R014 - build the ECom-Stream-CN *domain-incremental* (DI) benchmark.

Why a separate benchmark
------------------------
The static benchmark (`10_build_ecom_bench.py`) deliberately used only studio
shots because `items.parquet` stores just the largest-bbox product per image,
so a checkout scene (mean 11.7 products) would have been scored with a single
incomplete label. For DI we need both domains, so the labels are rebuilt here
from RPC's COCO annotations: every product present in an image becomes a label.

Protocol
--------
Task 0 is the clean single-product **studio** domain (train2019); tasks 1..T-1
stream in the cluttered **checkout** domain (test2019 + val2019) in chunks. The
domain changes, the label space does not - so this measures domain-incremental
forgetting, and is the more realistic e-commerce setting (a catalogue of studio
shots, then live checkout imagery).

Evaluation is per seen domain: for domain d, queries of d are ranked against the
gallery of d. Forgetting is then the drop on the earliest domain(s).

Memory note: RPC is CC BY-NC-SA 4.0; derived data inherits it.

Usage
-----
    python code/14_build_ecom_di.py --n-tasks 11 --n-train 10000 --n-query 3000
"""
from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

import common as C

BENCH = C.PROCESSED / "bench"
ITEMS = C.PROCESSED / "items.parquet"
RPC = C.RAW / "RPC" / "retail"
SPLITS = ("train2019", "val2019", "test2019")


def rebuild_labels() -> dict[tuple[str, str], set[int]]:
    """(split, file_name) -> set(category_id), straight from RPC annotations."""
    out: dict[tuple[str, str], set[int]] = {}
    for split in SPLITS:
        d = json.loads((RPC / f"instances_{split}.json").read_text(encoding="utf-8"))
        by_img: dict[int, set[int]] = defaultdict(set)
        for a in d["annotations"]:
            by_img[int(a["image_id"])].add(int(a["category_id"]))
        for im in d["images"]:
            out[(split, im["file_name"])] = by_img.get(int(im["id"]), set())
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-tasks", type=int, default=11, help="1 studio + (n-1) checkout")
    ap.add_argument("--n-train", type=int, default=10000)
    ap.add_argument("--n-query", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    C.set_utf8_stdout()

    df = pd.read_parquet(ITEMS).reset_index(drop=True)
    lab_map = rebuild_labels()
    C.log(f"ecom-di: {len(df)} sampled items; rebuilt labels for "
          f"{len(lab_map)} (split,file) keys")

    sku_ids = sorted(df["sku_id"].unique().tolist())
    sku_pos = {s: i for i, s in enumerate(sku_ids)}
    n_cls = len(sku_ids)

    labels = np.zeros((len(df), n_cls), dtype=np.uint8)
    n_labels = np.zeros(len(df), dtype=np.int32)
    for i, row in enumerate(df.itertuples(index=False)):
        split = row.split
        fname = Path(row.image).name
        cats = lab_map.get((split, fname))
        if cats is None:
            cats = {int(row.sku_id)}                 # fall back to the primary SKU
        pos = [sku_pos[int(c)] for c in cats if int(c) in sku_pos]
        if not pos:
            pos = [sku_pos[int(row.sku_id)]]
        labels[i, pos] = 1
        n_labels[i] = len(pos)

    domain = np.where(df["split"].to_numpy() == "train2019", 0, 1).astype(np.int8)
    C.log(f"ecom-di: domains studio={int((domain==0).sum())} "
          f"checkout={int((domain==1).sum())}; labels/item mean "
          f"studio={n_labels[domain==0].mean():.2f} "
          f"checkout={n_labels[domain==1].mean():.2f}")

    rng = random.Random(args.seed)
    train, query, database = [], [], []
    for d in (0, 1):
        idx = [i for i in range(len(df)) if domain[i] == d]
        rng.shuffle(idx)
        n_d = len(idx)
        frac = n_d / len(df)
        n_tr = int(round(args.n_train * frac))
        n_q = int(round(args.n_query * frac))
        train += idx[:n_tr]
        query += idx[n_tr:n_tr + n_q]
        database += idx[n_tr + n_q:]
    train, query, database = sorted(train), sorted(query), sorted(database)

    di_tasks = [[i for i in train if domain[i] == 0]]
    checkout_tr = [i for i in train if domain[i] == 1]
    rng.shuffle(checkout_tr)
    k = max(1, args.n_tasks - 1)
    base, extra = divmod(len(checkout_tr), k)
    start = 0
    for j in range(k):
        size = base + (1 if j < extra else 0)
        if size:
            di_tasks.append(sorted(checkout_tr[start:start + size]))
        start += size

    out = BENCH / "ecom_di"
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "labels.npy", labels)
    with (out / "texts.jsonl").open("w", encoding="utf-8") as fh:
        for i, row in enumerate(df.itertuples(index=False)):
            fh.write(json.dumps({
                "index": i, "text": row.cn_name, "cn_name": row.cn_name,
                "caption_clean": row.caption_clean, "title_seller": row.title_seller,
                "image": row.image, "domain": int(domain[i]),
            }, ensure_ascii=False) + "\n")

    (out / "split.json").write_text(json.dumps({
        "name": "ECom-Stream-CN (domain-incremental)",
        "protocol": (f"task0 = studio (train2019); tasks 1..{len(di_tasks)-1} = "
                     f"checkout chunks; eval per seen domain"),
        "train": train, "query": query, "database": database,
        "domains": {"studio": 0, "checkout": 1},
        "domain": domain.tolist(),
        "di_tasks": di_tasks,
        "sku_ids": sku_ids, "n_classes": n_cls,
        "text_field": "cn_name",
        "seed": args.seed,
    }, ensure_ascii=False), encoding="utf-8")

    C.log(f"ecom-di: train={len(train)} query={len(query)} database={len(database)} "
          f"| di_tasks={[len(t) for t in di_tasks]} -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
