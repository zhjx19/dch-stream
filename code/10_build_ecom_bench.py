"""R001 - build the ECom-Stream-CN retrieval split for static evaluation.

Why this split
--------------
RPC's three splits have different structure:
    train2019  14,799 items sampled here  -> 1 product per image (studio shot)
    test/val    4,599 items sampled here  -> ~11.7 products per image (checkout)

A checkout image therefore has *several* correct SKUs, but `items.parquet` stores
only the largest-bbox product. Scoring it as single-label would understate recall
and make the numbers incomparable.

So the static benchmark is built from `train2019` only: single-product images,
one clean SKU label each, 200 classes. That matches the MIR/COCO protocol
(random query/gallery split of the same population) and keeps ECOM as the
"real Chinese product text" testbed. The cross-domain checkout setting is a
separate experiment (R014, the DI protocol) and needs multi-label reconstruction
from `instances_test2019.json`.

Text: `cn_name` (the authentic Chinese product name from RPC) is the primary
modality - it is short, brand-bearing and identical across domains for the same
SKU, which is exactly where a Chinese VLM should shine. The VLM `caption_clean`
and seller-style `title_seller` are kept alongside for the text-granularity
ablation (the plan's three-level design).

Usage
-----
    python code/10_build_ecom_bench.py --n-query-per-sku 15 --n-train 10000
"""
from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict

import numpy as np
import pandas as pd

import common as C

BENCH = C.PROCESSED / "bench"
ITEMS = C.PROCESSED / "items.parquet"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-query-per-sku", type=int, default=15)
    ap.add_argument("--n-train", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--text-field", default="cn_name",
                    choices=["cn_name", "caption_clean", "title_seller"])
    args = ap.parse_args()
    C.set_utf8_stdout()

    df = pd.read_parquet(ITEMS)
    df = df[df["split"] == "train2019"].reset_index(drop=True)
    C.log(f"ecom: using train2019 only -> {len(df)} single-product images")

    # classes = the 200 SKUs, ordered by id so the layout is reproducible
    sku_ids = sorted(df["sku_id"].unique().tolist())
    sku_pos = {s: i for i, s in enumerate(sku_ids)}
    C.log(f"ecom: {len(sku_ids)} classes")

    labels = np.zeros((len(df), len(sku_ids)), dtype=np.uint8)
    labels[np.arange(len(df)), df["sku_id"].map(sku_pos).to_numpy()] = 1

    # RPC's 200 SKUs sit in 17 supercategories. Same-supercategory products look
    # much more alike than random SKUs, so the hierarchy is a usable soft
    # similarity that eases the code-orthogonality pressure of a 200-class
    # single-label problem (see PIPELINE_RUNBOOK 9.7).
    sup_of_sku = dict(zip(df["sku_id"].tolist(), df["supercategory"].tolist()))
    sup_list = [sup_of_sku[s] for s in sku_ids]
    sup_uniq = sorted({s for s in sup_list if s})
    sup_pos = {s: i + 1 for i, s in enumerate(sup_uniq)}          # 0 = unknown
    sku_super = np.array([sup_pos.get(s, 0) for s in sup_list], dtype=np.int16)

    rng = random.Random(args.seed)
    by_sku: dict[int, list[int]] = defaultdict(list)
    for i, s in enumerate(df["sku_id"].tolist()):
        by_sku[s].append(i)

    query: list[int] = []
    rest: list[int] = []
    for s in sku_ids:
        idx = by_sku[s][:]
        rng.shuffle(idx)
        k = min(args.n_query_per_sku, max(1, len(idx) // 3))
        query.extend(idx[:k])
        rest.extend(idx[k:])
    query = sorted(query)
    gallery_all = sorted(rest)
    train = sorted(rng.sample(gallery_all, min(args.n_train, len(gallery_all))))

    images = df["image"].tolist()
    texts = df[args.text_field].tolist()
    caps = df["caption_clean"].tolist()
    titles = df["title_seller"].tolist()
    cn = df["cn_name"].tolist()

    out = BENCH / "ecom"
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "labels.npy", labels)
    np.save(out / "sku_supercategory.npy", sku_super)
    with (out / "texts.jsonl").open("w", encoding="utf-8") as fh:
        for i in range(len(df)):
            fh.write(json.dumps({"index": i, "text": texts[i], "cn_name": cn[i],
                                 "caption_clean": caps[i], "title_seller": titles[i],
                                 "image": images[i]}, ensure_ascii=False) + "\n")

    (out / "split.json").write_text(json.dumps({
        "query": query, "database": gallery_all, "train": train,
        "images": images,
        "sku_ids": sku_ids,
        "supercategories": sup_uniq,
        "n_classes": len(sku_ids),
        "text_field": args.text_field,
        "name": "ECom-Stream-CN (train2019 studio subset)",
        "protocol": (f"single-product studio images; per-SKU {args.n_query_per_sku} query, "
                     f"rest gallery, {len(train)} train subset of gallery"),
        "seed": args.seed,
    }, ensure_ascii=False), encoding="utf-8")

    C.log(f"ecom: query={len(query)} database={len(gallery_all)} train={len(train)} "
          f"-> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
