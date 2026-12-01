"""Build an item index for RPC (Retail Product Checkout) with Chinese metadata.

RPC ships COCO-style annotations plus a `__raw_Chinese_name_df` table that carries,
for each of the 200 product categories, an authentic Chinese product name
(e.g. "上好佳荷兰豆55g"), a Chinese category label (e.g. "膨化食品") and a barcode.
That gives us a *real* Chinese text modality instead of relying purely on a VLM.

Layout after extraction:
    data/raw/RPC/retail/
        train2019/   53,739 single-product studio shots (1 product per image)
        val2019/      6,000 checkout scenes        (many products per image)
        test2019/    24,000 checkout scenes        (many products per image)
        instances_{train,val,test}2019.json

Checkout scenes hold several products; we keep the largest-bbox product as the
image's primary label, which is the standard reduction when a single label is needed.

Split roles in our streaming design:
    train2019 -> clean single-product domain      (stream A)
    test/val  -> cluttered checkout domain        (stream B, natural domain shift)
"""
from __future__ import annotations

import json
from functools import lru_cache
from typing import Iterator

import common as C

RPC_DIR = C.RAW / "RPC" / "retail"
SPLITS = ("train2019", "val2019", "test2019")


def _load(split: str) -> dict:
    path = RPC_DIR / f"instances_{split}.json"
    if not path.exists():
        raise FileNotFoundError(f"missing annotation file: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def chinese_table() -> dict[int, dict]:
    """category_id -> {sku_name, cn_name, cn_category, barcode, sku_class}."""
    data = _load("train2019")
    out: dict[int, dict] = {}
    for row in data.get("__raw_Chinese_name_df") or []:
        cid = int(row.get("category_id"))
        out[cid] = {
            "sku_name": row.get("sku_name"),
            "cn_name": (row.get("name") or "").strip(),
            "cn_category": (row.get("clas") or "").strip(),
            "barcode": row.get("code"),
            "sku_class": row.get("sku_class"),
        }
    for c in data.get("categories", []):
        cid = int(c["id"])
        out.setdefault(cid, {})
        out[cid].setdefault("sku_name", c.get("name"))
        out[cid]["supercategory"] = c.get("supercategory")
    return out


def primary_category(anns: list[dict]) -> tuple[int, float]:
    """Largest-area annotation as the image's main product; area as a quality signal."""
    best = max(anns, key=lambda a: float(a.get("area") or 0.0))
    return int(best["category_id"]), float(best.get("area") or 0.0)


def iter_items(splits: tuple[str, ...] = SPLITS) -> Iterator[dict]:
    table = chinese_table()
    for split in splits:
        data = _load(split)
        by_image: dict[int, list[dict]] = {}
        for a in data.get("annotations", []):
            by_image.setdefault(int(a["image_id"]), []).append(a)

        for im in data.get("images", []):
            image_id = int(im["id"])
            anns = by_image.get(image_id)
            if not anns:
                continue
            cid, area = primary_category(anns)
            meta = table.get(cid, {})
            rel = (RPC_DIR / split / im["file_name"]).relative_to(C.ROOT).as_posix()
            yield {
                "item_id": C.stable_id("RPC", split, im["file_name"]),
                "source": "RPC",
                "split": split,
                "image": rel,
                "image_id": image_id,
                "sku_id": cid,
                "supercategory": meta.get("supercategory", ""),
                "sku_name": meta.get("sku_name", ""),
                "cn_name": meta.get("cn_name", ""),
                "cn_category": meta.get("cn_category", ""),
                "barcode": meta.get("barcode"),
                "width": im.get("width"),
                "height": im.get("height"),
                "level": im.get("level", ""),
                "n_products": len(anns),
                "ann_area": round(area, 1),
            }


def summary() -> dict:
    from collections import Counter

    items = list(iter_items())
    by_split = Counter(i["split"] for i in items)
    by_super = Counter(i["supercategory"] for i in items)
    skus = {i["sku_id"] for i in items}
    named = sum(1 for i in items if i.get("cn_name"))
    return {
        "n_items": len(items),
        "by_split": dict(by_split),
        "n_supercategories": len(by_super),
        "n_skus": len(skus),
        "with_chinese_name": named,
        "top_supercategories": by_super.most_common(10),
    }


if __name__ == "__main__":
    C.set_utf8_stdout()
    print(json.dumps(summary(), ensure_ascii=False, indent=2))
    print("\nfirst 5 items:")
    for it in list(iter_items())[:5]:
        print(json.dumps({k: it[k] for k in
                          ("split", "sku_id", "cn_name", "cn_category", "supercategory",
                           "n_products", "image")}, ensure_ascii=False))
