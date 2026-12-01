"""S2 - query-text noise robustness on ECom-Stream-CN.

Real e-commerce queries are free text, not the exact product name stored in the
catalogue. This script corrupts the *query-side* cn_name and measures T->I
mAP@all of the frozen Chinese-CLIP encoder against the clean gallery images, so
the curve isolates how much of the retrieval signal the authentic name carries
and how gracefully it degrades.

Variants: clean, brand drop (first 2 chars), half, short (first 3 chars),
30% character dropout, character shuffle, and a class-agnostic placeholder.

Usage: python code/30_query_noise.py
"""
from __future__ import annotations

import json
from importlib import import_module

import numpy as np

import common as C

BENCH = C.PROCESSED / "bench" / "ecom"


def l2(x: np.ndarray) -> np.ndarray:
    return x / np.linalg.norm(x, axis=1, keepdims=True).clip(min=1e-8)


def map_cosine(Q, QL, D, DL) -> float:
    """mAP@all with cosine ranking (Q, D L2-normalised)."""
    aps = []
    for s in range(0, len(Q), 128):
        e = min(s + 128, len(Q))
        sim = Q[s:e] @ D.T
        order = np.argsort(-sim, axis=1, kind="stable")
        rel = (QL[s:e] @ DL.T) > 0
        for i in range(len(order)):
            r = rel[i][order[i]]
            R = r.sum()
            if R == 0:
                continue
            c = np.cumsum(r)
            aps.append(float((c / np.arange(1, len(r) + 1) * r).sum() / R))
    return float(np.mean(aps))


def corrupt(s: str, mode: str, rng) -> str:
    s = s or ""
    if mode == "clean":
        return s
    if mode == "brand_drop":
        return s[2:] or s
    if mode == "half":
        return s[: max(1, len(s) // 2)]
    if mode == "short":
        return s[:3]
    if mode == "drop30":
        keep = [ch for ch in s if rng.random() > 0.3]
        return "".join(keep) or s[:1]
    if mode == "shuffle":
        ch = list(s)
        rng.shuffle(ch)
        return "".join(ch)
    if mode == "generic":
        return "商品"
    raise ValueError(mode)


def main() -> int:
    C.set_utf8_stdout()
    ec = import_module("11_extract_ecom_features")
    sh = import_module("07_static_hash")

    vi, _vt, labels, split = sh.load_bench("ecom", "chineseclip", "cn_name")
    q = np.array(split["query"], dtype=np.int64)
    db = np.array(split["database"], dtype=np.int64)

    texts = [None] * len(vi)
    with open(BENCH / "texts.jsonl", encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            texts[int(r["index"])] = r["cn_name"]
    missing = sum(1 for t in texts if t is None)
    C.log(f"ecom texts: {len(texts)} rows, {missing} missing; "
          f"{len(q)} query / {len(db)} gallery")

    model, tokenizer, _ip, device = ec.load_encoder()
    D = l2(np.asarray(vi[db], dtype=np.float32))
    DL = labels[db]

    rows = []
    for mode in ["clean", "brand_drop", "half", "short", "drop30",
                 "shuffle", "generic"]:
        rng = np.random.default_rng(0)
        qt = [corrupt(texts[i], mode, rng) for i in q]
        feat = np.asarray(ec.embed_texts(model, tokenizer, device, qt, 512),
                          dtype=np.float32)
        Q = l2(feat)
        m = map_cosine(Q, labels[q], D, DL)
        rows.append((mode, round(m, 4)))
        C.log(f"  {mode:11s} T->I mAP@all = {m:.4f}")

    out = C.LOGS / "query_noise.jsonl"
    with out.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({"dataset": "ecom", "encoder": "chineseclip",
                             "metric": "T->I mAP@all (cosine)",
                             "results": dict(rows)}) + "\n")
    C.log(f"appended to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
