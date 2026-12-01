"""Diagnostic - the frozen-CLIP retrieval ceiling, before any hashing.

Answers one question that decides how to read R010: when you take the CLIP
features as-is and rank by cosine similarity (no hashing, no training), what
mAP@all do you already get?

    * If the ceiling is ~0.60 on MIRFLICKR-25K, then R010's 0.605 is essentially
      lossless quantisation and the limit is CLIP's image-tag alignment, not the
      hash adapter - MIR text is a handful of Flickr tags (mean 8.9, often 1-2),
      which carries little visual signal.
    * If the ceiling is ~0.80, the hash adapter is badly under-trained and R010
      must be fixed before drawing any conclusion.

Also reports the label-only ceiling: mAP when ranking by ground-truth label
overlap is not available, so this stays a diagnostic, not a target.

Usage
-----
    python code/08_clip_zeroshot.py --dataset mir
    python code/08_clip_zeroshot.py --dataset coco --batch 128
"""
from __future__ import annotations

import argparse
import json
from importlib import import_module

import numpy as np

import common as C

BENCH = C.PROCESSED / "bench"
RESULTS = C.LOGS / "clip_zeroshot.json"


def map_at_continous(qfeat, qlab, dfeat, dlab, batch=256, k=None) -> dict:
    metrics = import_module("05_metrics")

    qn = qfeat / np.linalg.norm(qfeat, axis=1, keepdims=True).clip(1e-8)
    dn = dfeat / np.linalg.norm(dfeat, axis=1, keepdims=True).clip(1e-8)
    ql = qlab > 0
    dl = dlab > 0
    aps = np.empty(qn.shape[0], dtype=np.float64)
    for s in range(0, qn.shape[0], batch):
        e = min(s + batch, qn.shape[0])
        sim = qn[s:e] @ dn.T                       # (b, n_db) cosine
        dist = -sim                                # ascending distance == descending sim
        for i in range(e - s):
            order = np.argsort(dist[i], kind="stable")
            aps[s + i] = metrics.average_precision(order, (ql[s + i] @ dl.T) > 0, k)
    valid = ~np.isnan(aps)
    return {"map": float(aps[valid].mean()) if valid.any() else float("nan"),
            "ap": aps, "n_valid": int(valid.sum())}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["mir", "coco", "all"], default="mir")
    ap.add_argument("--batch", type=int, default=256)
    args = ap.parse_args()
    C.set_utf8_stdout()

    rows = []
    for name in (["mir", "coco"] if args.dataset == "all" else [args.dataset]):
        d = BENCH / name
        vi = np.load(d / "feat_clip_vitb16_image.npy").astype(np.float32)
        vt = np.load(d / "feat_clip_vitb16_text.npy").astype(np.float32)
        labels = np.load(d / "labels.npy")
        split = json.loads((d / "split.json").read_text(encoding="utf-8"))
        q = np.array(split["query"], dtype=np.int64)
        db = np.array(split["database"], dtype=np.int64)

        # a fully-zero image cache means the extraction silently failed
        zero_frac = float((np.abs(vi).sum(axis=1) == 0).mean())
        if zero_frac > 0:
            C.log(f"WARNING {name}: {zero_frac:.1%} of image features are all-zero")

        row = {"dataset": name, "n_query": len(q), "n_db": len(db),
               "zero_image_feats": round(zero_frac, 4)}
        for direction, qf, df in (("I2T", vi, vt), ("T2I", vt, vi)):
            r = map_at_continous(qf[q], labels[q], df[db], labels[db], args.batch)
            row[direction] = round(r["map"], 4)
        row["mean"] = round((row["I2T"] + row["T2I"]) / 2, 4)
        C.log(f"{name}: CLIP zero-shot mAP@all  I2T={row['I2T']}  T2I={row['T2I']}  "
              f"mean={row['mean']}")
        rows.append(row)

    RESULTS.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    C.log(f"wrote {RESULTS}")
    for r in rows:
        print(json.dumps(r, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
