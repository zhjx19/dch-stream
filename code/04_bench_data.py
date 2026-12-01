"""R001 - build the external benchmark retrieval splits and their text modality.

Two benchmarks, one uniform protocol (the DCMH / cross-modal-hashing convention):

    query  : a fixed number of held-out points, the retrieval queries
    database: everything else, ranked by Hamming distance
    train  : a random subset of the database, the only points used for training

    dataset           total    query    database    train
    MIRFLICKR-25K     20,015   2,000    18,015      10,000
    MS-COCO 2014      122,218  5,000    117,218     10,000

Two positives share >=1 label (multi-label). This mirrors Jiang & Li, "Deep
Cross-Modal Hashing", CVPR 2017, Sec. 4.2, and the numbers reported in the
MMACH/WSDHQ tables, so gate G1 (reproduce published mAP@all within +-1) has a
well-defined target.

MIRFLICKR-25K text
------------------
`FLICKR-25K_DCMH.mat` stores a 1386-d bag-of-words `YAll`, not strings, but
`common_tags.txt` supplies the matching vocabulary. Column order was verified
against the published tag frequencies (Spearman 0.9977). Text for item i is the
space-joined list of tags whose BoW entry is non-zero.

COCO 2014 text
--------------
Real captions (5 per image); the first caption by ascending caption id is used
as the primary text, all five are kept for later caption-ensembling ablations.

Usage
-----
    python code/04_bench_data.py --dataset mir
    python code/04_bench_data.py --dataset coco
    python code/04_bench_data.py --dataset all
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np

import common as C

BENCH = C.PROCESSED / "bench"
MIR_DIR = C.RAW / "MIR-FLICKR25K"
COCO_DIR = C.RAW / "COCO_2014" / "raw"


def _split(n: int, n_query: int, n_train: int, seed: int) -> dict:
    """query / database / train indices; train is a subset of database."""
    rng = random.Random(seed)
    idx = list(range(n))
    rng.shuffle(idx)
    query = sorted(idx[:n_query])
    database = sorted(idx[n_query:])
    train = sorted(rng.sample(database, n_train))
    return {"query": query, "database": database, "train": train}


def _save(dataset: str, labels: np.ndarray, texts: list[str],
          split: dict, extra: dict) -> Path:
    out = BENCH / dataset
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "labels.npy", labels.astype(np.uint8))
    with (out / "texts.jsonl").open("w", encoding="utf-8") as fh:
        for i, t in enumerate(texts):
            fh.write(json.dumps({"index": i, "text": t}, ensure_ascii=False) + "\n")
    (out / "split.json").write_text(
        json.dumps({**split, **extra}, ensure_ascii=False), encoding="utf-8")
    return out


def build_mir(seed: int) -> Path:
    import h5py

    mat = MIR_DIR / "FLICKR-25K_DCMH.mat"
    vocab_path = MIR_DIR / "common_tags.txt"
    if not mat.exists() or not vocab_path.exists():
        raise SystemExit(f"missing {mat} or {vocab_path}")

    vocab = [ln.rsplit(" ", 1)[0] for ln in
             vocab_path.read_text(encoding="utf-8").splitlines() if ln.strip()]

    with h5py.File(mat, "r") as f:
        y = f["YAll"][:]           # (1386, 20015)
        l = f["LAll"][:]           # (24, 20015)

    n = y.shape[1]
    if len(vocab) != y.shape[0]:
        raise SystemExit(f"vocab {len(vocab)} != BoW dim {y.shape[0]}")

    labels = l.T.astype(np.uint8)                       # (n, 24)
    texts = []
    for i in range(n):
        cols = np.nonzero(y[:, i])[0]
        texts.append(" ".join(vocab[c] for c in cols))
    n_empty = sum(1 for t in texts if not t)
    n_unlabelled = int((labels.sum(axis=1) == 0).sum())
    C.log(f"mir: n={n} vocab={len(vocab)} empty_text={n_empty} unlabelled={n_unlabelled}")

    split = _split(n, n_query=2000, n_train=10000, seed=seed)
    out = _save("mir", labels, texts, split, extra={
        "name": "MIRFLICKR-25K",
        "n_classes": int(labels.shape[1]),
        "text_field": "tags from YAll decoded via common_tags.txt",
        "protocol": "DCMH CVPR2017: 2000 query / 18015 database / 10000 train",
        "seed": seed,
    })
    return out


def build_coco(seed: int) -> Path:
    ann = COCO_DIR / "annotations"
    need = [ann / "instances_train2014.json", ann / "instances_val2014.json",
            ann / "captions_train2014.json", ann / "captions_val2014.json"]
    for p in need:
        if not p.exists():
            raise SystemExit(f"missing {p}; run code/03b_extract_coco.py first")

    cat_ids, img_caps, img_lab = None, {}, {}
    for split in ("train2014", "val2014"):
        inst = json.loads((ann / f"instances_{split}.json").read_text(encoding="utf-8"))
        if cat_ids is None:
            cat_ids = sorted(c["id"] for c in inst["categories"])
        cat_pos = {c: i for i, c in enumerate(cat_ids)}
        for a in inst["annotations"]:
            key = (split, a["image_id"])
            img_lab.setdefault(key, []).append(cat_pos[a["category_id"]])
        caps = json.loads((ann / f"captions_{split}.json").read_text(encoding="utf-8"))
        for c in caps["annotations"]:
            key = (split, c["image_id"])
            img_caps.setdefault(key, []).append((c["id"], c["caption"]))

    keys = sorted(k for k in img_caps if k in img_lab)
    n = len(keys)
    labels = np.zeros((n, len(cat_ids)), dtype=np.uint8)
    texts = []
    all_caps = []
    for i, k in enumerate(keys):
        for p in set(img_lab[k]):
            labels[i, p] = 1
        caps = sorted(img_caps[k])                 # by caption id -> deterministic
        texts.append(caps[0][1])
        all_caps.append([c for _, c in caps])
    C.log(f"coco: n={n} classes={len(cat_ids)}")

    split = _split(n, n_query=5000, n_train=10000, seed=seed)
    out = _save("coco", labels, texts, split, extra={
        "name": "MS-COCO 2014",
        "n_classes": len(cat_ids),
        "keys": [f"{s}/{i}" for s, i in keys],
        "captions": all_caps,
        "text_field": "first caption by ascending caption id",
        "protocol": "DCMH-style: 5000 query / 117218 database / 10000 train",
        "seed": seed,
    })
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["mir", "coco", "all"], default="all")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    C.set_utf8_stdout()
    todo = ["mir", "coco"] if args.dataset == "all" else [args.dataset]
    for name in todo:
        out = build_mir(args.seed) if name == "mir" else build_coco(args.seed)
        sp = json.loads((out / "split.json").read_text(encoding="utf-8"))
        C.log(f"{name}: query={len(sp['query'])} database={len(sp['database'])} "
              f"train={len(sp['train'])} -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
