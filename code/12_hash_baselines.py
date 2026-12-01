"""R004/R005 - static hashing baselines on the SAME frozen features.

Why these baselines rather than the DCMH/SSAH official code
-----------------------------------------------------------
DCMH and SSAH train an image CNN end to end and feed the text tower a bag of
words. Reproducing them means MatConvNet/TF1 plus a separate CNN-F checkpoint,
and the result would still not be comparable: our pipeline freezes the teacher
and only trains a light adapter, so DCMH-style numbers belong on the "as
published (different features/protocol)" line of the table, not the main block.

What the paper needs for a fair main block is: *same frozen features, different
hashing algorithms*. That is what this script produces - classical hashing on
exactly the caches used by `07_static_hash.py`.

Implemented (all fit on the `train` split, encoded everywhere):
    random    random Gaussian projection + sign      - no-learning floor
    pca       PCA to K dims + sign                   - unsuperised
    itq       PCA + iterative rotation (Gong & Lazebnik)  - unsupervised SOTA-ish
    cca       cross-modal CCA + sign                 - unsupervised, cross-modal
    ours      the frozen-teacher adapter (read from r010_static.jsonl)

Usage
-----
    python code/12_hash_baselines.py --dataset mir --bits 64
    python code/12_hash_baselines.py --dataset all --bits 64 128
"""
from __future__ import annotations

import argparse
import json
from importlib import import_module

import numpy as np

import common as C

BENCH = C.PROCESSED / "bench"
RESULTS = C.LOGS / "hash_baselines.jsonl"

ENCODERS = {"mir": "clip_vitb16", "coco": "clip_vitb16", "ecom": "chineseclip"}


def load(name: str):
    d = BENCH / name
    enc = ENCODERS[name]
    vi = np.load(d / f"feat_{enc}_image.npy").astype(np.float32)
    tf = "cn_name" if enc == "chineseclip" else None
    tp = d / (f"feat_{enc}_text_{tf}.npy" if tf else f"feat_{enc}_text.npy")
    vt = np.load(tp).astype(np.float32)
    labels = np.load(d / "labels.npy")
    split = json.loads((d / "split.json").read_text(encoding="utf-8"))
    return vi, vt, labels, split


def pca_fit(X, K):
    mu = X.mean(axis=0, keepdims=True)
    Xc = X - mu
    # economical SVD on the (n, d) matrix
    U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    return mu, Vt[:K].T


def itq_fit(X, K, iters=50, seed=0):
    mu, W = pca_fit(X, K)
    Xc = X - mu
    R = np.eye(K, dtype=np.float32)
    B = np.sign(Xc @ W @ R)
    B[B == 0] = 1.0
    for _ in range(iters):
        U, S, Vt = np.linalg.svd(B.T @ (Xc @ W))
        R = (U @ Vt).astype(np.float32)
        B = np.sign(Xc @ W @ R)
        B[B == 0] = 1.0
    return mu, W, R


def cca_fit(X, Y, K, reg=1e-3):
    n = X.shape[0]
    mx, my = X.mean(0, keepdims=True), Y.mean(0, keepdims=True)
    Xc, Yc = X - mx, Y - my
    Cxx = Xc.T @ Xc / n + reg * np.eye(X.shape[1])
    Cyy = Yc.T @ Yc / n + reg * np.eye(Y.shape[1])
    ex, Ex = np.linalg.eigh(Cxx)
    ex = np.clip(ex, 1e-8, None)
    Wx = (Ex / np.sqrt(ex)) @ Ex.T
    ey, Ey = np.linalg.eigh(Cyy)
    ey = np.clip(ey, 1e-8, None)
    Wy = (Ey / np.sqrt(ey)) @ Ey.T
    T = Wx @ (Xc.T @ Yc / n) @ Wy
    U, S, Vt = np.linalg.svd(T, full_matrices=False)
    return mx, my, (Wx @ U[:, :K]), (Wy @ Vt[:K].T)


def binarise(Z):
    """{0,1} uint8 codes.

    NOTE: do not use np.sign(...).astype(uint8) here - numpy casts -1 to 255,
    and the metric treats any value > 0 as +1, so every code would collapse to
    all-ones (which silently returned the dataset's relevance ratio).
    """
    return (Z > 0).astype(np.uint8)


def evaluate(name, tag, hi, ht, labels, split, bits):
    m = import_module("05_metrics")
    q = np.array(split["query"]); db = np.array(split["database"])
    row = {"dataset": name, "method": tag, "bits": bits}
    row["I2T"] = round(m.map_at_all(hi[q], labels[q], ht[db], labels[db])["map"], 4)
    row["T2I"] = round(m.map_at_all(ht[q], labels[q], hi[db], labels[db])["map"], 4)
    row["mean"] = round((row["I2T"] + row["T2I"]) / 2, 4)
    C.log(f"  {name:5s} {tag:10s} {bits:4d}bit  I2T={row['I2T']:.4f}  "
          f"T2I={row['T2I']:.4f}  mean={row['mean']:.4f}")
    return row


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["mir", "coco", "ecom", "all"], default="all")
    ap.add_argument("--bits", type=int, nargs="+", default=[64, 128])
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    C.set_utf8_stdout()

    rng = np.random.default_rng(args.seed)
    rows = []
    for name in (["mir", "coco", "ecom"] if args.dataset == "all" else [args.dataset]):
        vi, vt, labels, split = load(name)
        tr = np.array(split["train"])
        Xtr, Ytr = vi[tr], vt[tr]
        for K in args.bits:
            # no-learning floor: random projection
            Gi = rng.normal(size=(vi.shape[1], K)).astype(np.float32) / np.sqrt(vi.shape[1])
            Gt = rng.normal(size=(vt.shape[1], K)).astype(np.float32) / np.sqrt(vt.shape[1])
            rows.append(evaluate(name, "random", binarise(vi @ Gi), binarise(vt @ Gt),
                                 labels, split, K))

            # PCA + sign (fit on train, applied to all)
            mu_i, W_i = pca_fit(Xtr, K)
            mu_t, W_t = pca_fit(Ytr, K)
            rows.append(evaluate(name, "pca", binarise((vi - mu_i) @ W_i),
                                 binarise((vt - mu_t) @ W_t), labels, split, K))

            # ITQ
            mu_i, W_i, R_i = itq_fit(Xtr, K)
            mu_t, W_t, R_t = itq_fit(Ytr, K)
            rows.append(evaluate(name, "itq", binarise((vi - mu_i) @ W_i @ R_i),
                                 binarise((vt - mu_t) @ W_t @ R_t), labels, split, K))

            # cross-modal CCA + sign
            mx, my, Ax, Ay = cca_fit(Xtr, Ytr, K)
            rows.append(evaluate(name, "cca", binarise((vi - mx) @ Ax),
                                 binarise((vt - my) @ Ay), labels, split, K))

    with RESULTS.open("a", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    C.log(f"appended {len(rows)} rows to {RESULTS}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
