"""M3b - random-tie re-scoring of the class-incremental protocol.

`20_tie_robustness.py` measures tie sensitivity over the *full* query/gallery
split. This script re-scores the **CI protocol** itself (per-task class-restricted
I2T/T2I average, the number in `tab:ci`) using the exact codes exported by
`13_continual.py --export-codes`, under J random tie permutations.

Usage: python code/31_tie_ci.py --pattern "ecom_k10_seed*.npz" --n-tasks 20 --jitter 10
"""
from __future__ import annotations

import argparse
import glob
import json
from importlib import import_module

import numpy as np

import common as C

CODES = C.PROCESSED / "tie_codes"


def hamming(q: np.ndarray, d: np.ndarray) -> np.ndarray:
    k = q.shape[1]
    return (k - q.astype(np.int32) @ d.astype(np.int32).T) // 2


def aps(order: np.ndarray, rel: np.ndarray) -> np.ndarray:
    """AP per query (order: ascending distance; rel: (n_q, n_d) bool)."""
    relo = np.take_along_axis(rel, order, axis=1).astype(np.float64)
    r = relo.sum(1)
    c = np.cumsum(relo, axis=1)
    ranks = np.arange(1, relo.shape[1] + 1, dtype=np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        ap = (c / ranks * relo).sum(1) / r
    return ap, r


def main() -> int:
    ap_ = argparse.ArgumentParser()
    ap_.add_argument("--pattern", default="ecom_k10_seed*.npz")
    ap_.add_argument("--dataset", default="ecom")
    ap_.add_argument("--n-tasks", type=int, default=20)
    ap_.add_argument("--jitter", type=int, default=10)
    args = ap_.parse_args()
    C.set_utf8_stdout()

    cont = import_module("13_continual")
    rows = []
    for path in sorted(glob.glob(str(CODES / args.pattern))):
        z = np.load(path)
        hv, ht, labels = z["hv"].astype(np.int8), z["ht"].astype(np.int8), z["labels"]
        q, db = np.array(z["q"]), np.array(z["db"])
        primary = labels.argmax(1)
        seed = int(path.split("seed")[-1].split(".")[0])
        tasks = cont.build_ci_classes(labels, args.n_tasks, seed)
        rng = np.random.default_rng(1000 + seed)

        dist = {"I2T": hamming(hv[q], ht[db]), "T2I": hamming(ht[q], hv[db])}
        fixed_t, rand_t = [], []
        for classes in tasks:
            s = set(classes)
            qi = np.array([i for i, p in enumerate(q) if primary[p] in s])
            di = np.array([i for i, p in enumerate(db) if primary[p] in s])
            if len(qi) == 0 or len(di) == 0:
                continue
            per_dir_f, per_dir_r = [], []
            for direction in ("I2T", "T2I"):
                d = dist[direction][np.ix_(qi, di)]
                rel = (labels[q[qi]] @ labels[db[di]].T) > 0
                # fixed tie order
                ap_f, r = aps(np.argsort(d, axis=1, kind="stable"), rel)
                per_dir_f.append(float(ap_f[r > 0].mean()))
                # random tie permutations
                perms = []
                for _ in range(args.jitter):
                    o = np.argsort(d + rng.random(d.shape), axis=1)
                    ap_r, _ = aps(o, rel)
                    perms.append(float(ap_r[r > 0].mean()))
                per_dir_r.append(float(np.mean(perms)))
            fixed_t.append(float(np.mean(per_dir_f)))
            rand_t.append(float(np.mean(per_dir_r)))
        rec = {"file": path.split("\\")[-1], "seed": seed,
               "ci_map_fixed_ties": round(float(np.mean(fixed_t)), 4),
               "ci_map_random_ties": round(float(np.mean(rand_t)), 4),
               "delta": round(float(np.mean(rand_t) - np.mean(fixed_t)), 4),
               "n_permutations": args.jitter}
        C.log(json.dumps(rec, ensure_ascii=False))
        rows.append(rec)

    if rows:
        fm = float(np.mean([r["ci_map_fixed_ties"] for r in rows]))
        rm = float(np.mean([r["ci_map_random_ties"] for r in rows]))
        C.log(f"overall: fixed {fm:.4f} -> random {rm:.4f} (delta {rm-fm:+.4f})")
        with (C.LOGS / "tie_ci.jsonl").open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({"pattern": args.pattern, "rows": rows,
                                 "mean_fixed": round(fm, 4),
                                 "mean_random": round(rm, 4)}) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
