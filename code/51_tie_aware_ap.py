"""R4 / review-v4 Phase C - tie-aware (expected) AP for ECOM class-code comparisons.

The reviewer (M6) asks all ECOM comparisons to use a tie-aware AP (expected AP
under random tie order; He et al., "Hashing as Tie-Aware Learning to Rank", CVPR
2018) instead of the fixed ascending-index rule, and to report paired method
differences. `31_tie_ci.py` already reports a 10-permutation Monte-Carlo mean;
this script adds the *analytic* expected AP and validates it against a
large-permutation Monte Carlo.

Definitions
-----------
For one query, items are ranked by Hamming distance; equal-distance items are in
random order. With tiers g = (m_g items, r_g relevant, P_before, R_before),
AP = (1/R) * sum_g sum_{k=1..r_g} (R_before + k) * E[1/(P_before + J_{g,k})],
where J_{g,k} is the position within tier g of its k-th relevant item, with
P(J_{g,k}=j) = C(j-1,k-1) C(m-j, r-k) / C(m, r).

Usage: python code/51_tie_aware_ap.py             # ECOM CI, exported code sets
       python code/51_tie_aware_ap.py --validate  # + brute-force MC check
"""
from __future__ import annotations

import argparse
import glob
import json
from collections import defaultdict
from importlib import import_module

import numpy as np
from scipy.special import gammaln

import common as C

CODES = C.PROCESSED / "tie_codes"
RESULTS = C.LOGS / "tie_aware_ap.jsonl"


def hamming(q: np.ndarray, d: np.ndarray) -> np.ndarray:
    return (q.shape[1] - q.astype(np.int32) @ d.astype(np.int32).T) // 2


def expected_ap(dist: np.ndarray, rel: np.ndarray) -> float:
    """Analytic expected AP under uniformly random tie-breaking (one query)."""
    R = int(rel.sum())
    if R == 0:
        return float("nan")
    order = np.argsort(dist, kind="stable")
    d = dist[order]
    r = rel[order].astype(np.int64)
    n = len(d)
    total = 0.0
    P = 0
    Rbefore = 0
    i = 0
    while i < n:
        j = i
        while j < n and d[j] == d[i]:
            j += 1
        m = j - i
        rr = int(r[i:j].sum())
        if rr > 0:
            kk = np.arange(1, rr + 1, dtype=np.float64)[:, None]      # (rr, 1)
            pos = np.arange(1, m + 1, dtype=np.float64)[None, :]      # (1, m)
            logC = gammaln(m + 1) - gammaln(rr + 1) - gammaln(m - rr + 1)
            lp = (gammaln(pos) - gammaln(kk) - gammaln(pos - kk + 1)
                  + gammaln(m - pos + 1) - gammaln(rr - kk + 1)
                  - gammaln(m - pos - (rr - kk) + 1) - logC)
            valid = (pos >= kk) & (pos <= m - (rr - kk))
            w = np.where(valid, (Rbefore + kk) * np.exp(lp) / (P + pos), 0.0)
            total += float(w.sum())
        P += m
        Rbefore += rr
        i = j
    return total / R


def _aps_fixed(dist: np.ndarray, rel: np.ndarray) -> np.ndarray:
    order = np.argsort(dist, axis=1, kind="stable")          # ascending index within ties
    relo = np.take_along_axis(rel, order, axis=1).astype(np.float64)
    c = np.cumsum(relo, axis=1)
    ranks = np.arange(1, dist.shape[1] + 1, dtype=np.float64)
    R = relo.sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (c / ranks * relo).sum(1) / R


def query_map(qc, ql, dc, dl, mode, rng=None, n_perm=50) -> float:
    dist = hamming(qc, dc)
    rel = (ql @ dl.T) > 0
    R = rel.sum(1)
    keep = R > 0
    if mode == "fixed":
        return float(_aps_fixed(dist, rel)[keep].mean())
    if mode == "expected":
        aps = np.array([expected_ap(dist[i], rel[i]) for i in range(len(qc))])
        return float(aps[keep & ~np.isnan(aps)].mean())
    # monte-carlo
    ranks = np.arange(1, dist.shape[1] + 1, dtype=np.float64)
    runs = []
    for _ in range(n_perm):
        o = np.argsort(dist + rng.random(dist.shape), axis=1)
        relo = np.take_along_axis(rel, o, axis=1).astype(np.float64)
        c = np.cumsum(relo, axis=1)
        ap = (c / ranks * relo).sum(1) / np.maximum(R, 1)
        runs.append(float(ap[keep].mean()))
    return float(np.mean(runs))


def ci_score(hv, ht, labels, tasks, primary, q, db, mode, rng=None, n_perm=50) -> float:
    """Per-task class-restricted I2T/T2I average, then mean over tasks (tab:ci def)."""
    per = []
    for classes in tasks:
        s = set(classes)
        qi = np.array([i for i, p in enumerate(q) if primary[p] in s])
        di = np.array([i for i, p in enumerate(db) if primary[p] in s])
        if len(qi) == 0 or len(di) == 0:
            continue
        i2t = query_map(hv[q][qi], labels[q][qi], ht[db][di], labels[db][di], mode, rng, n_perm)
        t2i = query_map(ht[q][qi], labels[q][qi], hv[db][di], labels[db][di], mode, rng, n_perm)
        per.append((i2t + t2i) / 2)
    return float(np.mean(per)) if per else float("nan")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-tasks", type=int, default=20)
    ap.add_argument("--n-perm", type=int, default=50)
    ap.add_argument("--validate", action="store_true")
    args = ap.parse_args()
    C.set_utf8_stdout()

    cont = import_module("13_continual")
    patterns = ["ecom_k10_seed*.npz", "ecom_seed*.npz", "ecom_er_seed*.npz"]

    rows = []
    for pat in patterns:
        for path in sorted(glob.glob(str(CODES / pat))):
            z = np.load(path)
            hv, ht, labels, q, db = z["hv"], z["ht"], z["labels"], z["q"], z["db"]
            primary = labels.argmax(1)
            seed = int(path.split("seed")[-1].split(".")[0])
            tasks = cont.build_ci_classes(labels, args.n_tasks, seed)
            rec = {"file": path.split("\\")[-1], "seed": seed,
                   "fixed": round(ci_score(hv, ht, labels, tasks, primary, q, db, "fixed"), 4),
                   "expected": round(ci_score(hv, ht, labels, tasks, primary, q, db, "expected"), 4)}
            if args.validate:
                rng = np.random.default_rng(1000 + seed)
                rec["mc"] = round(ci_score(hv, ht, labels, tasks, primary, q, db,
                                           "mc", rng, args.n_perm), 4)
            C.log(json.dumps(rec, ensure_ascii=False))
            rows.append(rec)

    g = defaultdict(list)
    for r in rows:
        g[r["file"].split("_seed")[0]].append(r)
    summary = {k: {"fixed": round(float(np.mean([x["fixed"] for x in v])), 4),
                   "expected": round(float(np.mean([x["expected"] for x in v])), 4),
                   "delta": round(float(np.mean([x["expected"] - x["fixed"] for x in v])), 4),
                   **({"mc": round(float(np.mean([x["mc"] for x in v])), 4)}
                      if args.validate else {})}
               for k, v in g.items()}
    C.log("SUMMARY " + json.dumps(summary, ensure_ascii=False))
    with RESULTS.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({"rows": rows, "summary": summary}, ensure_ascii=False) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
