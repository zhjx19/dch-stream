"""M3 - tie-breaking robustness of mAP@all for class-code hashing (ECOM).

The 200-bit class code yields at most ~200 distinct code words, so most
query-gallery pairs tie at distance 0 or 2. `05_metrics.map_at` breaks ties by
ascending database index; this script re-evaluates the *same* frozen hash codes
under >=10 random tie permutations to show the reported mAP is not an artefact
of that choice.

Reads codes exported by `13_continual.py --export-codes` (exact final cumulative
codes of the published configuration), then scores: (1) fixed tie order - must
reproduce the paper number; (2) iid random tie permutations x N; (3) tie-depth
profile. Writes refine-logs/tie_robustness.jsonl.

Usage: python code/20_tie_robustness.py --seeds 0 1 2 --jitter 10
"""
from __future__ import annotations

import argparse
import json
from importlib import import_module

import numpy as np

import common as C

CODES = C.PROCESSED / "tie_codes"
RESULTS = C.LOGS / "tie_robustness.jsonl"


def hamming_block(q: np.ndarray, d: np.ndarray) -> np.ndarray:
    """Exact Hamming distances between +/-1 codes (q: n x K, d: m x K)."""
    return (q.shape[1] - q.astype(np.int64) @ d.astype(np.int64).T) // 2


def ap_from(dist: np.ndarray, rel: np.ndarray, noise: np.ndarray) -> float:
    """AP with ties broken by `noise` (iid -> random tie order)."""
    r = float(rel.sum())
    if r == 0:
        return float("nan")
    key = np.lexsort((noise, dist))
    relo = rel[key].astype(np.float64)
    c = np.cumsum(relo)
    return float((c / np.arange(1, len(relo) + 1) * relo).sum() / r)


def map_random_ties(qc, ql, dc, dl, rng, n: int):
    rel_all = (ql @ dl.T) > 0
    dist = hamming_block(qc, dc)
    runs = []
    for _ in range(n):
        noise = rng.random(dist.shape)
        aps = [ap_from(dist[i], rel_all[i], noise[i]) for i in range(len(qc))]
        runs.append(float(np.mean([a for a in aps if not np.isnan(a)])))
    return float(np.mean(runs)), float(np.std(runs))


def tie_profile(qc, dc) -> dict:
    dist = hamming_block(qc, dc)
    same = (dist == dist.min(axis=1, keepdims=True)).sum(axis=1)
    return {"median_ties_at_best_dist": float(np.median(same)),
            "mean_ties_at_best_dist": round(float(same.mean()), 1),
            "max_ties_at_best_dist": int(same.max())}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--jitter", type=int, default=10)
    args = ap.parse_args()
    C.set_utf8_stdout()
    metrics = import_module("05_metrics")
    rng = np.random.default_rng(0)

    for seed in args.seeds:
        z = np.load(CODES / f"ecom_seed{seed}.npz")
        hv, ht, labels, q, db = z["hv"], z["ht"], z["labels"], z["q"], z["db"]
        C.log(f"seed {seed}: codes {hv.shape}, gallery {len(db)}, query {len(q)}")
        for direction, qc, dc in (("I2T", hv[q], ht[db]), ("T2I", ht[q], hv[db])):
            ql, dl = labels[q], labels[db]
            ref = metrics.map_at_all(qc, ql, dc, dl)["map"]
            m_j, s_j = map_random_ties(qc, ql, dc, dl, rng, args.jitter)
            rec = {"dataset": "ecom", "seed": seed, "direction": direction,
                   "map_fixed_ties": round(float(ref), 4),
                   "map_random_ties_mean": round(m_j, 4),
                   "map_random_ties_std": round(s_j, 4),
                   "n_permutations": args.jitter, **tie_profile(qc, dc)}
            C.log(json.dumps(rec, ensure_ascii=False))
            with RESULTS.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    C.log(f"appended to {RESULTS}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
