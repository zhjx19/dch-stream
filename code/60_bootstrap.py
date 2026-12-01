"""Cluster bootstrap for the two headline ECOM class-code gaps.

Reads ``refine-logs/continual.jsonl`` and computes, from the per-task
``A[T-1]`` matrices (fixed ascending-index rule):

  * ``pair_w200 - class_code``  (positive-pair re-weighting vs the class code)
  * ``class_code - icarl20``    (class code vs iCaRL 20/class)

For each pair it reports the mean difference over tasks and seeds, the number
of tasks on which the first method is higher (seed-mean difference > 0), and a
95% paired cluster-bootstrap interval that resamples tasks and seeds jointly
with replacement (20,000 draws).

The paper reports the two intervals in Section 5.  Everything is deterministic
(RNG seed 0); output is written to ``refine-logs/bootstrap.json``.

Usage: python code/60_bootstrap.py [--draws 20000]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import common as C

RESULTS = C.LOGS / "continual.jsonl"
OUT = C.LOGS / "bootstrap.json"


def load_runs() -> list[dict]:
    if not RESULTS.exists():
        raise FileNotFoundError(RESULTS)
    return [json.loads(line) for line in
            RESULTS.read_text(encoding="utf-8").splitlines() if line.strip()]


def by_seed(rows: list[dict], pred) -> dict[int, dict]:
    out: dict[int, dict] = {}
    for r in rows:
        if pred(r) and r.get("seed") is not None:
            out.setdefault(int(r["seed"]), r)
    return out


def matrix(runs: dict[int, dict]) -> np.ndarray:
    seeds = sorted(runs)[:3]
    return np.array([runs[s]["A"][-1] for s in seeds], dtype=float)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--draws", type=int, default=20000)
    args = ap.parse_args()

    rows = load_runs()
    base = (lambda r: r.get("dataset") == "ecom" and r.get("protocol") == "ci"
            and r.get("epochs_per_task") == 300 and r.get("method") == "ours"
            and r.get("hash_head") == "logits")

    class_code = by_seed(rows, lambda r: base(r)
                         and r.get("lam_rank") == 0.0
                         and r.get("replay_dist") == "multi"
                         and r.get("n_proto") == 10
                         and 0.88 <= float(r.get("avg_map", 0)) <= 0.91)
    pair_w200 = by_seed(rows, lambda r: base(r)
                        and float(r.get("pair_pos_weight") or 1.0) == 200.0)
    icarl20 = by_seed(rows, lambda r: r.get("dataset") == "ecom"
                      and r.get("protocol") == "ci"
                      and r.get("epochs_per_task") == 300
                      and r.get("method") == "icarl"
                      and int(r.get("replay_buffer") or 0) == 20)

    for name, runs in (("class_code", class_code), ("pair_w200", pair_w200),
                       ("icarl20", icarl20)):
        if len(runs) != 3:
            raise SystemExit(f"{name}: expected 3 seeds, found {sorted(runs)}")

    cc, pw, ic = matrix(class_code), matrix(pair_w200), matrix(icarl20)
    rng = np.random.default_rng(0)

    def cluster_bootstrap(x: np.ndarray, y: np.ndarray) -> list[float]:
        t, s = x.shape[1], x.shape[0]
        diffs = np.empty(args.draws)
        for i in range(args.draws):
            ti = rng.integers(0, t, t)
            si = rng.integers(0, s, s)
            diffs[i] = x[np.ix_(si, ti)].mean() - y[np.ix_(si, ti)].mean()
        lo, hi = np.percentile(diffs, [2.5, 97.5])
        return [round(float(lo), 4), round(float(hi), 4)]

    out = {
        "runs": {"class_code": sorted(class_code),
                 "pair_w200": sorted(pair_w200),
                 "icarl20": sorted(icarl20)},
        "means": {"class_code": round(float(cc.mean()), 4),
                  "pair_w200": round(float(pw.mean()), 4),
                  "icarl20": round(float(ic.mean()), 4)},
        "pair_w200_minus_class_code": {
            "mean": round(float((pw - cc).mean()), 4),
            "tasks_positive": int(((pw - cc).mean(axis=0) > 0).sum()),
            "n_tasks": int(cc.shape[1]),
            "ci95": cluster_bootstrap(pw, cc),
        },
        "class_code_minus_icarl20": {
            "mean": round(float((cc - ic).mean()), 4),
            "tasks_positive": int(((cc - ic).mean(axis=0) > 0).sum()),
            "n_tasks": int(cc.shape[1]),
            "ci95": cluster_bootstrap(cc, ic),
        },
        "draws": args.draws,
        "rng_seed": 0,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
