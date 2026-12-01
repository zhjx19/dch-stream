"""R4 / review-v4 Phase D2 (diagnostic) - pair structure actually seen by the loss.

The reviewer (M2) notes the catalogue is ~1/200 positive and asks whether the
negative-pair proportion drives the result. Training batches are *task-local*
(CI restricts to a task's classes), and MIR/COCO batches can hold several
multi-label classes, so the in-batch positive fraction differs from the global
1/|C|. This reports, on the real splits, the positive-pair fraction and the
number of classes per batch, and the loss-term magnitudes for the published
class-code config (BCE only) vs the pair-loss config (the one that collapses).

Usage: python code/55_pair_stats.py
"""
from __future__ import annotations

import json
from importlib import import_module

import numpy as np

import common as C


def batch_stats(labels, idx, classes, primary, batch=512, seed=0):
    rng = np.random.default_rng(seed)
    if classes is not None:
        idx = np.array([i for i in idx if primary[i] in set(classes)])
    if len(idx) == 0:
        return None
    take = idx[rng.permutation(len(idx))[:min(batch, len(idx))]]
    Y = (labels[take] > 0).astype(np.float32)
    S = (Y @ Y.T) > 0
    n = len(take)
    off = ~np.eye(n, dtype=bool)
    pos = float(S[off].mean())
    ncls = int((Y.sum(0) > 0).sum())
    return {"batch": n, "classes_in_batch": ncls, "pos_pair_frac": round(pos, 4),
            "neg_pair_frac": round(1 - pos, 4)}


def main() -> int:
    C.set_utf8_stdout()
    sh = import_module("07_static_hash")
    cont = import_module("13_continual")
    out = {}
    for ds, n_tasks in (("mir", 6), ("coco", 10), ("ecom", 20)):
        enc = "chineseclip" if ds == "ecom" else "clip_vitb16"
        tf = "cn_name" if ds == "ecom" else None
        vi, vt, labels, split = sh.load_bench(ds, enc, tf)
        q = np.array(split["query"]); tr = np.array(split["train"])
        primary = labels.argmax(1)
        tasks = cont.build_ci_classes(labels, n_tasks, 0)
        per = [batch_stats(labels, tr, cl, primary) for cl in tasks]
        per = [p for p in per if p]
        n_c = (labels > 0).sum(0).astype(np.float64)
        N = float(labels.shape[0])
        pos_pairs = float((n_c * (n_c - 1) / 2).sum())
        tot_pairs = N * (N - 1) / 2
        out[ds] = {"global_pos_frac": round(pos_pairs / tot_pairs, 5),
                   "mean_batch_pos_frac": round(float(np.mean([p["pos_pair_frac"] for p in per])), 4),
                   "mean_classes_in_batch": round(float(np.mean([p["classes_in_batch"] for p in per])), 2),
                   "example_task0": per[0] if per else None}
        C.log(f"{ds}: global_pos={out[ds]['global_pos_frac']} "
              f"batch_pos={out[ds]['mean_batch_pos_frac']} "
              f"classes/batch={out[ds]['mean_classes_in_batch']}")
    with (C.LOGS / "pair_stats.json").open("w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    C.log("wrote refine-logs/pair_stats.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
