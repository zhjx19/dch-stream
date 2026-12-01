"""R4 / review-v4 Phase B - export reproduction materials for DCH-Stream.

Emits, from the existing evidence (no new training):
  refine-logs/repro/per_seed_matrix.csv   - long-format A[t][s] matrix per config/seed
                                            (from continual.jsonl; supports tab:ci/replay/di)
  refine-logs/repro/task_id_lists.json    - per-task train/query/gallery item-index lists
                                            for ECOM CI (seeds 0-2) and ECOM DI, with class
                                            sets, so Avg / F can be recomputed independently.

Usage: python code/50_export_repro_materials.py
"""
from __future__ import annotations

import csv
import json
from importlib import import_module
from pathlib import Path

import numpy as np

import common as C

ROOT = Path(__file__).resolve().parent.parent
LOGS = ROOT / "refine-logs"
OUT = LOGS / "repro"
CONT = LOGS / "continual.jsonl"

KEY = ["dataset", "protocol", "method", "text_field", "bits", "hash_head",
       "epochs_per_task", "replay_ratio", "cross_modal", "lam_rank", "lam_sem",
       "lam_bal", "lam_quant", "replay_dist", "n_proto", "freeze_bits",
       "replay_buffer", "der_beta", "ewc_lambda", "lwf_alpha"]


def export_matrix() -> int:
    rows = [json.loads(l) for l in CONT.read_text(encoding="utf-8").splitlines() if l.strip()]
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "per_seed_matrix.csv"
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(KEY + ["seed", "t", "s", "map"])
        n = 0
        for r in rows:
            A = r.get("A")
            if not A:
                continue
            for t, row in enumerate(A):
                for s, val in enumerate(row):
                    w.writerow([r.get(k) for k in KEY] + [r.get("seed"), t, s, val])
                    n += 1
    C.log(f"wrote {path} ({n} cells)")
    return n


def export_task_lists() -> dict:
    sh = import_module("07_static_hash")
    cont = import_module("13_continual")
    out: dict = {}

    # --- ECOM class-incremental (20 x 10 SKUs), seeds 0-2 -------------------
    vi, vt, labels, split = sh.load_bench("ecom", "chineseclip", "cn_name")
    q = np.array(split["query"]); db = np.array(split["database"]); tr = np.array(split["train"])
    primary = labels.argmax(1)
    out["ecom_ci"] = {"n_items": int(labels.shape[0]),
                      "n_classes": int(labels.shape[1]),
                      "query": q.tolist(), "database": db.tolist(), "train": tr.tolist(),
                      "leakage": {"query_inter_train": int(len(set(q) & set(tr))),
                                  "query_inter_gallery": int(len(set(q) & set(db)))},
                      "seeds": {}}
    for seed in (0, 1, 2):
        tasks = cont.build_ci_classes(labels, 20, seed)
        out["ecom_ci"]["seeds"][str(seed)] = [
            {"task": t, "classes": [int(c) for c in cl],
             "train_ids": [int(i) for i in tr if primary[i] in set(cl)],
             "query_ids": [int(i) for i in q if primary[i] in set(cl)],
             "gallery_ids": [int(i) for i in db if primary[i] in set(cl)]}
            for t, cl in enumerate(tasks)]

    # --- ECOM domain-incremental (studio + checkout chunks) -----------------
    vi, vt, labels, split = sh.load_bench("ecom_di", "chineseclip", "cn_name")
    q = np.array(split["query"]); db = np.array(split["database"]); tr = np.array(split["train"])
    dom = np.array(split["domain"], dtype=np.int64)
    di_tasks = [list(map(int, t)) for t in split["di_tasks"]]
    out["ecom_di"] = {"n_items": int(labels.shape[0]),
                      "n_classes": int(labels.shape[1]),
                      "query": q.tolist(), "database": db.tolist(), "train": tr.tolist(),
                      "leakage": {"query_inter_train": int(len(set(q) & set(tr))),
                                  "query_inter_gallery": int(len(set(q) & set(db)))},
                      "tasks": [
                          {"task": t,
                           "domain": int(0 if t == 0 else 1),
                           "train_ids": sorted(set(task) & set(int(x) for x in tr)),
                           "n_items": len(task)}
                          for t, task in enumerate(di_tasks)],
                      "domain_of_gallery": {int(i): int(dom[i]) for i in db}}

    (OUT / "task_id_lists.json").write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    C.log(f"wrote {OUT / 'task_id_lists.json'}")
    C.log(f"  ecom_ci: {len(out['ecom_ci']['seeds']['0'])} tasks x seeds; "
          f"leakage {out['ecom_ci']['leakage']}")
    C.log(f"  ecom_di: {len(out['ecom_di']['tasks'])} tasks; "
          f"leakage {out['ecom_di']['leakage']}")
    return out


def main() -> int:
    C.set_utf8_stdout()
    export_matrix()
    export_task_lists()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
