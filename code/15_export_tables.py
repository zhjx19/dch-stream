"""Export continual-learning result matrices to a long CSV for plotting in R.

Reads refine-logs/continual.jsonl and writes refine-logs/forgetting_long.csv with
one row per (run, trained-through-task, evaluated-unit).

2026-09-27 (review v3, R1-M1): the export now carries the *full* configuration key
that code/16_aggregate_seeds.py groups on (`lam_rank`, `lam_sem`, `lam_bal`,
`lam_quant`, `replay_dist`, `n_proto`, `freeze_bits`, `text_field`, `replay_buffer`,
`cross_modal`), with the same None-to-default backfill. Without these columns a
figure cannot isolate a single headline configuration, and a plot that averages
across mixed configurations will not reconcile with the tables.
"""
import csv
import json

import common as C

R = C.LOGS

# argparse defaults of code/13_continual.py, mirroring 16_aggregate_seeds.py
DEFAULTS = {
    "lam_sem": 1.0, "lam_bal": 0.0, "lam_quant": 0.0,
    "ewc_lambda": 5000.0, "lwf_alpha": 1.0, "der_beta": 0.5,
    "replay_buffer": 20, "pair_pos_weight": 1.0,
    "pair_normalize": False, "pair_neg_weight": 1.0,
    "replay_dist": "none", "n_proto": 5, "freeze_bits": "off",
}

COLS = ["dataset", "protocol", "method", "bits", "hash_head", "epochs_per_task",
        "replay_ratio", "cross_modal", "lam_rank", "lam_sem", "lam_bal", "lam_quant",
        "replay_dist", "n_proto", "freeze_bits", "text_field",
        "pair_pos_weight", "pair_normalize", "pair_neg_weight",
        "seed", "avg_map", "forgetting", "trained_through", "eval_unit", "map"]


def norm(r):
    n = {k: (r.get(k) if r.get(k) is not None else v) for k, v in DEFAULTS.items()}
    lr = r.get("lam_rank")
    if lr is None:
        lr = 0.0 if str(r.get("dataset", "")).startswith("ecom") else 1.0
    n["lam_rank"] = lr
    tf = r.get("text_field")
    if tf is None:
        tf = "cn_name" if str(r.get("dataset", "")).startswith("ecom") else ""
    n["text_field"] = tf
    n["pair_normalize"] = bool(n["pair_normalize"])
    n["pair_neg_weight"] = float(n["pair_neg_weight"])
    return n


rows = [json.loads(l) for l in (R / "continual.jsonl").read_text(encoding="utf-8").splitlines()]

out = R / "forgetting_long.csv"
n = 0
with out.open("w", newline="", encoding="utf-8") as fh:
    w = csv.writer(fh)
    w.writerow(COLS)
    for r in rows:
        nk = norm(r)
        for t, row in enumerate(r["A"]):
            for s, v in enumerate(row):
                w.writerow([
                    r["dataset"], r.get("protocol", "ci"), r["method"], r["bits"],
                    r.get("hash_head"), r["epochs_per_task"], r.get("replay_ratio"),
                    r.get("cross_modal"), nk["lam_rank"], nk["lam_sem"], nk["lam_bal"],
                    nk["lam_quant"], nk["replay_dist"], nk["n_proto"], nk["freeze_bits"],
                    nk["text_field"], nk["pair_pos_weight"], nk["pair_normalize"],
                    nk["pair_neg_weight"],
                    r.get("seed"), r["avg_map"], r["forgetting"],
                    t, s, v,
                ])
                n += 1
print(f"wrote {out} ({n} rows)")

summ = R / "results_summary.csv"
keys = ["dataset", "protocol", "method", "bits", "hash_head",
        "epochs_per_task", "replay_ratio", "seed", "avg_map", "forgetting"]
with summ.open("w", newline="", encoding="utf-8") as fh:
    w = csv.writer(fh)
    w.writerow(keys)
    for r in rows:
        w.writerow([r.get(k) for k in keys])
print(f"wrote {summ} ({len(rows)} rows)")
