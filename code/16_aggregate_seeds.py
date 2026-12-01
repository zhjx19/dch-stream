"""Aggregate the 3-seed runs into mean +- std, for the paper tables.

Reads refine-logs/{r010_static,continual}.jsonl, keeps runs that carry a seed,
groups by (dataset, protocol, method, config) and writes
refine-logs/results_seeds.csv plus a human-readable summary.

Schema-drift handling (2026-09-22): rows logged before fields like lam_rank /
lam_bal / lam_quant / replay_dist / n_proto / freeze_bits were added carry
None. Those runs used the argparse defaults of code/13_continual.py, so we
normalise None to those defaults before grouping. This merges pre-schema
duplicates into the correct groups (e.g. the COCO cross-modal-off ablation
becomes n=3) and, together with exporting every key field as a column, makes
each group self-describing (freeze runs were previously indistinguishable
from plain `ours, multi, k=10` rows).

config_family column: normal | loss_variant | freeze.
  - freeze: freeze_bits not off (DLCH/MCDLCH mechanism reimplementation).
  - loss_variant: loss weights differ from the published configuration
    (ECOM expects --lam-rank 0.0, MIR/COCO expect 1.0; lam_bal/lam_quant > 0).
"""
import csv
import json
from collections import defaultdict

import common as C

R = C.LOGS

# argparse defaults of code/13_continual.py (also used by 07_static_hash.py)
DEFAULTS = {
    "lam_sem": 1.0, "lam_bal": 0.0, "lam_quant": 0.0,
    "ewc_lambda": 5000.0, "lwf_alpha": 1.0, "der_beta": 0.5,
    "replay_buffer": 20, "pair_pos_weight": 1.0,
    "pair_normalize": False, "pair_neg_weight": 1.0,
    "replay_dist": "none", "n_proto": 5, "freeze_bits": "off",
}


def load(name):
    p = R / name
    if not p.exists():
        return []
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines()]


def lam_rank_default(kind, ds):
    """Default --lam-rank the run actually used when the field is missing.

    The corrected ECOM continual config runs with --lam-rank 0.0; everything
    else (MIR/COCO continual, all static runs) used the argparse default 1.0.
    """
    if kind == "continual" and str(ds).startswith("ecom"):
        return 0.0
    return 1.0


def norm(r, kind):
    """Fill missing schema fields with the values the run actually used.

    Also coerces numeric fields: some legacy rows logged them as strings,
    which would otherwise split groups.
    """
    out = {k: (r.get(k) if r.get(k) is not None else v)
           for k, v in DEFAULTS.items()}
    out["lam_rank"] = (r.get("lam_rank") if r.get("lam_rank") is not None
                       else lam_rank_default(kind, r.get("dataset")))
    # ECOM text modality: missing field means the bench default cn_name;
    # MIR/COCO have no text-field axis.
    tf = r.get("text_field")
    if tf is None:
        tf = "cn_name" if str(r.get("dataset", "")).startswith("ecom") else ""
    out["text_field"] = tf
    for k in ("lam_rank", "lam_sem", "lam_bal", "lam_quant",
              "ewc_lambda", "lwf_alpha", "der_beta", "pair_pos_weight",
              "pair_neg_weight"):
        out[k] = float(out[k])
    out["pair_normalize"] = bool(out["pair_normalize"])
    out["replay_buffer"] = int(out["replay_buffer"])
    out["n_proto"] = int(out["n_proto"])
    return out


def _f(v, default=0.0):
    """Tolerant float: some legacy rows carry wrong-type values (e.g. 'mse')."""
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def config_family(ds, kind, n):
    if n["freeze_bits"] != "off":
        return "freeze"
    expected_lam_rank = lam_rank_default(kind, ds)
    if (_f(n["lam_rank"], expected_lam_rank) != expected_lam_rank
            or _f(n["lam_sem"], 1.0) != 1.0
            or _f(n["lam_bal"]) > 0 or _f(n["lam_quant"]) > 0
           or _f(n.get("pair_pos_weight"), 1.0) != 1.0
           or bool(n.get("pair_normalize"))
           or _f(n.get("pair_neg_weight"), 1.0) != 1.0):
        return "loss_variant"
    return "normal"


def mean_std(xs):
    n = len(xs)
    if n == 0:
        return float("nan"), float("nan")
    m = sum(xs) / n
    if n == 1:
        return m, 0.0
    var = sum((x - m) ** 2 for x in xs) / (n - 1)
    return m, var ** 0.5


groups = defaultdict(list)
seen = set()

for r in load("r010_static.jsonl"):
    if r.get("seed") is None:
        continue
    n = norm(r, "static")
    key = ("static", r["dataset"], r.get("encoder"), r["bits"],
           r.get("hash_head"), r.get("epochs"), r.get("hidden"),
           r.get("batch"), n["lam_rank"], n["lam_sem"],
           n["lam_quant"], n["lam_bal"], r.get("rank_loss"),
           r.get("proto_replay"), n["text_field"])
    sig = (key, r.get("seed"))
    if sig in seen:
        continue
    seen.add(sig)
    groups[key].append(r)

for r in load("continual.jsonl"):
    if r.get("seed") is None:
        continue
    n = norm(r, "continual")
    key = ("continual", r["dataset"], r.get("protocol"), r["method"], r["bits"],
           r.get("epochs_per_task"), r.get("replay_ratio"), r.get("cross_modal"),
           n["lam_rank"], n["lam_sem"], n["ewc_lambda"],
           n["lwf_alpha"], n["replay_buffer"],
           n["lam_bal"], n["lam_quant"],
           n["replay_dist"], n["n_proto"], n["freeze_bits"],
           n["text_field"], n["der_beta"], n["pair_pos_weight"],
           n["pair_normalize"], n["pair_neg_weight"])
    # de-duplicate: a re-run of an identical configuration (e.g. the M3 code
    # export) must not be counted twice, which would shrink the reported std.
    sig = (key, r.get("seed"))
    if sig in seen:
        continue
    seen.add(sig)
    groups[key].append(r)

out = R / "results_seeds.csv"
with out.open("w", newline="", encoding="utf-8") as fh:
    w = csv.writer(fh)
    w.writerow(["kind", "dataset", "protocol", "method", "encoder", "bits",
                "hash_head", "epochs_per_task", "replay_ratio", "cross_modal",
                "lam_rank", "lam_sem", "lam_bal", "lam_quant",
                "replay_dist", "n_proto", "freeze_bits", "replay_buffer",
                "text_field", "pair_pos_weight", "pair_normalize",
                "pair_neg_weight", "config_family",
                "n_seeds", "avg_map_mean", "avg_map_std",
                "forgetting_mean", "forgetting_std"])
    for key, rows in sorted(groups.items(), key=lambda kv: str(kv[0])):
        kind = key[0]
        if kind == "static":
            ds, enc, bits, hh, ep = key[1:6]
            lam_rank, lam_sem = key[8], key[9]
            lam_quant, lam_bal = key[10], key[11]
            tf = key[14]
            proto, method, rr, cm = "static", "static", None, None
            rd, npr, fb, rbuf = None, None, None, None
            ppw = 1.0
            pn, pnw = False, 1.0
            maps = [r["mean"] for r in rows]
            forgets = []
            ept = None
        else:
            _, ds, proto, method, bits, ept, rr, cm = key[:8]
            lam_rank, lam_sem = key[8], key[9]
            lam_bal, lam_quant = key[13], key[14]
            rd, npr, fb, rbuf = key[15], key[16], key[17], key[12]
            tf = key[18]
            ppw = key[20]
            pn, pnw = key[21], key[22]
            enc, hh, ep = None, None, None
            maps = [r["avg_map"] for r in rows]
            forgets = [r["forgetting"] for r in rows]
        fam = config_family(ds, kind, {"freeze_bits": fb or "off",
                                       "lam_rank": lam_rank,
                                       "lam_sem": lam_sem,
                                       "lam_bal": lam_bal,
                                       "lam_quant": lam_quant,
                                       "pair_pos_weight": ppw,
                                       "pair_normalize": pn,
                                       "pair_neg_weight": pnw})
        m, s = mean_std(maps)
        if forgets:
            fm, fs = mean_std(forgets)
        else:
            fm, fs = None, None
        w.writerow([kind, ds, proto, method, enc, bits, hh, ept or ep, rr, cm,
                    lam_rank, lam_sem, lam_bal, lam_quant,
                    rd, npr, fb, rbuf, tf, ppw, pn, pnw, fam,
                    len(rows), round(m, 4), round(s, 4),
                    None if fm is None else round(fm, 4),
                    None if fs is None else round(fs, 4)])

print(f"wrote {out}")
txt = out.read_text(encoding="utf-8").splitlines()
for line in txt:
    print(line)
