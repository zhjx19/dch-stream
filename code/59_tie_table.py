"""R5-03 (review v5, Phase B) - tie-aware ECOM table.

Aggregates every exported ECOM CI code set in data/processed/tie_codes under the
fixed ascending-index rule and the tie-aware expected AP (He et al., CVPR 2018),
per seed, and prints a ready-to-paste table for the paper.

Usage: python code/59_tie_table.py
       python code/59_tie_table.py --n-tasks 20
"""
from __future__ import annotations

import argparse
import glob
import json
import re
from collections import defaultdict
from importlib import import_module

import numpy as np

import common as C

CODES = C.PROCESSED / "tie_codes"
OUT = C.LOGS / "tie_table.json"

# tag -> paper label (order is cosmetic; the script sorts by expected AP)
LABELS = {
    "ecom_k10": r"ours $k{=}10$",
    "ecom_k20": r"ours $k{=}20$",
    "ecom_k5": r"ours $k{=}5$",
    "ecom": r"ours (class mean, $k{=}1$)",
    "ecom_diag": r"mean $+$ diagonal Gaussian",
    "ecom_er": r"ER (uncapped)",
    "ecom_icarl10": r"iCaRL $10$/class",
    "ecom_icarl20": r"iCaRL $20$/class",
    "ecom_seqft": r"sequential fine-tuning",
    "ecom_ewc": r"EWC",
    "ecom_lwf": r"LwF",
    "ecom_der": r"DER",
    "ecom_freeze": r"frozen block (DLCH-style)",
    "ecom_loss_pair": r"pair loss, $w{=}1$",
    "ecom_pw5": r"pair loss, $w{=}5$",
    "ecom_pw20": r"pair loss, $w{=}20$",
    "ecom_pw50": r"pair loss, $w{=}50$",
    "ecom_pw200": r"pair loss, $w{=}200$",
    "ecom_pw500": r"pair loss, $w{=}500$",
    "ecom_loss_quant": r"quantisation only",
    "ecom_loss_balonly": r"balance only",
    "ecom_loss_pairbal": r"pair $+$ balance",
    "ecom_loss_pairbalquant": r"pair $+$ balance $+$ quantisation",
}

RX = re.compile(r"^ecom(?:_(?P<tag>[a-z0-9]+(?:_[a-z0-9]+)*))?_seed(?P<seed>\d+)\.npz$")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-tasks", type=int, default=20)
    ap.add_argument("--n-perm", type=int, default=0, help="also run a sanity MC")
    args = ap.parse_args()
    C.set_utf8_stdout()

    mod = import_module("51_tie_aware_ap")
    cont = import_module("13_continual")

    per_tag: dict[str, dict[int, dict]] = defaultdict(dict)
    for path in sorted(glob.glob(str(CODES / "ecom*seed*.npz"))):
        name = path.replace("\\", "/").split("/")[-1]
        m = RX.match(name)
        if not m:
            C.log(f"skip (unparsed): {name}")
            continue
        tag = m.group("tag") or ""          # "" -> class mean (k=1)
        seed = int(m.group("seed"))
        z = np.load(path)
        hv, ht, labels, q, db = z["hv"], z["ht"], z["labels"], z["q"], z["db"]
        primary = labels.argmax(1)
        tasks = cont.build_ci_classes(labels, args.n_tasks, seed)
        rec = {
            "fixed": round(mod.ci_score(hv, ht, labels, tasks, primary, q, db, "fixed"), 4),
            "expected": round(mod.ci_score(hv, ht, labels, tasks, primary, q, db, "expected"), 4),
        }
        per_tag[tag][seed] = rec

    rows = []
    for tag, seeds in per_tag.items():
        fs = [r["fixed"] for r in seeds.values()]
        es = [r["expected"] for r in seeds.values()]
        rows.append({
            "tag": tag,
            "label": LABELS.get(tag, tag or "class mean"),
            "n": len(seeds),
            "fixed": round(float(np.mean(fs)), 4),
            "fixed_std": round(float(np.std(fs, ddof=1)), 4) if len(fs) > 1 else 0.0,
            "expected": round(float(np.mean(es)), 4),
            "expected_std": round(float(np.std(es, ddof=1)), 4) if len(es) > 1 else 0.0,
            "expected_per_seed": [round(x, 4) for x in es],
            "delta": round(float(np.mean(es)) - float(np.mean(fs)), 4),
            "seeds": sorted(seeds),
        })
    rows.sort(key=lambda r: -r["expected"])

    C.log("tag                  n  fixed(sd)      exp(sd)        dExp")
    for r in rows:
        C.log(f"{r['tag'] or '(mean)':20s} {r['n']}  {r['fixed']:.4f}({r['fixed_std']:.4f})  "
              f"{r['expected']:.4f}({r['expected_std']:.4f})  {r['delta']:+.4f}  {r['expected_per_seed']}")
    with OUT.open("w", encoding="utf-8") as fh:
        json.dump(rows, fh, indent=2)
    C.log(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
